"""Leader-only paper surrogate solver; production handoff remains opt-in/pending.

Consumes one saved correction. No site-gradient requests, model/data loading,
adapter writes, or legacy pooled steps occur here. The returned adapter requires
a separately validated worker/command handoff before terminal evaluation.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Mapping
import torch

from src.command.lora_state_utils import canonical_lora_key
from src.fedex_paper_backend import paper_execution_logits, validate_paper_backend
from src.fedex_paper_progress import emit_progress
from src.fedex_paper_exchange import VERSION, factor_point_digest
from src.fedex_paper_math import _pairs, _coefficient, frozen_correction, group_penalty, group_prox
from src.fedex_paper_objective import (
    _scaled_paper_factors, paper_model_logits, record_mean_causal_loss,
)


def _named_state(state, names):
    if not isinstance(state, Mapping):
        raise ValueError("missing factor state")
    by_key = {}
    for name, value in state.items():
        key = canonical_lora_key(name)
        if key in by_key:
            raise ValueError("ambiguous duplicate factor keys")
        by_key[key] = value
    keys = [canonical_lora_key(n) for n in names]
    if len(set(keys)) != len(keys) or set(keys) != set(by_key):
        raise ValueError("incomplete model factor coverage")
    result = {n: by_key[canonical_lora_key(n)] for n in names}
    _pairs(result)
    return result


class LeaderRiskOracle:
    """Stream full record-mean JVP risk; retain only one batch graph at a time."""
    def __init__(self, model, batch_factory, record_count, multipliers, progress=None,
                 *, memory_backend="whole_model"):
        if not callable(batch_factory):
            raise ValueError("leader batches require a repeatable factory")
        if (not math.isfinite(float(record_count)) or record_count <= 0
                or float(record_count) != int(record_count)):
            raise ValueError("positive integer leader record count required")
        self.memory_backend = validate_paper_backend(memory_backend)
        self.model, self.batch_factory = model, batch_factory
        self.record_count, self.multipliers = int(record_count), multipliers
        self.batch_sha256 = None
        self.passes = 0
        if progress is not None and not callable(progress):
            raise ValueError("paper progress callback must be callable")
        self.progress, self.step = progress, 0

    def evaluate(self, paper_factors, *, gradients):
        risk_pass = self.passes + 1
        emit_progress(self.progress, "paper_leader_risk_start", risk_pass=risk_pass, step=self.step)
        variables = {n: v.detach().requires_grad_(gradients) for n, v in paper_factors.items()}
        total = next(iter(variables.values())).new_zeros((), dtype=torch.float64)
        accum = {n: torch.zeros_like(v, dtype=torch.float64) for n, v in variables.items()}
        seen, batch_index, digest = 0, 0, hashlib.sha256()
        with torch.enable_grad() if gradients else torch.no_grad():
            for batch in self.batch_factory():
                batch_index += 1
                if (not isinstance(batch, Mapping) or "labels" not in batch
                        or "input_ids" not in batch
                        or set(batch) - {"labels", "input_ids", "attention_mask", "position_ids"}):
                    raise ValueError("unsupported leader batch contract")
                if any(not isinstance(v, torch.Tensor) for v in batch.values()):
                    raise ValueError("leader batch values must be tensors")
                labels = batch["labels"]
                if labels.ndim != 2 or labels.shape[0] <= 0:
                    raise ValueError("empty or malformed leader batch")
                if seen + labels.shape[0] > self.record_count:
                    raise ValueError("leader risk record count exceeds uploaded gradient")
                for name, value in sorted(batch.items()):
                    raw = value.detach().cpu().contiguous()
                    digest.update(json.dumps([name, list(raw.shape), str(raw.dtype)]).encode())
                    digest.update(raw.numpy().tobytes())
                device = next(iter(variables.values())).device
                labels = labels.to(device)
                inputs = {n: v.to(device) for n, v in batch.items() if n != "labels"}
                peft = {n: v / self.multipliers[n] for n, v in variables.items()}
                emit_progress(self.progress, "paper_leader_forward_start",
                              risk_pass=risk_pass, batch=batch_index, records=seen, step=self.step)
                logits = paper_execution_logits(self.model, inputs, peft,
                                                backend=self.memory_backend)
                loss = record_mean_causal_loss(logits, labels)
                count = labels.shape[0]
                total += loss.detach().double() * count
                emit_progress(self.progress, "paper_leader_forward_complete",
                              risk_pass=risk_pass, batch=batch_index, records=seen, step=self.step)
                if gradients:
                    emit_progress(self.progress, "paper_leader_backward_start",
                                  risk_pass=risk_pass, batch=batch_index, records=seen, step=self.step)
                    grads = torch.autograd.grad(loss, tuple(variables.values()))
                    for (name, _), grad in zip(variables.items(), grads):
                        if not bool(torch.isfinite(grad).all()):
                            raise ValueError("nonfinite leader gradient")
                        accum[name] += grad.detach().double() * count
                    emit_progress(self.progress, "paper_leader_backward_complete",
                                  risk_pass=risk_pass, batch=batch_index, records=seen, step=self.step)
                seen += count
                del logits, loss
                emit_progress(self.progress, "paper_leader_batch_complete",
                              risk_pass=risk_pass, batch=batch_index, records=seen, step=self.step)
        if seen != self.record_count:
            raise ValueError("leader risk record count does not match uploaded gradient")
        current_digest = digest.hexdigest()
        if self.batch_sha256 is not None and current_digest != self.batch_sha256:
            raise ValueError("leader records/order changed between objective passes")
        self.batch_sha256 = current_digest
        self.passes += 1
        risk = total / seen
        if not bool(torch.isfinite(risk)):
            raise ValueError("nonfinite leader risk")
        emit_progress(self.progress, "paper_leader_risk_complete",
                      risk_pass=risk_pass, batch=batch_index, records=seen, step=self.step)
        return risk, ({n: (g / seen).to(variables[n]) for n, g in accum.items()}
                      if gradients else None)


def optimize_leader_correction(model, payload, batch_factory, *, lambda_output=0.,
                               lambda_input=0., step_size=.1, max_steps=100,
                               tolerance=1e-6, gradient_rtol=5e-4, gradient_atol=1e-6,
                               progress=None, memory_backend="whole_model", warm_start=False, step_growth=1.0, trace_path=None,
                               anchor_alpha=0.0):
    """Approximate the prescribed local objective, not just its first gradient.

    Both paper factors absorb sqrt(PEFT scaling). Gradients/correction transform
    inversely, so the linear correction and product are coordinate-invariant.
    A numerical convergence flag is separate from workflow/export completion.
    """
    if (payload.get("version") != VERSION
            or payload.get("site_gradient_collections") != 1
            or payload.get("additional_site_gradient_requests") != 0
            or payload.get("leader_optimization_complete") is not False):
        raise ValueError("expected one unconsumed paper correction payload")
    counts, leader = payload.get("sample_counts", {}), payload.get("leader_worker_id")
    if leader not in counts or not counts:
        raise ValueError("missing leader sample count")
    if any(not math.isfinite(float(v)) or v <= 0 or float(v) != int(v)
           for v in counts.values()):
        raise ValueError("sample counts must be positive integers")
    named = {n: p for n, p in model.named_parameters()
             if ".lora_A." in n or ".lora_B." in n}
    base = _named_state(payload.get("base_parameter"), named)
    pooled = _named_state(payload.get("pooled_gradient"), named)
    leader_gradient = _named_state(payload.get("leader_gradient"), named)
    saved_correction = _named_state(payload.get("correction"), named)
    expected = frozen_correction(base, pooled, leader_gradient)
    if factor_point_digest(base) != payload.get("common_point_sha256"):
        raise ValueError("correction common-point digest mismatch")
    for n, p in named.items():
        if base[n].shape != p.shape or saved_correction[n].shape != p.shape:
            raise ValueError("model factor shape mismatch")
        if not torch.equal(saved_correction[n].cpu(), expected[n].cpu()):
            raise ValueError("saved correction differs from pooled-minus-leader")
    initial = {n: v.detach().to(named[n]).clone() for n, v in base.items()}
    if factor_point_digest(initial) != payload["common_point_sha256"]:
        raise ValueError("model dtype would change the balanced broadcast point")
    for a, b in _pairs(initial):
        if not torch.allclose(initial[b].T @ initial[b], initial[a] @ initial[a].T,
                              rtol=5e-4, atol=1e-5):
            raise ValueError("correction must start at balanced factors")
    scaled = _scaled_paper_factors(model, initial)
    modules = dict(model.named_modules())
    multipliers = {}
    for a, b in _pairs(initial):
        prefix, tail = a.split(".lora_A.", 1)
        root = math.sqrt(float(modules[prefix].scaling[tail.split(".", 1)[0]]))
        multipliers[a] = multipliers[b] = root
    parameters = {n: v.detach().clone() for n, v in scaled.items()}
    correction = {n: expected[n].to(parameters[n]) / multipliers[n] for n in named}
    # FEDEX_FIX (prox runs, opt-in): proximal anchor (anchor_alpha/2)||theta - theta_bar||^2 at the balanced
    # common point; with anchor_alpha == 0 nothing below changes (paper surrogate).
    anchor = {n: v.detach().clone() for n, v in parameters.items()}
    for value, name in ((lambda_output, "lambda_output"), (lambda_input, "lambda_input"),
                        (step_size, "step_size"), (tolerance, "tolerance"),
                        (gradient_rtol, "gradient_rtol"), (gradient_atol, "gradient_atol")):
        _coefficient(value, name)
    if step_size <= 0 or type(max_steps) is not int or max_steps <= 0:
        raise ValueError("positive step_size/max_steps required")
    if not isinstance(warm_start, bool):
        raise ValueError("warm_start must be a boolean")
    if (isinstance(step_growth, bool) or not isinstance(step_growth, (int, float))
            or not math.isfinite(step_growth) or step_growth < 1):
        raise ValueError("step_growth must be a finite number >= 1")
    if step_growth != 1 and not warm_start:
        raise ValueError("step_growth requires warm_start")
    if isinstance(anchor_alpha, bool) or not isinstance(anchor_alpha, (int, float)):
        raise ValueError("anchor_alpha must be a finite number >= 0")
    anchor_alpha = _coefficient(anchor_alpha, "anchor_alpha")
    oracle = LeaderRiskOracle(model, batch_factory, counts[leader], multipliers, progress,
                              memory_backend=memory_backend)
    risk, local = oracle.evaluate(parameters, gradients=True)
    batch_proof = payload.get("batch_sha256_by_worker")
    if batch_proof is not None:
        from src.fedex_paper_exchange import validate_batch_digests
        validate_batch_digests(batch_proof, counts)
        if batch_proof[leader] != oracle.batch_sha256:
            raise ValueError("leader batches differ from the uploaded gradient provenance")
    for n in named:
        expected_grad = leader_gradient[n].to(local[n]) / multipliers[n]
        if not torch.allclose(local[n], expected_grad, rtol=gradient_rtol, atol=gradient_atol):
            raise ValueError("leader gradient identity failed at balanced point")
    def linear(state):
        value = sum((v.double() * correction[n].double()).sum() for n, v in state.items())
        if anchor_alpha:
            value = value + .5 * anchor_alpha * sum(
                (v.double() - anchor[n].double()).square().sum() for n, v in state.items())
        return value
    def objective(state, risk_value):
        return float(risk_value + linear(state) + group_penalty(state, lambda_output, lambda_input))
    history = [objective(parameters, risk)]
    mapping_norm, converged, accepted_steps = math.inf, False, []
    pre_update_mapping_norm, returned_certificate_checked = math.inf, False
    # FEDEX_SPEED (adaptive run, opt-in): warm-started backtracking with optional step growth and an
    # append-only per-step trace.
    started = time.monotonic()
    def trace(record):
        if trace_path is None:
            return
        record = dict(record, elapsed_s=round(time.monotonic() - started, 1),
                      utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
        with open(trace_path, 'a', encoding='utf8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')
            handle.flush()
            os.fsync(handle.fileno())
    # A pre-update mapping is not a certificate for the adapter returned after it.
    def certify_returned_point(state):
        _, returned_local = oracle.evaluate(state, gradients=True)
        returned_gradients = {n: returned_local[n] + correction[n] for n in named}
        if anchor_alpha:
            returned_gradients = {n: g + anchor_alpha * (state[n] - anchor[n])
                                  for n, g in returned_gradients.items()}
        returned_prox = group_prox(
            {n: v - float(step_size) * returned_gradients[n] for n, v in state.items()},
            float(step_size), lambda_output, lambda_input)
        squared_mapping = sum((state[n].double() - returned_prox[n].double()).square().sum()
                              for n in named)
        value = math.sqrt(float(squared_mapping)) / float(step_size)
        if not math.isfinite(value):
            raise ValueError("nonfinite returned-point mapping")
        return value
    for step in range(max_steps):
        oracle.step = step + 1
        emit_progress(progress, "paper_leader_step_start", risk_pass=oracle.passes,
                      records=oracle.record_count, step=oracle.step)
        if step:
            risk, local = oracle.evaluate(parameters, gradients=True)
        smooth = risk + linear(parameters)
        gradients = {n: local[n] + correction[n] for n in named}
        if anchor_alpha:
            gradients = {n: g + anchor_alpha * (parameters[n] - anchor[n]) for n, g in gradients.items()}
        trial_step = (min(float(step_size), step_growth * accepted_steps[-1])
                      if (warm_start and accepted_steps) else float(step_size))
        first_trial_step, accepted, trials = trial_step, False, 0
        for _ in range(40):
            proposal = {n: p - trial_step * gradients[n] for n, p in parameters.items()}
            candidate = group_prox(proposal, trial_step, lambda_output, lambda_input)
            next_risk, _ = oracle.evaluate(candidate, gradients=False)
            trials += 1
            delta = {n: candidate[n] - parameters[n] for n in named}
            squared = sum(v.double().square().sum() for v in delta.values())
            majorizer = smooth + sum((delta[n].double() * gradients[n].double()).sum()
                                    for n in named) + squared / (2 * trial_step)
            next_value = objective(candidate, next_risk)
            slack = 10 * torch.finfo(next(iter(parameters.values())).dtype).eps * (1 + abs(float(smooth)))
            if float(next_risk + linear(candidate)) <= float(majorizer) + slack and next_value <= history[-1] + slack:
                accepted = True
                break
            trial_step *= .5
        if not accepted:
            raise RuntimeError("leader surrogate backtracking failed")
        parameters = {n: v.detach().clone() for n, v in candidate.items()}
        mapping_norm = math.sqrt(float(squared)) / trial_step
        history.append(next_value)
        accepted_steps.append(trial_step)
        emit_progress(progress, "paper_leader_step_complete", risk_pass=oracle.passes,
                      records=oracle.record_count, step=len(accepted_steps))
        trace({"event": "step", "step": len(accepted_steps), "accepted_trial_step": trial_step,
               "first_trial_step": first_trial_step, "trials": trials,
               "pre_update_mapping_norm": mapping_norm, "objective": next_value,
               "risk_passes": oracle.passes, "warm_start": warm_start, "step_growth": step_growth,
               "anchor_alpha": anchor_alpha, "anchor_distance": math.sqrt(float(sum(
                   (parameters[n].double() - anchor[n].double()).square().sum() for n in named)))})
        pre_update_mapping_norm = mapping_norm
        returned_certificate_checked = False
        if pre_update_mapping_norm <= tolerance:
            mapping_norm = certify_returned_point(parameters)
            returned_certificate_checked = True
            trace({"event": "certificate", "step": len(accepted_steps), "mapping_norm": mapping_norm,
                   "tolerance": tolerance, "risk_passes": oracle.passes})
            if mapping_norm <= tolerance:
                converged = True
                break
    if not returned_certificate_checked:
        mapping_norm = certify_returned_point(parameters)
        returned_certificate_checked = True
        converged = mapping_norm <= tolerance
        trace({"event": "final_certificate", "step": len(accepted_steps), "mapping_norm": mapping_norm,
               "tolerance": tolerance, "risk_passes": oracle.passes})
    adapter = {n: (v / multipliers[n]).detach().cpu().clone() for n, v in parameters.items()}
    emit_progress(progress, "paper_leader_solver_return", risk_pass=oracle.passes,
                  records=oracle.record_count, step=len(accepted_steps))
    return adapter, {
        "version": VERSION, "objective_history": history, "steps": len(accepted_steps),
        "ntk_paper_memory_backend": oracle.memory_backend,
        "warm_start_backtracking": warm_start,
        "leader_step_growth": float(step_growth),
        "prox_anchor_alpha": float(anchor_alpha),
        "accepted_step_sizes": accepted_steps, "converged": converged,
        "gradient_mapping_norm": mapping_norm,
        "pre_update_gradient_mapping_norm": pre_update_mapping_norm,
        "gradient_mapping_point": "returned_adapter",
        "gradient_mapping_step_size": float(step_size),
        "gradient_mapping_factor_sha256": factor_point_digest(adapter),
        "returned_point_certificate_checked": returned_certificate_checked,
        "leader_loss_passes": oracle.passes,
        "leader_record_count": oracle.record_count, "leader_batch_sha256": oracle.batch_sha256,
        "initial_gradient_identity_passed": True,
        "leader_batch_provenance_verified": batch_proof is not None,
        "site_gradient_collections": 1,
        "additional_site_gradient_requests": 0, "model_and_payload_mutated": False,
        "production_handoff_integrated": False, "terminal_adapter_export_allowed": False,
    }
