"""Numerical primitives for the verified FedEx paper; NOT a training integration.

PEFT stores output-by-rank in lora_B and rank-by-input in lora_A.
The paper names these output and input factors A and B, respectively.
No model/data loading, communication, clipping, or entrywise pruning occurs here.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
import math
import re

import torch

State = dict[str, torch.Tensor]
_LOWER = re.compile(r"(^|\.)lora_A(?=\.|$)")
_UPPER = re.compile(r"(^|\.)lora_B(?=\.|$)")


def _coefficient(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _pairs(state: Mapping[str, torch.Tensor]) -> list[tuple[str, str]]:
    if not state:
        raise ValueError("empty LoRA state")
    pairs: list[tuple[str, str]] = []
    consumed: set[str] = set()
    for name, value in state.items():
        if not isinstance(value, torch.Tensor) or value.ndim != 2:
            raise ValueError(f"{name}: expected a 2-D tensor")
        if not value.is_floating_point() or not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name}: expected finite floating-point factors")
        match = _LOWER.search(name)
        if match:
            other = name[:match.start()] + match.group(1) + "lora_B" + name[match.end():]
            if other not in state:
                raise ValueError(f"{name}: missing output factor")
            output = state[other]
            if output.ndim != 2 or output.shape[1] != value.shape[0]:
                raise ValueError(f"{name}: rank mismatch")
            if value.device != output.device or value.dtype != output.dtype:
                raise ValueError(f"{name}: paired factor dtype/device mismatch")
            if value.shape[0] <= 0 or value.shape[0] > min(output.shape[0], value.shape[1]):
                raise ValueError(f"{name}: invalid adaptation rank")
            pairs.append((name, other))
            consumed.update((name, other))
        elif not _UPPER.search(name):
            raise ValueError(f"{name}: unsupported non-LoRA factor")
    if consumed != set(state):
        raise ValueError("orphan output factor")
    return sorted(pairs)


def balanced_lora_state(state: Mapping[str, torch.Tensor]) -> State:
    """Balance the rank-r product via thin QR and an r-by-r SVD.

    Never constructs the full output-by-input adaptation matrix.
    Preserves PEFT scaling by leaving each layer's scalar multiplier untouched.
    Copies the input and retains tensor shapes, device and dtype.
    """
    pairs = _pairs(state)
    result: State = {}
    with torch.no_grad():
        for input_name, output_name in pairs:
            input_factor = state[input_name]
            output_factor = state[output_name]
            q_out, r_out = torch.linalg.qr(output_factor.double(), mode="reduced")
            q_in, r_in = torch.linalg.qr(input_factor.double().T, mode="reduced")
            u, singular, vh = torch.linalg.svd(r_out @ r_in.T, full_matrices=False)
            root = singular.clamp_min(0).sqrt()
            result[output_name] = ((q_out @ u) * root.unsqueeze(0)).to(output_factor.dtype)
            result[input_name] = (root.unsqueeze(1) * (vh @ q_in.T)).to(input_factor.dtype)
    return result


def group_penalty(state: Mapping[str, torch.Tensor],
                  lambda_output: float, lambda_input: float) -> torch.Tensor:
    """Paper A-row / B-column penalties, not PEFT letter-name L2 penalties."""
    pairs = _pairs(state)
    lambda_output = _coefficient(lambda_output, "lambda_output")
    lambda_input = _coefficient(lambda_input, "lambda_input")
    first = next(iter(state.values()))
    penalty = first.new_zeros(())
    for input_name, output_name in pairs:
        penalty = penalty + lambda_output * torch.linalg.vector_norm(
            state[output_name], dim=1).sum()
        penalty = penalty + lambda_input * torch.linalg.vector_norm(
            state[input_name], dim=0).sum()
    return penalty


def group_prox(state: Mapping[str, torch.Tensor], step_size: float,
               lambda_output: float, lambda_input: float) -> State:
    """Exact separable group-L2 proximal map; whole groups may become zero."""
    pairs = _pairs(state)
    step_size = _coefficient(step_size, "step_size")
    lambda_output = _coefficient(lambda_output, "lambda_output")
    lambda_input = _coefficient(lambda_input, "lambda_input")
    result: State = {}
    for input_name, output_name in pairs:
        for name, dim, coefficient in (
            (output_name, 1, lambda_output),
            (input_name, 0, lambda_input),
        ):
            value = state[name]
            norm = torch.linalg.vector_norm(value, dim=dim, keepdim=True)
            safe_norm = norm.clamp_min(torch.finfo(value.dtype).tiny)
            scale = (1 - step_size * coefficient / safe_norm).clamp_min(0)
            result[name] = value * scale
    return result


def _matching(reference: Mapping[str, torch.Tensor],
              candidate: Mapping[str, torch.Tensor], label: str) -> None:
    if set(reference) != set(candidate):
        raise ValueError(f"{label}: incomplete factor coverage")
    for name, value in candidate.items():
        if not isinstance(value, torch.Tensor) or value.shape != reference[name].shape:
            raise ValueError(f"{label}: factor shape mismatch for {name}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{label}: nonfinite factor {name}")


def sample_weighted_gradients(site_gradients: Mapping[int, Mapping[str, torch.Tensor]],
                              sample_counts: Mapping[int, int]) -> State:
    """Aggregate one immutable gradient collection, using n_k / sum(n_k)."""
    if not site_gradients or set(site_gradients) != set(sample_counts):
        raise ValueError("incomplete site coverage")
    counts = {site: float(count) for site, count in sample_counts.items()}
    if any(not math.isfinite(n) or n <= 0 or n != int(n) for n in counts.values()):
        raise ValueError("sample counts must be positive integers")
    reference = next(iter(site_gradients.values()))
    _pairs(reference)
    for gradients in site_gradients.values():
        _matching(reference, gradients, "site gradients")
    total = sum(counts.values())
    return {
        name: sum(
            gradients[name].detach().to(device=reference[name].device,
                                        dtype=torch.float64) * (counts[site] / total)
            for site, gradients in site_gradients.items()
        )
        for name in reference
    }


def frozen_correction(parameters: Mapping[str, torch.Tensor],
                      pooled_gradient: Mapping[str, torch.Tensor],
                      leader_gradient: Mapping[str, torch.Tensor]) -> State:
    """Copy pooled-minus-leader once; exclude regularization gradients upstream."""
    _pairs(parameters)
    _matching(parameters, pooled_gradient, "pooled gradient")
    _matching(parameters, leader_gradient, "leader gradient")
    return {
        name: (pooled_gradient[name].detach().to(parameters[name])
               - leader_gradient[name].detach().to(parameters[name])).clone()
        for name in parameters
    }


def surrogate_smooth_loss(parameters: Mapping[str, torch.Tensor],
                          leader_loss: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
                          correction: Mapping[str, torch.Tensor]) -> torch.Tensor:
    _matching(parameters, correction, "frozen correction")
    loss = leader_loss(parameters)
    if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not bool(torch.isfinite(loss)):
        raise ValueError("leader loss must be a finite scalar tensor")
    for name, value in parameters.items():
        loss = loss + (value * correction[name].detach().to(value)).sum()
    return loss


def optimize_surrogate(initial: Mapping[str, torch.Tensor],
                       leader_loss: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
                       pooled_gradient: Mapping[str, torch.Tensor],
                       leader_gradient: Mapping[str, torch.Tensor], *,
                       lambda_output: float = 0.0, lambda_input: float = 0.0,
                       step_size: float = 0.1, max_steps: int = 100,
                       tolerance: float = 1e-8) -> tuple[State, dict]:
    """Leader-local proximal gradient with backtracking and a FIXED correction.

    The callback must implement the verified linearized leader empirical risk.
    This generic solver cannot establish that a model callback is paper-conformant.
    It never recomputes or communicates other sites' gradients. The nonconvex
    factor objective is approximately optimized; no global-optimum claim is made.
    """
    correction = frozen_correction(initial, pooled_gradient, leader_gradient)
    lambda_output = _coefficient(lambda_output, "lambda_output")
    lambda_input = _coefficient(lambda_input, "lambda_input")
    step_size = _coefficient(step_size, "step_size")
    tolerance = _coefficient(tolerance, "tolerance")
    if step_size == 0 or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("positive step_size/max_steps required")
    parameters = {name: value.detach().clone() for name, value in initial.items()}
    history: list[float] = []
    evaluations = 0
    mapping_norm = math.inf
    converged = False
    for step in range(max_steps):
        variables = {name: value.detach().requires_grad_(True)
                     for name, value in parameters.items()}
        smooth = surrogate_smooth_loss(variables, leader_loss, correction)
        evaluations += 1
        gradients = torch.autograd.grad(smooth, tuple(variables.values()))
        if any(not bool(torch.isfinite(g).all()) for g in gradients):
            raise ValueError("nonfinite surrogate gradient")
        current_penalty = group_penalty(parameters, lambda_output, lambda_input)
        current_value = float(smooth.detach() + current_penalty)
        if not history:
            history.append(current_value)
        accepted = False
        trial_step = step_size
        for _ in range(40):
            proposal = {
                name: value.detach() - trial_step * gradient.detach()
                for (name, value), gradient in zip(variables.items(), gradients)
            }
            candidate = group_prox(proposal, trial_step, lambda_output, lambda_input)
            with torch.no_grad():
                candidate_smooth = surrogate_smooth_loss(candidate, leader_loss, correction)
                evaluations += 1
                delta = {name: candidate[name] - parameters[name] for name in parameters}
                linear = sum((delta[name] * gradient.detach()).sum()
                             for name, gradient in zip(variables, gradients))
                squared = sum(value.square().sum() for value in delta.values())
                majorizer = smooth.detach() + linear + squared / (2 * trial_step)
                slack = 10 * torch.finfo(smooth.dtype).eps * (1 + abs(float(smooth.detach())))
                candidate_value = float(candidate_smooth + group_penalty(
                    candidate, lambda_output, lambda_input))
                if (float(candidate_smooth) <= float(majorizer) + slack
                        and candidate_value <= current_value + slack):
                    accepted = True
                    break
            trial_step *= 0.5
        if not accepted:
            raise RuntimeError("surrogate backtracking failed; do not silently keep legacy update")
        mapping_norm = math.sqrt(float(squared)) / trial_step
        parameters = {name: value.detach().clone() for name, value in candidate.items()}
        history.append(candidate_value)
        if mapping_norm <= tolerance:
            converged = True
            break
    return parameters, {
        "objective_history": history, "steps": len(history) - 1,
        "converged": converged, "gradient_mapping_norm": mapping_norm,
        "leader_loss_evaluations": evaluations, "site_gradient_collections": 1,
        "additional_site_gradient_requests": 0,
        "training_path_integrated": False,
    }


def pretrained_linearized_output(
    forward_scaled_update: Callable[[torch.Tensor], torch.Tensor],
    prototype: torch.Tensor,
) -> torch.Tensor:
    """Compute f(W0) + Df(W0)[Delta] through a single scalar-direction JVP.

    Contract: the callback computes f(W0 + t*Delta) with deterministic frozen
    base weights and Delta=scaled(output_factor @ input_factor) at ALL adapted
    blocks. In PEFT, multiply only the output factor (lora_B) by t, not both
    factors. Multiplying both would create t**2 and an incorrect zero derivative.
    Captured input/output factors must retain their autograd graph.

    The JVP returns the model output direction without constructing G_W0 or
    dense Delta matrices. Real model integration still requires tests for
    functional_call, attention, checkpointing and model side effects.
    """
    if not isinstance(prototype, torch.Tensor) or not prototype.is_floating_point():
        raise ValueError("prototype must be a floating-point tensor")
    zero = prototype.new_zeros(())
    base, direction = torch.func.jvp(
        forward_scaled_update, (zero,), (torch.ones_like(zero),)
    )
    if (not isinstance(base, torch.Tensor) or not isinstance(direction, torch.Tensor)
            or base.shape != direction.shape):
        raise ValueError("scaled-update forward must return one tensor")
    if not bool(torch.isfinite(base).all()) or not bool(torch.isfinite(direction).all()):
        raise ValueError("nonfinite pretrained linearization")
    if base.dtype in (torch.bfloat16, torch.float16) or direction.dtype in (torch.bfloat16, torch.float16):
        return base.float() + direction.float()
    return base + direction

