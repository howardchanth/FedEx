"""Paper one-shot exchange preparation; leader-local optimization is still pending.

This protocol does NOT replace the final surrogate optimizer with a pooled step.
Its round snapshots must not be exported as completed FedEx models.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import torch

from src.command.lora_state_utils import canonicalize_lora_state
from src.fedex_paper_math import (
    _pairs, balanced_lora_state, sample_weighted_gradients, frozen_correction,
)

VERSION = "paper_ntk_group_v1"


def factor_point_digest(parameters: Mapping[str, torch.Tensor]) -> str:
    canonical, _ = canonicalize_lora_state(parameters)
    _pairs(canonical)
    digest = hashlib.sha256()
    for name, value in sorted(canonical.items()):
        digest.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode())
        digest.update(value.detach().to(device="cpu", dtype=torch.float64)
                      .contiguous().numpy().tobytes())
    return digest.hexdigest()


def validate_batch_digests(batch_digests, expected_worker_ids):
    if not isinstance(batch_digests, Mapping) or set(batch_digests) != set(expected_worker_ids):
        raise ValueError("incomplete worker batch provenance")
    for value in batch_digests.values():
        if (not isinstance(value, str) or len(value) != 64
                or any(c not in "0123456789abcdef" for c in value)):
            raise ValueError("invalid worker batch SHA256")
    return dict(batch_digests)


def pooling_counts(sample_counts):
    """FEDEX_FIX_SITE_WEIGHTING (opt-in). 'sample' (default) = the paper's n_k / sum n_k;
    'uniform' = every configured site weighs 1/K; 'sqrt' = w_k proportional to sqrt(n_k), passed as integer weights
    round(sqrt(n_k) * 1e6) because the pooling helper accepts integer counts only. The payload keeps the true sample
    counts either way."""
    mode = os.environ.get("FEDEX_FIX_SITE_WEIGHTING", "sample").strip() or "sample"
    if mode == "sample":
        return sample_counts
    if mode == "uniform":
        return {site: 1 for site in sample_counts}
    if mode == "sqrt":
        return {site: int(round(float(n) ** 0.5 * 1_000_000)) for site, n in sample_counts.items()}
    raise ValueError("FEDEX_FIX_SITE_WEIGHTING must be sample, uniform or sqrt")


def prepare_correction(parameters, site_gradients, sample_counts,
                       point_digests, leader_id, expected_worker_ids, batch_digests=None):
    expected = set(expected_worker_ids)
    if (set(site_gradients) != expected or set(sample_counts) != expected
            or set(point_digests) != expected or leader_id not in expected):
        raise ValueError("incomplete configured-worker coverage")
    point = factor_point_digest(parameters)
    if any(value != point for value in point_digests.values()):
        raise ValueError("site gradients are not at the same balanced broadcast point")
    batch_proof = (None if batch_digests is None else
                   validate_batch_digests(batch_digests, expected))
    # FEDEX_FIX (opt-in): uniform or sqrt site weights in the pooled gradient.
    pooled = sample_weighted_gradients(site_gradients, pooling_counts(sample_counts))
    leader = site_gradients[leader_id]
    correction = frozen_correction(parameters, pooled, leader)
    return {
        "version": VERSION, "common_point_sha256": point,
        "leader_worker_id": leader_id, "sample_counts": dict(sample_counts),
        "batch_sha256_by_worker": batch_proof,
        "base_parameter": {n: v.detach().cpu().clone() for n, v in parameters.items()},
        "pooled_gradient": {n: v.detach().cpu().clone() for n, v in pooled.items()},
        "leader_gradient": {n: v.detach().cpu().clone() for n, v in leader.items()},
        "correction": {n: v.detach().cpu().clone() for n, v in correction.items()},
        "site_gradient_collections": 1, "additional_site_gradient_requests": 0,
        "leader_optimization_complete": False,
    }


def _artifact_dir():
    # Constrain all artifacts to the approved run layout/root.
    root = Path(__file__).resolve().parents[1]
    session_value = os.environ.get("SESSION_DIR", "").strip()
    diagnostics_value = os.environ.get("NTK_DIAGNOSTICS_PATH", "").strip()
    if not session_value or not diagnostics_value:
        raise ValueError("paper exchange requires SESSION_DIR and NTK_DIAGNOSTICS_PATH")
    session = Path(session_value).resolve()
    artifacts = Path(diagnostics_value).resolve().parent
    if (not artifacts.is_relative_to(root) or not session.is_relative_to(root)
            or artifacts != session.parent / "artifacts"):
        raise ValueError("paper exchange requires the approved run/artifacts layout")
    artifacts.mkdir(parents=True, exist_ok=True)
    return artifacts


def _atomic_status(path, status):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent,
                                     prefix=path.name + ".", delete=False) as handle:
        json.dump(status, handle, indent=2)
        handle.write("\n")
        temporary = handle.name
    os.replace(temporary, path)


def aggregate_paper_exchange(algorithm):
    """Opt-in server integration: balance once, collect once, prepare correction.

    The caller returns balanced factors after the gradient collection with
    ntk_surrogate_update_complete=False. Final leader-local optimization/export
    must consume the immutable payload through a separately validated handoff.
    """
    from distributed_learning_simulation.message import ParameterMessage
    count = int(getattr(algorithm.config, "worker_number", 0))
    if count <= 0:
        raise ValueError("paper exchange requires configured worker_number")
    expected = set(range(count))
    leader = algorithm._get_leader_worker_id()
    if leader not in expected or set(algorithm._all_worker_data) != expected:
        raise ValueError("incomplete configured-worker coverage")
    messages = algorithm._all_worker_data
    phase = algorithm._current_phase
    if phase not in {"leader_init", "federated_round"}:
        raise ValueError("unsupported paper exchange phase")
    for worker_id, message in messages.items():
        if not isinstance(message, ParameterMessage):
            raise ValueError("paper exchange requires parameter messages")
        data = message.other_data
        if (data.get("ntk_phase") != phase
                or data.get("ntk_paper_objective_version") != VERSION
                or data.get("ntk_paper_objective") is not True):
            raise ValueError("paper exchange cannot use legacy/mixed worker objectives")
        transport = ("leader_init_full" if worker_id == leader or parallel_local() else "leader_init_empty"
                     ) if phase == "leader_init" else "gradient_only"
        if data.get("ntk_parameter_transport") != transport:
            raise ValueError("paper exchange transport contract violated")
    artifacts = _artifact_dir()
    status_path = artifacts / "paper_exchange_status.json"
    if phase == "leader_init":
        if getattr(algorithm, "_paper_exchange_initialized", False) or status_path.exists():
            raise RuntimeError("paper initialization already attempted; inspect, do not repeat")
        if not parallel_local() and any(float(messages[w].aggregation_weight or 0) != 0
               for w in expected if w != leader):
            raise ValueError("nonleaders must have zero initialization weight")
        if parallel_local() and any(float(messages[w].aggregation_weight or 0) <= 0 for w in expected):
            raise ValueError("parallel local training: every site must report its record count")
        # Preserve the leader's native factor storage precision. The legacy
        # extractor always promotes to float64; after SVD those newly computed
        # values cannot be loaded identically by a float32 adapter. Internal
        # thin QR/SVD still uses float64, then returns the declared native dtype.
        parameter, _ = canonicalize_lora_state(messages[leader].parameter)
        parameter = {name: value.detach().to(device="cpu").clone()
                     for name, value in parameter.items()}
        merge = None
        if parallel_local():   # FEDEX_FIX_PARALLEL_LOCAL (opt-in): every site trained locally; merge their adapters
            uploads = {w: canonicalize_lora_state(messages[w].parameter)[0] for w in sorted(expected)}
            weights = merge_weights(sorted(expected))   # FEDEX_FIX_MERGE_WEIGHTS (opt-in); None when unset
            if merge_sum():   # FEDEX_FIX_MERGE_SUM (opt-in): add the site updates to the chain start, not average
                parameter, merge = summed_site_lora_state(uploads, chain_start_lora_state())
            elif weights is not None:   # FEDEX_FIX_MERGE_WEIGHTS (opt-in): declared site weights instead of 1/K
                parameter, merge = weighted_site_lora_state(uploads, weights)
            else:
                parameter, merge = merged_site_lora_state(uploads)
        parameter = balanced_lora_state(parameter)
        point = factor_point_digest(parameter)
        status = {
            "version": VERSION, "status": "balanced_broadcast_ready",
            "common_point_sha256": point, "worker_ids": sorted(expected),
            "leader_worker_id": leader, "site_gradient_collections": 0,
            "additional_site_gradient_requests": 0,
            "leader_optimization_complete": False,
            "terminal_adapter_export_allowed": False,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        if merge is not None:
            status["parallel_local_merge"] = merge
            with (artifacts / "parallel_local_merge.json").open("x") as handle:   # its own file
                json.dump(merge, handle, indent=1)
        _atomic_status(status_path, status)
        algorithm._paper_exchange_initialized = True
        algorithm._paper_gradient_exchange_consumed = False
    else:
        if (not getattr(algorithm, "_paper_exchange_initialized", False)
                or getattr(algorithm, "_paper_gradient_exchange_consumed", False)):
            raise RuntimeError("paper gradient exchange must occur exactly once after balancing")
        parameter = algorithm._broadcast_lora_parameter
        if not parameter:
            raise ValueError("missing balanced broadcast cache")
        counts, digests, batch_digests = {}, {}, {}
        for worker_id, message in messages.items():
            data = message.other_data
            counts[worker_id] = float(message.aggregation_weight or 0)
            if (data.get("ntk_site_gradient_risk") != "unpenalized_record_mean"
                    or data.get("ntk_gradient_record_count") != counts[worker_id]):
                raise ValueError("site gradient must cover the reported record count without penalty")
            digests[worker_id] = data.get("ntk_broadcast_point_sha256")
            batch_digests[worker_id] = data.get("ntk_gradient_batch_sha256")
        validate_batch_digests(batch_digests, expected)
        payload = prepare_correction(parameter, algorithm._worker_lora_gradients,
                                     counts, digests, leader, expected, batch_digests)
        target = artifacts / "paper_correction.pt"
        # Exclusive creation forbids silently replacing an uncertain/past payload.
        with target.open("xb") as handle:
            torch.save(payload, handle)
        status = {
            "version": VERSION, "status": "leader_correction_pending",
            "common_point_sha256": payload["common_point_sha256"],
            "worker_ids": sorted(expected), "leader_worker_id": leader,
            "sample_counts": counts, "parameter_count": len(parameter),
            "site_gradient_collections": 1, "additional_site_gradient_requests": 0,
            "leader_optimization_complete": False,
            "terminal_adapter_export_allowed": False,
            "correction_payload": str(target),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_status(status_path, status)
        algorithm._paper_gradient_exchange_consumed = True
    algorithm._broadcast_lora_parameter = {
        n: v.detach().clone() for n, v in parameter.items()}
    algorithm._last_surrogate_stats = {
        "ntk_updated_parameter_count": 0, "ntk_skipped_parameter_count": 0,
        "ntk_surrogate_gradient_count": len(parameter) if phase != "leader_init" else 0,
        "ntk_surrogate_update_complete": False,
    }
    template = next(iter(messages.values()))
    return ParameterMessage(
        parameter={n: v.detach().clone() for n, v in algorithm._broadcast_lora_parameter.items()},
        end_training=template.end_training, in_round=template.in_round,
        other_data={
            "ntk_phase": phase, "ntk_paper_objective": True,
            "ntk_paper_objective_version": VERSION,
            "ntk_paper_exchange_status": status["status"],
            "ntk_balanced_broadcast_sha256": status["common_point_sha256"],
            "ntk_surrogate_applied": False, "ntk_surrogate_update_complete": False,
            "ntk_updated_parameter_count": 0, "ntk_skipped_parameter_count": 0,
            "ntk_parameter_transport_complete": True,
            "ntk_parameter_upload_worker_count": (count if parallel_local() else 1) if phase == "leader_init" else 0,
            "ntk_gradient_only_worker_count": 0 if phase == "leader_init" else count,
            "ntk_site_weighting": "sample",
            "ntk_paper_correction_pending": True,
            "ntk_terminal_adapter_export_allowed": False,
        },
    )



def parallel_local():
    """FEDEX_FIX_PARALLEL_LOCAL (opt-in). '1': in the initialization round every site
    trains locally from the same start and uploads its adapter, and the server merges the uploads
    (merged_site_lora_state) before the usual balancing. Unset or '0': the paper's leader-only initialization."""
    value = os.environ.get("FEDEX_FIX_PARALLEL_LOCAL", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError("FEDEX_FIX_PARALLEL_LOCAL must be unset, 0 or 1")
    return value == "1"


def merged_site_lora_state(states):
    """Parallel local merge: the EQUAL-weight average of the sites' rank-r products, sum_k B_k A_k / K, re-factorized to the same
    rank r by a truncated SVD (thin QR of the stacked factors, then a (K r)-by-(K r) SVD, in float64; the output-by-input
    matrix is never formed). Returns balanced factors in the native dtype and diagnostics: per layer, the share of the
    squared singular mass beyond rank r that the truncation discards."""
    workers = sorted(states)
    if len(workers) < 2:
        raise ValueError("parallel merge needs at least two sites")
    first = states[workers[0]]
    if any(set(states[w]) != set(first) for w in workers):
        raise ValueError("parallel merge: the sites uploaded different factor sets")
    pairs = _pairs(first)
    for w in workers:
        _pairs(states[w])   # 2-D, finite, paired shapes and dtypes
        if any(states[w][n].shape != first[n].shape or states[w][n].dtype != first[n].dtype for n in first):
            raise ValueError("parallel merge: the sites disagree on factor shapes or dtypes")
    weight = 1.0 / len(workers)
    result, discarded = {}, []
    with torch.no_grad():
        for input_name, output_name in pairs:
            rank = first[input_name].shape[0]
            outputs = torch.cat([states[w][output_name].detach().cpu().double() * weight for w in workers], dim=1)
            inputs = torch.cat([states[w][input_name].detach().cpu().double() for w in workers], dim=0)
            q_out, r_out = torch.linalg.qr(outputs, mode="reduced")
            q_in, r_in = torch.linalg.qr(inputs.T, mode="reduced")
            u, singular, vh = torch.linalg.svd(r_out @ r_in.T, full_matrices=False)
            total = float(singular.square().sum())
            discarded.append(float(singular[rank:].square().sum()) / total if total > 0 else 0.0)
            root = singular[:rank].clamp_min(0).sqrt()
            result[output_name] = ((q_out @ u[:, :rank]) * root.unsqueeze(0)).to(first[output_name].dtype)
            result[input_name] = (root.unsqueeze(1) * (vh[:rank] @ q_in.T)).to(first[input_name].dtype)
    return result, {"sites": workers, "weights": [weight] * len(workers), "rank": int(first[pairs[0][0]].shape[0]),
                    "layers": len(pairs), "discarded_share_max": max(discarded),
                    "discarded_share_mean": sum(discarded) / len(discarded)}



def merge_sum():
    """FEDEX_FIX_MERGE_SUM (opt-in). '1': the parallel merge ADDS the sites' updates to
    the chain start they all trained from (summed_site_lora_state) instead of averaging the sites' adapters. Requires
    FEDEX_FIX_PARALLEL_LOCAL=1 and a chain start (FEDEX_FIX_CHAIN_FROM). Unset or '0': the equal-weight average."""
    value = os.environ.get("FEDEX_FIX_MERGE_SUM", "").strip()
    if value not in ("", "0", "1"):
        raise ValueError("FEDEX_FIX_MERGE_SUM must be unset, 0 or 1")
    if value == "1" and not (parallel_local() and os.environ.get("FEDEX_FIX_CHAIN_FROM", "").strip()):
        raise ValueError("FEDEX_FIX_MERGE_SUM requires FEDEX_FIX_PARALLEL_LOCAL=1 and a chain start (FEDEX_FIX_CHAIN_FROM)")
    return value == "1"


def chain_start_lora_state():
    """FEDEX_FIX_MERGE_SUM: the declared chain start every site loaded before its local training (FEDEX_FIX_CHAIN_FROM), checked
    against its declaration (sha256, tensor count, finite values) and canonicalized like the sites' uploads."""
    from safetensors.torch import load_file
    folder = Path(os.environ["FEDEX_FIX_CHAIN_FROM"].strip())
    declaration = json.loads((folder / "chain.json").read_text())
    adapter = folder / "adapter_model.safetensors"
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    if digest != declaration.get("adapter_sha256"):
        raise ValueError("merge sum: chain start adapter does not match its declaration")
    state = load_file(str(adapter))
    if len(state) != int(declaration.get("tensor_count", -1)) or not all(bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError("merge sum: chain start adapter is incomplete or not finite")
    canonical, _ = canonicalize_lora_state(state)
    return {"state": canonical, "adapter_sha256": digest}


def summed_site_lora_state(states, start):
    """FEDEX_FIX_MERGE_SUM: P0 + sum_k (B_k A_k - P0) = sum_k B_k A_k - (K - 1) B_0 A_0, where P0 = B_0 A_0 is the chain start every
    site trained from, re-factorized to the same rank r exactly as merged_site_lora_state (thin QR of the stacked factors,
    then a small SVD, in float64; the output-by-input matrix is never formed). Returns balanced factors in the uploads'
    dtype and diagnostics: the mode, the weights, the start's sha256 and, per layer, the share of the squared singular
    mass beyond rank r that the truncation discards."""
    workers = sorted(states)
    if len(workers) < 2:
        raise ValueError("parallel merge needs at least two sites")
    first, base = states[workers[0]], start["state"]
    if any(set(states[w]) != set(first) for w in workers):
        raise ValueError("parallel merge: the sites uploaded different factor sets")
    if set(base) != set(first):
        raise ValueError("merge sum: the chain start and the uploads have different factor sets")
    pairs = _pairs(first)
    _pairs(base)
    for w in workers:
        _pairs(states[w])   # 2-D, finite, paired shapes and dtypes
        if any(states[w][n].shape != first[n].shape or states[w][n].dtype != first[n].dtype for n in first):
            raise ValueError("parallel merge: the sites disagree on factor shapes or dtypes")
    if any(base[n].shape != first[n].shape for n in first):
        raise ValueError("merge sum: the chain start and the uploads disagree on factor shapes")
    weights, start_weight = [1.0] * len(workers), 1.0 - len(workers)
    result, discarded = {}, []
    with torch.no_grad():
        for input_name, output_name in pairs:
            rank = first[input_name].shape[0]
            outputs = torch.cat([states[w][output_name].detach().cpu().double() for w in workers]
                                + [base[output_name].detach().cpu().double() * start_weight], dim=1)
            inputs = torch.cat([states[w][input_name].detach().cpu().double() for w in workers]
                               + [base[input_name].detach().cpu().double()], dim=0)
            q_out, r_out = torch.linalg.qr(outputs, mode="reduced")
            q_in, r_in = torch.linalg.qr(inputs.T, mode="reduced")
            u, singular, vh = torch.linalg.svd(r_out @ r_in.T, full_matrices=False)
            total = float(singular.square().sum())
            discarded.append(float(singular[rank:].square().sum()) / total if total > 0 else 0.0)
            root = singular[:rank].clamp_min(0).sqrt()
            result[output_name] = ((q_out @ u[:, :rank]) * root.unsqueeze(0)).to(first[output_name].dtype)
            result[input_name] = (root.unsqueeze(1) * (vh[:rank] @ q_in.T)).to(first[input_name].dtype)
    return result, {"mode": "sum", "sites": workers, "weights": weights, "start_weight": start_weight,
                    "start_adapter_sha256": start["adapter_sha256"], "rank": int(first[pairs[0][0]].shape[0]),
                    "layers": len(pairs), "discarded_share_max": max(discarded),
                    "discarded_share_mean": sum(discarded) / len(discarded)}



def merge_weights(workers):
    """FEDEX_FIX_MERGE_WEIGHTS (opt-in). One weight per site in worker-id order, comma
    separated, each finite and > 0, summing to 1 (within 1e-9): the parallel merge is then sum_k w_k B_k A_k instead of the
    equal-weight average. Requires FEDEX_FIX_PARALLEL_LOCAL=1 and is refused together with FEDEX_FIX_MERGE_SUM=1.
    Unset: None (the equal-weight average)."""
    text = os.environ.get("FEDEX_FIX_MERGE_WEIGHTS", "").strip()
    if not text:
        return None
    if not parallel_local():
        raise ValueError("FEDEX_FIX_MERGE_WEIGHTS requires FEDEX_FIX_PARALLEL_LOCAL=1")
    if merge_sum():
        raise ValueError("FEDEX_FIX_MERGE_WEIGHTS cannot be combined with FEDEX_FIX_MERGE_SUM=1")
    try:
        weights = [float(x) for x in text.split(",")]
    except ValueError:
        raise ValueError("FEDEX_FIX_MERGE_WEIGHTS must be comma-separated numbers") from None
    if len(weights) != len(workers):
        raise ValueError("FEDEX_FIX_MERGE_WEIGHTS needs one weight per site")
    if not all(0 < w < float("inf") for w in weights) or abs(sum(weights) - 1.0) > 1e-9:   # nan fails 0 < w
        raise ValueError("FEDEX_FIX_MERGE_WEIGHTS must be positive and sum to 1")
    return weights


def weighted_site_lora_state(states, weights):
    """FEDEX_FIX_MERGE_WEIGHTS: sum_k w_k B_k A_k with the declared weights (worker-id order), re-factorized to the same rank r exactly
    as merged_site_lora_state (thin QR of the stacked factors, then a small SVD, in float64; the output-by-input matrix is
    never formed). Weights summing to 1 make this P0 + sum_k w_k (B_k A_k - P0) for any common start P0. Returns balanced
    factors in the uploads' dtype and diagnostics: the mode, the weights and, per layer, the discarded singular mass share."""
    workers = sorted(states)
    if len(workers) < 2:
        raise ValueError("parallel merge needs at least two sites")
    if len(weights) != len(workers):
        raise ValueError("weighted merge: one weight per site")
    first = states[workers[0]]
    if any(set(states[w]) != set(first) for w in workers):
        raise ValueError("parallel merge: the sites uploaded different factor sets")
    pairs = _pairs(first)
    for w in workers:
        _pairs(states[w])   # 2-D, finite, paired shapes and dtypes
        if any(states[w][n].shape != first[n].shape or states[w][n].dtype != first[n].dtype for n in first):
            raise ValueError("parallel merge: the sites disagree on factor shapes or dtypes")
    result, discarded = {}, []
    with torch.no_grad():
        for input_name, output_name in pairs:
            rank = first[input_name].shape[0]
            outputs = torch.cat([states[w][output_name].detach().cpu().double() * weight
                                 for w, weight in zip(workers, weights)], dim=1)
            inputs = torch.cat([states[w][input_name].detach().cpu().double() for w in workers], dim=0)
            q_out, r_out = torch.linalg.qr(outputs, mode="reduced")
            q_in, r_in = torch.linalg.qr(inputs.T, mode="reduced")
            u, singular, vh = torch.linalg.svd(r_out @ r_in.T, full_matrices=False)
            total = float(singular.square().sum())
            discarded.append(float(singular[rank:].square().sum()) / total if total > 0 else 0.0)
            root = singular[:rank].clamp_min(0).sqrt()
            result[output_name] = ((q_out @ u[:, :rank]) * root.unsqueeze(0)).to(first[output_name].dtype)
            result[input_name] = (root.unsqueeze(1) * (vh[:rank] @ q_in.T)).to(first[input_name].dtype)
    return result, {"mode": "weighted", "sites": workers, "weights": [float(w) for w in weights],
                    "rank": int(first[pairs[0][0]].shape[0]), "layers": len(pairs), "discarded_share_max": max(discarded),
                    "discarded_share_mean": sum(discarded) / len(discarded)}
