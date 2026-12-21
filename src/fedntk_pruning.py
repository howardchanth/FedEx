from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _clamp_unit(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def _is_lora_a_name(name: str) -> bool:
    return "lora_A" in name


def _is_lora_b_name(name: str) -> bool:
    return "lora_B" in name


def apply_bounded_lora_threshold(
    named_tensors: Mapping[str, torch.Tensor],
    *,
    base_threshold: float,
    threshold_a: float | None = None,
    threshold_b: float | None = None,
    max_layer_sparsity: float = 0.95,
    max_lora_b_sparsity: float = 0.80,
    min_layer_nonzero: int = 64,
) -> dict[str, Any]:
    """Hard-threshold LoRA tensors while preserving a minimum active support.

    The FedEx surrogate is sensitive to LoRA-B collapse because these matrices
    map the low-rank coordinates back into the model update. A scalar global
    threshold can therefore produce a sparse adapter that is numerically valid
    but predictively trivial. This helper keeps the thresholding explicit while
    enforcing per-layer support constraints.
    """

    base_threshold = _as_float(base_threshold, 0.0)
    threshold_a = _as_float(threshold_a, base_threshold)
    threshold_b = _as_float(threshold_b, base_threshold)
    max_layer_sparsity = _clamp_unit(max_layer_sparsity)
    max_lora_b_sparsity = _clamp_unit(max_lora_b_sparsity)
    try:
        min_layer_nonzero = max(int(min_layer_nonzero), 0)
    except (TypeError, ValueError):
        min_layer_nonzero = 64

    stats: dict[str, Any] = {
        "enabled": int(threshold_a > 0 or threshold_b > 0),
        "threshold": float(base_threshold),
        "threshold_a": float(threshold_a),
        "threshold_b": float(threshold_b),
        "max_layer_sparsity": float(max_layer_sparsity),
        "max_lora_b_sparsity": float(max_lora_b_sparsity),
        "min_layer_nonzero": int(min_layer_nonzero),
        "layers": 0,
        "total": 0,
        "total_entries": 0,
        "pruned_nonzero": 0,
        "lora_a_total_entries": 0,
        "lora_b_total_entries": 0,
        "lora_a_pruned_nonzero": 0,
        "lora_b_pruned_nonzero": 0,
        "capped_layers": 0,
    }

    if not stats["enabled"]:
        return stats

    with torch.no_grad():
        for name, tensor in named_tensors.items():
            if not isinstance(name, str):
                continue
            is_lora_a = _is_lora_a_name(name)
            is_lora_b = _is_lora_b_name(name)
            if not is_lora_a and not is_lora_b:
                continue
            if not torch.is_tensor(tensor):
                continue

            stats["layers"] += 1
            entry_count = int(tensor.numel())
            stats["total"] += entry_count
            stats["total_entries"] += entry_count
            if is_lora_b:
                stats["lora_b_total_entries"] += entry_count
                threshold = threshold_b
                max_sparsity = min(max_layer_sparsity, max_lora_b_sparsity)
            else:
                stats["lora_a_total_entries"] += entry_count
                threshold = threshold_a
                max_sparsity = max_layer_sparsity

            if entry_count == 0 or threshold <= 0:
                continue

            detached = tensor.detach()
            nonzero_mask = detached != 0
            candidate_mask = (detached.abs() <= threshold) & nonzero_mask
            candidate_count = int(candidate_mask.sum().item())
            if candidate_count <= 0:
                continue

            current_zero = int((~nonzero_mask).sum().item())
            layer_min_nonzero = min(min_layer_nonzero, entry_count)
            max_zero_by_sparsity = int(max_sparsity * entry_count)
            max_zero_by_support = entry_count - layer_min_nonzero
            target_max_zero = max(0, min(max_zero_by_sparsity, max_zero_by_support))
            allowed_new_zero = max(0, target_max_zero - current_zero)

            prune_mask = candidate_mask
            pruned_count = candidate_count
            if candidate_count > allowed_new_zero:
                stats["capped_layers"] += 1
                pruned_count = int(allowed_new_zero)
                if pruned_count <= 0:
                    prune_mask = torch.zeros_like(candidate_mask, dtype=torch.bool)
                else:
                    flat_candidates = torch.nonzero(
                        candidate_mask.reshape(-1), as_tuple=False
                    ).reshape(-1)
                    flat_values = detached.abs().reshape(-1)[flat_candidates]
                    keep_indices = torch.topk(
                        flat_values, k=pruned_count, largest=False
                    ).indices
                    flat_mask = torch.zeros(
                        candidate_mask.numel(),
                        dtype=torch.bool,
                        device=candidate_mask.device,
                    )
                    flat_mask[flat_candidates[keep_indices]] = True
                    prune_mask = flat_mask.reshape_as(candidate_mask)

            if pruned_count <= 0:
                continue
            tensor.masked_fill_(prune_mask, 0.0)
            stats["pruned_nonzero"] += pruned_count
            if is_lora_b:
                stats["lora_b_pruned_nonzero"] += pruned_count
            else:
                stats["lora_a_pruned_nonzero"] += pruned_count

    return stats
