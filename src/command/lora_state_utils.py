"""Utilities for normalizing and de-duplicating PEFT LoRA state keys."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch


def canonical_lora_key(name: str) -> str:
    """Return the PEFT key used by the Qwen adapter template.

    Round snapshots have appeared with ``model.layers`` as well as one or
    two ``base_model.model`` wrappers.  They can also contain an adapter name
    between ``lora_A`` or ``lora_B`` and ``weight``.  The evaluator consumes
    the fully wrapped key, so these spellings must resolve to one key.
    """

    parts = str(name).split(".")
    for marker in ("lora_A", "lora_B"):
        if marker not in parts:
            continue
        marker_index = parts.index(marker)
        parts = parts[: marker_index + 1] + ["weight"]
        break

    normalized = ".".join(parts)
    model_layers_index = normalized.find("model.layers.")
    if model_layers_index >= 0:
        return f"base_model.model.{normalized[model_layers_index:]}"
    if normalized.startswith("base_model.model."):
        return normalized
    if normalized.startswith("model."):
        return f"base_model.model.{normalized}"
    return normalized


def _candidate_score(raw_name: str, tensor: torch.Tensor) -> tuple[int, float, int, int]:
    """Prefer a populated candidate when duplicate wrappers are present."""

    value = tensor.detach().to(device="cpu")
    finite = torch.nan_to_num(value.float(), nan=0.0, posinf=0.0, neginf=0.0)
    nonzero = int(torch.count_nonzero(finite).item())
    norm = float(torch.linalg.vector_norm(finite.reshape(-1)).item())
    is_canonical = int(str(raw_name).startswith("base_model.model.model."))
    return nonzero, norm, int(value.numel()), is_canonical


def canonicalize_lora_state(
    state: Mapping[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Normalize LoRA keys and deterministically resolve duplicate tensors."""

    canonical: dict[str, torch.Tensor] = {}
    origins: dict[str, str] = {}
    duplicate_key_count = 0
    replaced_duplicate_count = 0

    for raw_name, tensor in state.items():
        if not torch.is_tensor(tensor):
            continue
        key = canonical_lora_key(str(raw_name))
        candidate = tensor.detach().cpu()
        current = canonical.get(key)
        if current is None:
            canonical[key] = candidate
            origins[key] = str(raw_name)
            continue

        duplicate_key_count += 1
        current_name = origins[key]
        if _candidate_score(str(raw_name), candidate) > _candidate_score(
            current_name, current
        ):
            canonical[key] = candidate
            origins[key] = str(raw_name)
            replaced_duplicate_count += 1

    return canonical, {
        "raw_tensor_count": sum(
            1 for value in state.values() if torch.is_tensor(value)
        ),
        "canonical_tensor_count": len(canonical),
        "duplicate_key_count": duplicate_key_count,
        "replaced_duplicate_count": replaced_duplicate_count,
    }


def merge_shared_lora_a(old_state, shared_state):
    """Align PEFT namespaces; update shared A only and retain personalized B."""
    old, _ = canonicalize_lora_state(old_state)
    shared, _ = canonicalize_lora_state({k:v for k,v in shared_state.items() if "lora_A" in str(k)})
    expected={k for k in old if "lora_A" in k}
    if not expected or set(shared)!=expected:
        raise ValueError("FedSA shared-A coverage mismatch: expected=%d received=%d" %
                         (len(expected),len(shared)))
    for key,value in shared.items():
        if old[key].shape!=value.shape:
            raise ValueError("FedSA shared-A tensor shape mismatch")
    merged=dict(old)
    merged.update(shared)
    return merged
