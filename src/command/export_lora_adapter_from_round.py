#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

try:
    from .lora_state_utils import canonicalize_lora_state
except ImportError:  # pragma: no cover - supports direct script execution
    from lora_state_utils import canonicalize_lora_state

try:
    from safetensors.torch import save_file as save_safetensors
except Exception:
    save_safetensors = None


ROUND_RE = re.compile(r"round_(\d+)\.pk$")


def _round_index(path: Path) -> int:
    match = ROUND_RE.search(path.name)
    if not match:
        return -1
    return int(match.group(1))


def _collect_lora_state(state: Any) -> dict[str, torch.Tensor]:
    result: dict[str, torch.Tensor] = {}
    visited: set[int] = set()

    def _walk(obj: Any) -> None:
        if obj is None:
            return
        oid = id(obj)
        if oid in visited:
            return
        visited.add(oid)

        if torch.is_tensor(obj):
            return

        if isinstance(obj, Mapping):
            for key, value in obj.items():
                name = str(key)
                if ("lora_A" in name or "lora_B" in name) and torch.is_tensor(value):
                    result[name] = value.detach().cpu()
                else:
                    _walk(value)
            return

        parameter = getattr(obj, "parameter", None)
        if parameter is not None:
            _walk(parameter)

        for attr in ("delta_parameter", "old_parameter", "new_parameter", "state_dict"):
            value = getattr(obj, attr, None)
            if value is not None:
                _walk(value)

        if hasattr(obj, "__dict__"):
            for value in vars(obj).values():
                _walk(value)
            return

        if isinstance(obj, (list, tuple, set)):
            for item in obj:
                _walk(item)

    _walk(state)
    return result


def _extract_lora_state(state: Any) -> dict[str, torch.Tensor]:
    canonical, _ = canonicalize_lora_state(_collect_lora_state(state))
    return canonical


def _extract_lora_state_with_metadata(
    state: Any,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    return canonicalize_lora_state(_collect_lora_state(state))


def _find_latest_round_file(session_dir: Path) -> Path | None:
    candidates: list[Path] = []
    for aggregated_dir in (
        session_dir / "server" / "aggregated_model",
        session_dir / "aggregated_model",
    ):
        if aggregated_dir.is_dir():
            candidates.extend(aggregated_dir.glob("round_*.pk"))
    if not candidates:
        return None
    return sorted(candidates, key=_round_index)[-1]


def _find_template_adapter(session_dir: Path) -> Path | None:
    candidates: list[Path] = []
    server_adapter = session_dir / "server" / "SFTTrainer"
    if server_adapter.is_dir():
        candidates.append(server_adapter)
    candidates.extend(sorted(session_dir.glob("worker_*/SFTTrainer")))
    candidates.extend(sorted(session_dir.glob("**/SFTTrainer")))

    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except Exception:
            resolved = candidate
        if resolved in seen:
            continue
        seen.add(resolved)
        if (candidate / "adapter_config.json").is_file():
            return candidate
    return None


def _convert_dtype(tensor: torch.Tensor, dtype_name: str) -> torch.Tensor:
    dtype_name = dtype_name.strip().lower()
    if dtype_name in {"auto", ""}:
        return tensor
    dtype_by_name = {
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    dtype = dtype_by_name.get(dtype_name)
    if dtype is None:
        raise ValueError(f"unsupported dtype: {dtype_name}")
    if torch.is_floating_point(tensor):
        return tensor.to(dtype=dtype)
    return tensor


def _copy_adapter_metadata(template_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("adapter_config.json", "README.md"):
        source = template_dir / name
        destination = output_dir / name
        if source.is_file() and source.resolve() != destination.resolve():
            shutil.copy2(source, destination)


def export_adapter(
    *,
    session_dir: Path,
    round_file: Path | None,
    template_adapter_dir: Path | None,
    output_dir: Path,
    dtype: str,
) -> dict[str, Any]:
    paper_status = session_dir.resolve().parent / "artifacts" / "paper_exchange_status.json"
    if paper_status.exists():
        # These round files contain initialization/gradient-exchange snapshots,
        # never the final leader-local solution, even after optimization ends.
        raise RuntimeError(
            "paper exchange round is not a final adapter; export the completed "
            "leader-local optimizer adapter through its validated handoff"
        )
    if round_file is None:
        round_file = _find_latest_round_file(session_dir)
    if round_file is None or not round_file.is_file():
        raise FileNotFoundError(f"no round_*.pk file found under {session_dir}")

    if template_adapter_dir is None:
        template_adapter_dir = _find_template_adapter(session_dir)
    if template_adapter_dir is None or not (template_adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(
            "no template PEFT adapter_config.json found under "
            f"{session_dir}; cannot export aggregate adapter"
        )

    with round_file.open("rb") as f:
        payload = pickle.load(f)
    lora_state, state_metadata = _extract_lora_state_with_metadata(payload)
    if not lora_state:
        raise RuntimeError(f"no LoRA tensors found in {round_file}")

    output_dir.mkdir(parents=True, exist_ok=True)
    _copy_adapter_metadata(template_adapter_dir, output_dir)
    converted = {
        name: _convert_dtype(tensor.contiguous(), dtype)
        for name, tensor in sorted(lora_state.items())
    }

    if save_safetensors is not None:
        adapter_path = output_dir / "adapter_model.safetensors"
        save_safetensors(converted, str(adapter_path))
        legacy_bin = output_dir / "adapter_model.bin"
        if legacy_bin.exists():
            legacy_bin.unlink()
    else:
        adapter_path = output_dir / "adapter_model.bin"
        torch.save(converted, adapter_path)
        legacy_safe = output_dir / "adapter_model.safetensors"
        if legacy_safe.exists():
            legacy_safe.unlink()

    metadata = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_round_file": str(round_file),
        "source_round": _round_index(round_file),
        "template_adapter_dir": str(template_adapter_dir),
        "output_dir": str(output_dir),
        "tensor_count": len(converted),
        "raw_tensor_count": state_metadata["raw_tensor_count"],
        "canonical_tensor_count": state_metadata["canonical_tensor_count"],
        "duplicate_key_count": state_metadata["duplicate_key_count"],
        "replaced_duplicate_count": state_metadata["replaced_duplicate_count"],
        "canonicalization": "peft_model_layers_with_populated_duplicate_preference",
        "dtype": dtype,
        "adapter_file": str(adapter_path),
    }
    with (output_dir / "adapter_export_latest.json").open("w", encoding="utf8") as f:
        json.dump(metadata, f, indent=2, sort_keys=True)
        f.write("\n")
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export a FedNTK aggregated round_*.pk LoRA state as a PEFT adapter."
    )
    parser.add_argument("--session_dir", required=True, type=Path)
    parser.add_argument("--round_file", default=None, type=Path)
    parser.add_argument("--template_adapter_dir", default=None, type=Path)
    parser.add_argument("--output_dir", default=None, type=Path)
    parser.add_argument("--dtype", default="bfloat16")
    args = parser.parse_args()

    session_dir = args.session_dir.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else session_dir / "server" / "SFTTrainer"
    )
    metadata = export_adapter(
        session_dir=session_dir,
        round_file=args.round_file.expanduser().resolve() if args.round_file else None,
        template_adapter_dir=(
            args.template_adapter_dir.expanduser().resolve()
            if args.template_adapter_dir
            else None
        ),
        output_dir=output_dir,
        dtype=args.dtype,
    )
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
