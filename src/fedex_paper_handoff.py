"""Exclusive final leader-adapter handoff; not a production activation switch.

Only this completed local solution is eligible for terminal evaluation. Server
round snapshots remain balanced pre-correction points, never final adapters.
"""
from __future__ import annotations

import copy
# Final publication uses an exclusive symlink to an immutable complete bundle.
from datetime import datetime, timezone
import hashlib
import json
import math
import re
import os
from pathlib import Path
import tempfile

import torch
from safetensors.torch import load_file, save_file

from src.command.lora_state_utils import canonicalize_lora_state
from src.fedex_paper_exchange import (
    VERSION, _atomic_status, factor_point_digest, validate_batch_digests,
)
from src.fedex_paper_math import _pairs

ROOT = Path(__file__).resolve().parents[1]
ROLE = "completed_paper_leader_correction"


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _paths(run_dir):
    run = Path(run_dir).resolve(strict=True)
    if not run.is_relative_to(ROOT.resolve()) or run == ROOT.resolve():
        raise ValueError("handoff must remain inside an approved run directory")
    artifacts = run / "artifacts"
    if not artifacts.is_dir() or artifacts.is_symlink():
        raise ValueError("missing or symlinked run artifacts")
    return run, artifacts


def _read(path):
    if path.is_symlink():
        raise ValueError("symlinked handoff metadata")
    with path.open() as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError("handoff metadata must be an object")
    return value


def _counts(value):
    if not isinstance(value, dict) or not value:
        raise ValueError("missing sample counts")
    result = {}
    for key, count in value.items():
        if (str(int(key)) != str(key) or isinstance(count, bool)
                or not isinstance(count, (float, int)) or not math.isfinite(count)
                or count <= 0 or count != int(count)):
            raise ValueError("invalid worker/sample counts")
        result[int(key)] = int(count)
    return result


def _publish_directory(staging, final):
    # The remote filesystem rejects renameat2(RENAME_NOREPLACE) with EINVAL.
    # Exclusive symlink creation atomically publishes a complete immutable
    # bundle without replacing any existing file, directory, or dangling link.
    if staging.parent != final.parent or not staging.name.startswith(".paper_final_adapter."):
        raise ValueError("invalid immutable bundle location")
    os.symlink(staging.name, final, target_is_directory=True)


def _validate_optimization(stats, payload, tolerance):
    history = stats.get("objective_history", [])
    mapping = stats.get("gradient_mapping_norm", math.inf)
    if (stats.get("returned_point_certificate_checked") is not True
            or stats.get("gradient_mapping_point") != "returned_adapter"
            or type(stats.get("gradient_mapping_step_size")) not in (int, float)
            or not isinstance(stats.get("gradient_mapping_factor_sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", stats["gradient_mapping_factor_sha256"]) is None
            or not math.isfinite(stats["gradient_mapping_step_size"])
            or stats["gradient_mapping_step_size"] <= 0
            or stats.get("version") != VERSION or stats.get("converged") is not True
            or type(stats.get("steps")) is not int or stats["steps"] < 1
            or len(history) != stats["steps"] + 1
            or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in history)
            or not isinstance(mapping, (int, float)) or not math.isfinite(mapping)
            or mapping < 0 or mapping > tolerance
            # FEDEX_FIX: float noise at a converged point refused the export
            or any(b > a + 1e-5 * (1 + abs(a)) for a, b in zip(history, history[1:]))
            or stats.get("initial_gradient_identity_passed") is not True
            or stats.get("leader_batch_provenance_verified") is not True
            or stats.get("site_gradient_collections") != 1
            or stats.get("additional_site_gradient_requests") != 0
            or stats.get("model_and_payload_mutated") is not False
            or stats.get("leader_record_count") != payload["sample_counts"][payload["leader_worker_id"]]
            or stats.get("leader_batch_sha256") !=
               payload["batch_sha256_by_worker"][payload["leader_worker_id"]]):
        raise ValueError("unfinished or invalid leader optimization; final export prohibited")


def finalize_paper_correction(run_dir, trainer, batch_factory, *,
                              step_size, max_steps, tolerance=1e-6):
    """Consume one saved correction once, solve locally, publish a new bundle.

    This callable is deliberately not enabled in the job launcher yet. Numerical
    convergence is not proof of a global minimum, useful F1, or production memory.
    """
    if not isinstance(tolerance, (int, float)) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("predeclared positive convergence tolerance required")
    run, artifacts = _paths(run_dir)
    status_path = artifacts / "paper_exchange_status.json"
    status = _read(status_path)
    payload_path = artifacts / "paper_correction.pt"
    final = run / "paper_final_adapter"
    attempt_path = artifacts / "paper_leader_attempt.json"
    if (status.get("version") != VERSION or status.get("status") != "leader_correction_pending"
            or status.get("leader_optimization_complete") is not False
            or status.get("terminal_adapter_export_allowed") is not False
            or status.get("site_gradient_collections") != 1
            or status.get("additional_site_gradient_requests") != 0
            or status.get("correction_payload") != str(payload_path)
            or payload_path.is_symlink() or not payload_path.is_file()):
        raise ValueError("invalid pending correction handoff")
    if os.path.lexists(final) or os.path.lexists(attempt_path):
        raise RuntimeError("leader handoff already attempted; inspect, never repeat blindly")
    payload_hash = _digest(payload_path)
    payload = torch.load(payload_path, map_location="cpu", weights_only=True)
    counts = _counts(payload.get("sample_counts"))
    proof = validate_batch_digests(payload.get("batch_sha256_by_worker"), counts)
    leader = payload.get("leader_worker_id")
    if (payload.get("version") != VERSION or leader not in counts
            or status.get("leader_worker_id") != leader
            or getattr(trainer, "_ntk_worker_id", None) != leader
            or _counts(status.get("sample_counts")) != counts
            or status.get("worker_ids") != sorted(counts)
            or status.get("common_point_sha256") != payload.get("common_point_sha256")
            or payload.get("site_gradient_collections") != 1
            or payload.get("additional_site_gradient_requests") != 0
            or payload.get("leader_optimization_complete") is not False):
        raise ValueError("leader/payload/status mismatch")
    model = getattr(trainer, "model_wrapped", None) or trainer.model
    active = list(model.active_adapters)
    if len(active) != 1 or set(model.peft_config) != set(active):
        raise ValueError("one unmerged LoRA adapter required")
    config = model.peft_config[active[0]]
    if config.modules_to_save or config.bias != "none" or config.use_dora:
        raise ValueError("unsupported non-factor adapter state")
    named = {n: p for n, p in model.named_parameters()
             if ".lora_A." in n or ".lora_B." in n}
    before_point = factor_point_digest(named)
    attempt = {
        "version": VERSION, "status": "optimization_attempted",
        "submission_attempted": False, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "correction_payload_sha256": payload_hash,
        "step_size": step_size, "max_steps": max_steps, "tolerance": tolerance,
        "leader_worker_id": leader,
    }
    with attempt_path.open("x") as handle:
        json.dump(attempt, handle, indent=2)
        handle.write("\n")
    try:
        adapter, stats = trainer.optimize_paper_correction(
            payload, batch_factory, step_size=step_size, max_steps=max_steps, tolerance=tolerance)
        _atomic_status(artifacts / "paper_leader_optimization.json", stats)
        _validate_optimization(stats, payload, tolerance)
        if (stats["gradient_mapping_step_size"] != step_size
                or stats["steps"] > max_steps):
            raise ValueError("returned-point certificate changed declared solver controls")
        if factor_point_digest(named) != before_point or _digest(payload_path) != payload_hash:
            raise ValueError("model or immutable payload mutated during optimization")
        expected, _ = canonicalize_lora_state(named)
        state, _ = canonicalize_lora_state(adapter)
        if (len(state) != len(adapter) or set(state) != set(expected)
                or status.get("parameter_count") != len(state)):
            raise ValueError("final adapter factor coverage mismatch")
        _pairs(state)
        if stats.get("gradient_mapping_factor_sha256") != factor_point_digest(state):
            raise ValueError("returned-point certificate does not bind the final adapter")
        state = {n: v.detach().cpu().contiguous().clone() for n, v in state.items()}
        if any(v.shape != expected[n].shape for n, v in state.items()):
            raise ValueError("final adapter shape mismatch")
        staging = Path(tempfile.mkdtemp(prefix=".paper_final_adapter.", dir=run))
        save_file(state, str(staging / "adapter_model.safetensors"))
        saved_config = copy.deepcopy(config)
        saved_config.inference_mode = True
        saved_config.save_pretrained(staging)
        final_point = factor_point_digest(state)
        if factor_point_digest(load_file(str(staging / "adapter_model.safetensors"))) != final_point:
            raise ValueError("final adapter readback mismatch")
        provenance = {
            "version": VERSION, "role": ROLE, "common_point_sha256": payload["common_point_sha256"],
            "final_factor_sha256": final_point, "correction_payload_sha256": payload_hash,
            "adapter_sha256": _digest(staging / "adapter_model.safetensors"),
            "config_sha256": _digest(staging / "adapter_config.json"),
            "sample_counts": counts, "worker_ids": sorted(counts), "leader_worker_id": leader,
            "batch_sha256_by_worker": proof, "leader_batch_sha256": stats["leader_batch_sha256"],
            "updated_parameter_count": len(state), "skipped_parameter_count": 0,
            "site_gradient_collections": 1, "additional_site_gradient_requests": 0,
            "optimization": stats, "convergence_tolerance": tolerance,
            "lora_B_nonzero_elements": sum(int(torch.count_nonzero(v)) for n, v in state.items()
                                          if ".lora_B." in n),
            "production_workflow_enabled": False, "immutable_bundle_path": str(staging),
        }
        _atomic_status(staging / "fedex_paper_provenance.json", provenance)
        _publish_directory(staging, final)
        status.update(
            status="leader_correction_completed", leader_optimization_complete=True,
            terminal_adapter_export_allowed=True, terminal_adapter_path=str(final),
            final_factor_sha256=final_point, adapter_sha256=provenance["adapter_sha256"],
            config_sha256=provenance["config_sha256"], correction_payload_sha256=payload_hash,
            immutable_bundle_path=str(staging),
            timestamp_utc=datetime.now(timezone.utc).isoformat())
        _atomic_status(status_path, status)
        attempt.update(status="completed", terminal_adapter_path=str(final))
        _atomic_status(attempt_path, attempt)
        return final
    except Exception as error:
        attempt.update(status="failed_or_unknown", failure_type=type(error).__name__)
        _atomic_status(attempt_path, attempt)
        raise


def resolve_paper_final_adapter(run_dir):
    """Explicit terminal-evaluation selector; never falls back to a server round."""
    run, artifacts = _paths(run_dir)
    status = _read(artifacts / "paper_exchange_status.json")
    final = run / "paper_final_adapter"
    if (status.get("version") != VERSION or status.get("status") != "leader_correction_completed"
            or status.get("leader_optimization_complete") is not True
            or status.get("terminal_adapter_export_allowed") is not True
            or status.get("terminal_adapter_path") != str(final)
            or not final.is_symlink() or not final.is_dir()):
        raise ValueError("no eligible completed leader adapter")
    bundle = final.resolve(strict=True)
    if (bundle.parent != run or not bundle.name.startswith(".paper_final_adapter.")
            or status.get("immutable_bundle_path") != str(bundle)):
        raise ValueError("final link does not identify its approved immutable bundle")
    attempt = _read(artifacts / "paper_leader_attempt.json")
    if (attempt.get("status") != "completed" or attempt.get("version") != VERSION
            or attempt.get("terminal_adapter_path") != str(final)
            or attempt.get("correction_payload_sha256") != status.get("correction_payload_sha256")):
        raise ValueError("unfinished or unknown final publication attempt")
    provenance = _read(final / "fedex_paper_provenance.json")
    if (provenance.get("version") != VERSION or provenance.get("role") != ROLE
            or provenance.get("immutable_bundle_path") != str(bundle)
            or provenance.get("common_point_sha256") != status.get("common_point_sha256")
            or provenance.get("site_gradient_collections") != 1
            or provenance.get("additional_site_gradient_requests") != 0):
        raise ValueError("invalid final adapter provenance")
    for filename, key in (("adapter_model.safetensors", "adapter_sha256"),
                          ("adapter_config.json", "config_sha256")):
        path = final / filename
        if path.is_symlink() or _digest(path) != status.get(key) or _digest(path) != provenance.get(key):
            raise ValueError("final adapter artifact hash mismatch")
    state = load_file(str(final / "adapter_model.safetensors"))
    if (factor_point_digest(state) != status.get("final_factor_sha256")
            or status.get("final_factor_sha256") != provenance.get("final_factor_sha256")
            or _digest(artifacts / "paper_correction.pt") != provenance.get("correction_payload_sha256")):
        raise ValueError("final factor/payload hash mismatch")
    counts = _counts(provenance.get("sample_counts"))
    if (counts != _counts(status.get("sample_counts"))
            or provenance.get("worker_ids") != status.get("worker_ids")
            or provenance.get("leader_worker_id") != status.get("leader_worker_id")
            or provenance.get("correction_payload_sha256") != status.get("correction_payload_sha256")
            or provenance.get("updated_parameter_count") != len(state)
            or len(state) != status.get("parameter_count")
            or provenance.get("skipped_parameter_count") != 0):
        raise ValueError("final artifact/worker provenance mismatch")
    validate_batch_digests({int(k): v for k, v in provenance.get("batch_sha256_by_worker", {}).items()},
                           counts)
    # JSON serializes worker IDs as strings; retain numerical payload IDs here.
    proof_payload = {
        "sample_counts": counts, "leader_worker_id": provenance["leader_worker_id"],
        "batch_sha256_by_worker": {int(k): v for k, v in provenance["batch_sha256_by_worker"].items()},
    }
    _validate_optimization(provenance["optimization"], proof_payload,
                           provenance["convergence_tolerance"])
    stats = provenance["optimization"]
    if (stats["gradient_mapping_factor_sha256"] != factor_point_digest(state)
            or stats["gradient_mapping_step_size"] != attempt.get("step_size")
            or type(attempt.get("max_steps")) is not int
            or stats["steps"] > attempt["max_steps"]):
        raise ValueError("selected final adapter/certificate/declared controls mismatch")
    return final
