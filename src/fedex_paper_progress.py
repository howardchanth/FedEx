"""Bounded work-boundary metadata only: no timers, tensors or metric claims."""
from __future__ import annotations
from datetime import datetime, timezone
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = frozenset({
    "paper_model_prepare_start", "paper_model_prepare_complete",
    "paper_leader_risk_start", "paper_leader_forward_start",
    "paper_leader_forward_complete", "paper_leader_backward_start",
    "paper_leader_backward_complete", "paper_leader_batch_complete",
    "paper_leader_risk_complete", "paper_leader_step_start",
    "paper_leader_step_complete", "paper_leader_solver_return",
})
COUNTS = ("risk_pass", "batch", "records", "step")


def _event(stage, values):
    if stage not in STAGES or set(values) - set(COUNTS):
        raise ValueError("unsupported paper progress event")
    event = {"stage": stage}
    for name in COUNTS:
        value = values.get(name, 0)
        if type(value) is not int or value < 0:
            raise ValueError("paper progress counts require nonnegative integers")
        event[name] = value
    return event


def emit_progress(callback, stage, **counts):
    if callback is None:
        return
    if not callable(callback):
        raise ValueError("paper progress callback must be callable")
    callback(_event(stage, counts))


class PaperProgress:
    """One existing supervisor-compatible file per worker, updated by real work."""
    def __init__(self, directory, worker_id, round_index):
        if type(worker_id) is not int or worker_id < 0 or round_index not in (1, 2):
            raise ValueError("explicit paper worker/phase required")
        if type(round_index) is not int:
            raise ValueError("integer paper phase required")
        path = Path(directory)
        root = ROOT.resolve(strict=True)
        if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_dir():
            raise ValueError("paper progress requires an existing unaliased artifact directory")
        if not path.is_relative_to(root) or path == root:
            raise ValueError("paper progress outside the authorized project")
        self.path = path/f"training_progress_{worker_id}.json"
        if self.path.is_symlink():
            raise ValueError("paper progress cannot replace a symlink")
        self.worker_id, self.round_index, self.event_index = worker_id, round_index, 0

    def __call__(self, event):
        if not isinstance(event, dict) or "stage" not in event:
            raise ValueError("paper progress requires a bounded event mapping")
        event = _event(event["stage"], {k:v for k,v in event.items() if k != "stage"})
        self.event_index += 1
        record = dict(event, worker_id=self.worker_id, round_index=self.round_index,
                      work_event_index=self.event_index, pid=os.getpid(),
                      timestamp_utc=datetime.now(timezone.utc).isoformat(),
                      progress_basis="actual_work_boundary",
                      algorithm_conformance_established=False,
                      production_activation_allowed=False)
        if self.path.is_symlink():
            raise ValueError("paper progress cannot replace a symlink")
        temporary = self.path.with_name(self.path.name+f".tmp.{os.getpid()}")
        # Exclusive creation protects unknown writes. A failed/interrupted
        # temporary record is preserved for inspection, not blindly retried.
        with temporary.open("x") as handle:
            json.dump(record, handle, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)


def progress_from_environment(worker_id, round_index):
    directory = os.environ.get("RUN_ARTIFACT_DIR", "").strip()
    if not directory:
        return None  # Standalone pure solver fixtures may have no runtime.
    path = Path(directory)
    diagnostics = os.environ.get("NTK_DIAGNOSTICS_PATH", "").strip()
    if diagnostics and Path(diagnostics).parent.resolve(strict=True) != path.resolve(strict=True):
        raise ValueError("paper progress/diagnostics must belong to the same run")
    return PaperProgress(path, worker_id, round_index)
