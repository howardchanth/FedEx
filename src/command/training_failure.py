"""Publish compact failure metadata without notes, predictions, or exception text."""
from __future__ import annotations
import json, os, traceback
from datetime import datetime, timezone
from pathlib import Path

def publish_training_progress(*, stage, worker_id="unknown", step=0, round_index=None):
    root = os.environ.get("RUN_ARTIFACT_DIR", "").strip()
    if not root:
        return
    directory = Path(root); directory.mkdir(parents=True, exist_ok=True)
    name = str(worker_id)
    if not name.replace("_", "").isalnum():
        name = "unknown"
    path = directory / f"training_progress_{name}.json"
    payload = {"stage": stage, "worker_id": name, "step": int(step or 0),
               "round_index": round_index, "pid": os.getpid(),
               "timestamp_utc": datetime.now(timezone.utc).isoformat()}
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload) + "\n"); tmp.replace(path)

_original_context_exit = None

def _context_exit_reporting(self, exc_type, error, tb):
    from cyy_torch_toolbox import StopExecutingException
    if isinstance(error, Exception) and not isinstance(error, StopExecutingException):
        publish_training_failure(error, stage="executor_context")
    return _original_context_exit(self, exc_type, error, tb)

def install_context_failure_reporting():
    global _original_context_exit
    from distributed_learning_simulation.context import ExecutorContext
    if ExecutorContext.__exit__ is _context_exit_reporting:
        return
    _original_context_exit = ExecutorContext.__exit__
    ExecutorContext.__exit__ = _context_exit_reporting

def publish_training_failure(error, *, stage="simulator_train"):
    root = os.environ.get("RUN_ARTIFACT_DIR", "").strip()
    if not root:
        return
    directory = Path(root)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "technical_status": "fail", "status": "failed", "stage": stage,
        "exception_type": type(error).__name__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "frames": [{"module_file": Path(f.filename).name, "line": f.lineno,
                    "function": f.name} for f in traceback.extract_tb(error.__traceback__)[-8:]],
    }
    path = directory/"training_failure.json"
    tmp = path.with_name(path.name+f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload,indent=2)+"\n")
    tmp.replace(path)
