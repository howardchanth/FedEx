"""Opt-in same-forward initialization scalars, never clinical content or tensors."""
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


class InitializationLossAudit:
    def __init__(self, directory, worker_id):
        directory = Path(directory)
        root = ROOT.resolve(strict=True)
        if (not directory.is_absolute() or directory.resolve(strict=True) != directory
                or not directory.is_dir() or directory == root
                or not directory.is_relative_to(root)):
            raise ValueError("loss audit requires unaliased run artifacts under project root")
        if type(worker_id) is not int or worker_id != 0:
            raise ValueError("loss audit requires the declared initialization leader")
        self.path = directory / "paper_initialization_loss.jsonl"
        # Never append into historical/uncertain diagnostics on a restarted run.
        with self.path.open("x") as handle:
            handle.flush()
            os.fsync(handle.fileno())
        self.worker_id, self.calls = worker_id, 0

    def __call__(self, task, penalty, total, labels, state):
        values = []
        for value in (task, penalty, total):
            if not isinstance(value, torch.Tensor) or value.ndim != 0:
                raise ValueError("audit requires scalar losses from the same forward")
            values.append(float(value.detach().item()))
        if not all(math.isfinite(value) for value in values):
            raise ValueError("nonfinite same-batch loss audit")
        if (not isinstance(labels, torch.Tensor) or labels.ndim != 2
                or labels.shape[0] == 0):
            raise ValueError("audit requires nonempty two-dimensional labels")
        counts = labels[:, 1:].detach().ne(-100).sum(dim=1)
        if not bool(counts.gt(0).all()):
            raise ValueError("audit cannot include empty supervised records")
        step = getattr(state, "global_step", None)
        if type(step) is not int or step < 0:
            raise ValueError("audit requires an actual trainer step")
        self.calls += 1
        record = dict(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            worker_id=self.worker_id, phase="leader_initialization", call=self.calls,
            global_step_before_update=step, epoch=getattr(state, "epoch", None),
            task_risk=values[0], group_penalty=values[1], total_loss=values[2],
            record_count=int(labels.shape[0]),
            supervised_tokens=int(counts.sum().item()),
            supervised_tokens_min=int(counts.min().item()),
            supervised_tokens_max=int(counts.max().item()),
            scope="same_forward_record_mean_batch_not_whole_dataset_risk",
            extra_model_forwards=0, extra_backward_calls=0,
            loss_or_gradient_modified=False, clinical_f1=None,
        )
        if self.path.is_symlink():
            raise ValueError("loss audit cannot append to a symlink")
        with self.path.open("a") as handle:
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
            handle.flush()


def initialization_audit_from_environment(worker):
    flag = os.environ.get("FEDEX_PAPER_INIT_LOSS_AUDIT", "0")
    if flag not in ("0", "1"):
        raise ValueError("loss audit flag must be explicitly zero or one")
    if flag == "0":
        return None
    if (not getattr(worker, "_ntk_paper_objective", False)
            or not worker._is_leader_init_round()):
        raise ValueError("loss audit only supports paper leader initialization")
    return InitializationLossAudit(os.environ.get("RUN_ARTIFACT_DIR", ""), worker.worker_id)
