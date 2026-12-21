"""Repeatable complete CPU batch recipe; no note/token cache or disk data copy."""
from __future__ import annotations
from collections.abc import Mapping
from contextlib import contextmanager
import hashlib
import math
import os
import random

import numpy as np
import torch
from src.fedex_paper_worker import record_paper_batch


@contextmanager
def _cpu_rng(seed):
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(seed)
            np.random.seed(seed)
            # CPU generator only: do not change CUDA RNG or other worker ownership.
            torch.random.default_generator.manual_seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


class PaperBatchReplay:
    """Sequential indices once, identical batch partition and isolated CPU RNG.

    This does not establish model-initialization or CUDA/trainer reproducibility.
    Any changed gradient batching/initialization needs fresh matched controls.
    """
    def __init__(self, dataset, collator, batch_size, seed):
        if (type(batch_size) is not int or batch_size <= 0 or type(seed) is not int
                or not 0 <= seed < 2**32 or not callable(collator)
                or not hasattr(dataset, "__len__") or not hasattr(dataset, "__getitem__")
                or len(dataset) <= 0):
            raise ValueError("finite indexed dataset, collator, positive batch size and explicit seed required")
        if getattr(collator, "model", None) is not None:
            raise ValueError("replay recipe must not retain a model/GPU reference")
        self.dataset, self.collator = dataset, collator
        self.batch_size, self.seed, self.record_count = batch_size, seed, len(dataset)
        self.batch_sha256 = None
        self.sealed = False
        self.completed_passes = 0

    @classmethod
    def from_trainer(cls, trainer):
        args = trainer.args
        if (getattr(args, "world_size", 1) != 1
                or getattr(args, "dataloader_num_workers", 0) != 0
                or getattr(args, "dataloader_drop_last", False)):
            raise ValueError("paper replay requires one process, zero loader workers and no dropped records")
        raw_seed = os.environ.get("EXPERIMENT_SEED", "").strip()
        if not raw_seed:
            raise ValueError("paper replay requires an explicit EXPERIMENT_SEED")
        try:
            seed = int(raw_seed)
        except ValueError as error:
            raise ValueError("invalid EXPERIMENT_SEED") from error
        # Use Trainer's prepared dataset/collator (including unused-column
        # handling), but never consume its shuffled/accelerated sampler.
        template = trainer.get_train_dataloader()
        if len(template.dataset) != len(trainer.train_dataset):
            raise ValueError("prepared loader changed the training-record set")
        batch_size = args.per_device_train_batch_size
        override = os.environ.get("FEDEX_SPEED_REPLAY_BATCH_SIZE", "").strip()
        if override:
            # FEDEX_SPEED (backup/adaptive runs, opt-in): the SAME sequential records in larger batches for the
            # site-gradient and leader-risk passes only. Risk/gradients are record means, so only the
            # summation order changes; leader-init training keeps per_device_train_batch_size. Gradient
            # and leader replay share this object, so their batch digests stay matched (seal check).
            if not override.isdigit() or int(override) <= 0:
                raise ValueError("FEDEX_SPEED_REPLAY_BATCH_SIZE must be a positive integer")
            batch_size = int(override)
        return cls(template.dataset, template.collate_fn, batch_size, seed)

    def __len__(self):
        return math.ceil(self.record_count / self.batch_size)

    def __iter__(self):
        return self()

    def __call__(self):
        if len(self.dataset) != self.record_count:
            raise ValueError("replay dataset record count changed")
        context = {"batch_digest": hashlib.sha256()}
        with _cpu_rng(self.seed):
            for start in range(0, self.record_count, self.batch_size):
                end = min(start + self.batch_size, self.record_count)
                batch = self.collator([self.dataset[i] for i in range(start, end)])
                if (not isinstance(batch, Mapping) or "labels" not in batch
                        or set(batch) - {"input_ids", "attention_mask", "labels", "position_ids"}
                        or any(not isinstance(v, torch.Tensor) or v.device.type != "cpu"
                               for v in batch.values())
                        or batch["labels"].ndim != 2 or batch["labels"].shape[0] != end - start):
                    raise ValueError("paper collator must preserve records and supported CPU tensor inputs")
                record_paper_batch(context, batch)
                yield batch
        digest = context["batch_digest"].hexdigest()
        if self.batch_sha256 is not None and digest != self.batch_sha256:
            raise ValueError("replayed data/collator batches changed")
        self.batch_sha256 = digest
        self.completed_passes += 1

    def seal(self, gradient_proof):
        if (self.completed_passes != 1 or self.sealed
                or gradient_proof.get("ntk_gradient_record_count") != self.record_count
                or gradient_proof.get("ntk_gradient_batch_sha256") != self.batch_sha256
                or gradient_proof.get("ntk_site_gradient_risk") != "unpenalized_record_mean"):
            raise ValueError("complete original gradient proof required before leader replay")
        self.sealed = True

    def metadata(self):
        return {"record_count": self.record_count, "batch_count": len(self),
                "batch_size": self.batch_size, "sample_order": "sequential_once",
                "cpu_collation_seed": self.seed, "batch_sha256": self.batch_sha256,
                "sealed": self.sealed, "completed_passes": self.completed_passes,
                "clinical_tensor_cache": False, "model_rng_reproducibility_established": False}
