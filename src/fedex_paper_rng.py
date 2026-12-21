"""Paper-only initialization RNG ownership, not a GPU determinism claim."""
from __future__ import annotations
from collections.abc import Mapping
from contextlib import contextmanager
import os
import random
import threading

import numpy as np
import torch

from src.fedex_paper_launch import paper_flag
from src.fedex_paper_exchange import factor_point_digest
from src.fedex_paper_progress import emit_progress, progress_from_environment

_INIT_LOCK = threading.RLock()


def experiment_seed():
    raw = os.environ.get("EXPERIMENT_SEED", "").strip()
    try:
        seed = int(raw)
    except ValueError as exc:
        raise ValueError("paper mode requires explicit integer EXPERIMENT_SEED") from exc
    if not 0 <= seed < 2**32:
        raise ValueError("paper seed must be in the NumPy uint32 range")
    return seed


def paper_seed_kwargs(config):
    options = getattr(config, "algorithm_kwargs", {}) or {}
    if not isinstance(options, Mapping):
        raise ValueError("paper seed options must be a mapping")
    if not paper_flag(options.get("ntk_paper_objective", False)):
        return {}
    seed = experiment_seed()
    return {"seed": seed, "data_seed": seed}


@contextmanager
def initialization_rng(seed, device="cpu"):
    """Scope construction RNG; restore caller states even if construction fails.

    Paper construction and leader-training callers share this lock. It is
    never held during gradient exchange. CUDA determinism remains unqualified.
    """
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("invalid initialization seed")
    device = torch.device(device)
    devices = []
    if device.type == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("paper initialization requires one visible CUDA device")
        devices = [device.index if device.index is not None else torch.cuda.current_device()]
    elif device.type != "cpu":
        raise ValueError("unqualified paper initialization device")
    with _INIT_LOCK:
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        try:
            with torch.random.fork_rng(devices=devices):
                random.seed(seed)
                np.random.seed(seed)
                # CPU manual_seed only; do not seed unrelated CUDA generators.
                torch.random.default_generator.manual_seed(seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


def prepare_paper_trainer(worker, *, first_training=False):
    """Cover lazy model preparation AND Trainer construction before RNG resets."""
    if not getattr(worker, "_ntk_paper_objective", False):
        raise ValueError("paper initialization caller cannot run a legacy worker")
    seed = experiment_seed()
    executor = worker.trainer
    if first_training and getattr(executor, "_Executor__model_evaluator", None) is not None:
        raise ValueError("model already initialized before paper RNG ownership")
    progress = progress_from_environment(
        getattr(worker, "worker_id", None), getattr(worker, "round_index", None),
    )
    emit_progress(progress, "paper_model_prepare_start")
    with initialization_rng(seed, executor.device):
        if first_training:
            executor._prepare_execution()
        trainer = worker.get_sft_trainer(executor)
        model = getattr(trainer, "model_wrapped", None) or trainer.model
        factors = {name: p for name, p in model.named_parameters()
                   if "lora_A" in name or "lora_B" in name}
        point = factor_point_digest(factors)
    if not hasattr(worker, "_paper_rng_provenance"):
        worker._paper_rng_provenance = []
    worker._paper_rng_provenance.append({
        "seed": seed, "data_seed": seed,
        "scope": "first_model_preparation" if first_training else "trainer_construction",
        "factor_point_sha256": point,
        "device": str(executor.device),
        "caller_rng_states_restored": True,
        "cuda_numerical_determinism_established": False,
        "complete_training_reproducibility_established": False,
    })
    emit_progress(progress, "paper_model_prepare_complete")
    return trainer


def train_paper_leader(worker, trainer):
    """Own sampler/callback RNG for the one paper leader initialization phase.

    This is a non-algorithm reproducibility repair, not a numerical GPU
    determinism claim. The training objective, optimizer and schedules belong
    to the unchanged Trainer. Old initialization is not a matched control.
    """
    if (not getattr(worker, "_ntk_paper_objective", False)
            or not worker._is_leader_init_round()):
        raise ValueError("paper training RNG requires the leader initialization phase")
    seed = experiment_seed()
    args = trainer.args
    if (type(args.seed) is not int or type(args.data_seed) is not int
            or args.seed != seed or args.data_seed != seed):
        raise ValueError("paper trainer seed/data_seed must match the declared experiment")
    if (getattr(args, "world_size", 1) != 1
            or getattr(args, "dataloader_num_workers", 0) != 0
            or getattr(args, "dataloader_drop_last", False)):
        raise ValueError("paper training RNG requires one process, zero loader workers, no drops")
    if getattr(trainer, "model_init", None) is not None:
        raise ValueError("paper training must retain the already initialized model")
    if getattr(worker, "_paper_leader_training_attempted", False):
        raise ValueError("uncertain or repeated paper leader training cannot be retried")
    from src.fedex_paper_loss_audit import initialization_audit_from_environment
    audit = initialization_audit_from_environment(worker)
    worker._paper_leader_training_attempted = True
    trainer._paper_initialization_loss_audit = audit
    chain = os.environ.get("FEDEX_FIX_CHAIN_FROM", "").strip()
    warm = bool(chain) and os.environ.get("FEDEX_FIX_CHAIN_TRAIN", "").strip() == "1"
    loaded = None
    epochs = None   # FEDEX_FIX_LEADER_EPOCHS: a fractional local epoch for the warm-started leader
    try:
        if chain:   # FEDEX_FIX_CHAIN_FROM (multi-exchange FedEx, opt-in): start from the previous exchange's adapter
            loaded = load_chain_start(worker, trainer, chain)
        if warm or not chain:   # FEDEX_FIX_CHAIN_TRAIN=1: the new leader then trains locally from it
            # FEDEX_FIX_SITE_EPOCHS (opt-in): a listed site's own local epochs take precedence
            epochs = site_epochs_override(trainer, warm, worker) or leader_epochs_override(trainer, warm)
            with initialization_rng(seed, worker.trainer.device):
                result = trainer.train()
        else:
            result = loaded
    finally:
        trainer._paper_initialization_loss_audit = None
    worker._paper_training_rng_provenance = {
        "seed": seed, "data_seed": seed,
        "scope": "paper_leader_initialization_training_sampler_and_callbacks",
        "device": str(worker.trainer.device), "caller_rng_states_restored": True,
        "training_call_completed": warm or not chain, "chain_start": loaded, "chain_warm_start_training": warm,
        "cuda_numerical_determinism_established": False,
        "complete_training_reproducibility_established": False,
        "fresh_matched_control_required": True,
    }
    if epochs is not None:
        worker._paper_training_rng_provenance["leader_epochs_override"] = epochs
    return result



def load_chain_start(worker, trainer, directory):
    """FEDEX_FIX (multi-exchange FedEx; opt-in via FEDEX_FIX_CHAIN_FROM). The leader loads the previous exchange's
    exported adapter (instead of local training; with FEDEX_FIX_CHAIN_TRAIN=1: before local training from
    it). The file must match its declaration (sha256, tensor count), every
    tensor must be finite, and the leader model must hold exactly those values afterwards. Balancing and broadcast of the
    common point then proceed exactly as after training (fedex_paper_exchange, leader_init phase)."""
    import hashlib
    import json
    from pathlib import Path
    from safetensors.torch import load_file
    from src.command.lora_state_utils import canonicalize_lora_state
    from src.sft import load_perf_model_state_dict
    folder = Path(directory)
    declaration = json.loads((folder / "chain.json").read_text())
    adapter = folder / "adapter_model.safetensors"
    digest = hashlib.sha256(adapter.read_bytes()).hexdigest()
    if digest != declaration.get("adapter_sha256"):
        raise ValueError("chain start adapter does not match its declaration")
    state = load_file(str(adapter))
    if len(state) != int(declaration.get("tensor_count", -1)) or not all(bool(torch.isfinite(v).all()) for v in state.values()):
        raise ValueError("chain start adapter is incomplete or not finite")
    model = trainer.model_wrapped   # the same reference the worker loads a server broadcast into
    load_perf_model_state_dict(model=model, state_dict=state, device=worker.trainer.device)   # lenient (strict=False) ...
    want, _ = canonicalize_lora_state(state)
    got, _ = canonicalize_lora_state({name: p for name, p in model.named_parameters()
                                      if "lora_A" in name or "lora_B" in name})          # ... so verify every value
    if len(want) != len(state) or set(want) != set(got)             or any(not torch.equal(got[k], want[k].to(got[k].dtype)) for k in want):
        raise ValueError("chain start adapter was not loaded exactly into the leader model")
    return {"directory": str(folder), "adapter_sha256": digest, "tensor_count": len(state),
            "source": declaration.get("source"), "exchanges_before": declaration.get("exchanges_before")}


def leader_epochs_override(trainer, warm):
    """FEDEX_FIX_LEADER_EPOCHS (opt-in). A fraction in (0, 1) replaces the Trainer's
    num_train_epochs for the warm-started local training only; Hugging Face then runs ceil(fraction x update steps per
    epoch) optimizer steps under its unchanged schedule (cosine with 5% warm-up over those steps). Unset: nothing changes."""
    text = os.environ.get("FEDEX_FIX_LEADER_EPOCHS", "").strip()
    if not text:
        return None
    if not warm:
        raise ValueError("FEDEX_FIX_LEADER_EPOCHS requires the chain warm start (FEDEX_FIX_CHAIN_FROM, FEDEX_FIX_CHAIN_TRAIN=1)")
    try:
        value = float(text)
    except ValueError:
        raise ValueError("FEDEX_FIX_LEADER_EPOCHS must be a number in (0, 1)") from None
    if not 0 < value < 1:
        raise ValueError("FEDEX_FIX_LEADER_EPOCHS must be a number in (0, 1)")
    before = trainer.args.num_train_epochs
    trainer.args.num_train_epochs = value
    return {"num_train_epochs_before": before, "num_train_epochs": value}



def site_epochs_override(trainer, warm, worker):
    """FEDEX_FIX_SITE_EPOCHS (opt-in). Comma-separated 'worker:epochs' entries (distinct
    worker ids, epochs in (0, 1]). For a listed worker the value replaces the Trainer's num_train_epochs for the warm-started
    local training only (Hugging Face then runs ceil(value x update steps per epoch) optimizer steps under its unchanged
    schedule); unlisted workers fall through to FEDEX_FIX_LEADER_EPOCHS. Unset: None (nothing changes)."""
    text = os.environ.get("FEDEX_FIX_SITE_EPOCHS", "").strip()
    if not text:
        return None
    if not warm:
        raise ValueError("FEDEX_FIX_SITE_EPOCHS requires the chain warm start (FEDEX_FIX_CHAIN_FROM, FEDEX_FIX_CHAIN_TRAIN=1)")
    table = {}
    for item in text.split(","):
        left, sep, right = item.partition(":")
        try:
            wid, value = int(left), float(right)
        except ValueError:
            raise ValueError("FEDEX_FIX_SITE_EPOCHS entries must be worker:epochs") from None
        if not sep or wid < 0 or wid in table or not 0 < value <= 1:
            raise ValueError("FEDEX_FIX_SITE_EPOCHS entries must be worker:epochs, distinct workers, epochs in (0, 1]")
        table[wid] = value
    wid = getattr(worker, "worker_id", None)
    if type(wid) is not int:
        raise ValueError("FEDEX_FIX_SITE_EPOCHS: the worker has no integer worker_id")
    if wid not in table:
        return None
    before = trainer.args.num_train_epochs
    trainer.args.num_train_epochs = table[wid]
    return {"num_train_epochs_before": before, "num_train_epochs": table[wid], "source": "FEDEX_FIX_SITE_EPOCHS",
            "worker_id": wid}
