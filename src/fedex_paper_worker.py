"""Paper worker configuration/provenance; qualified opt-in production workflow."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import math
import torch

from src.command.lora_state_utils import canonical_lora_key
from src.fedex_paper_exchange import VERSION, factor_point_digest
from src.fedex_paper_math import _pairs
from src.fedex_paper_backend import BACKEND_KEY, validate_paper_backend

# Source-level gate, not an environment/config override. Change only after the
# complete final-adapter handoff, execution compatibility and RNG audit pass.
# This enables opt-in technical experiments; it is not a clinical promotion.
PAPER_WORKFLOW_READY = True


def _flag(value):
    if isinstance(value, bool):
        return value
    if value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "0", "1"):
        return value.strip().lower() in ("true", "1")
    raise ValueError("invalid paper-objective boolean")


def configure_paper_worker(worker):
    """Do not let the historical catch-all config parser swallow paper errors."""
    options = getattr(worker.config, "algorithm_kwargs", {}) or {}
    if not isinstance(options, Mapping):
        raise ValueError("paper algorithm configuration must be a mapping")
    requested = _flag(options.get("ntk_paper_objective", False))
    backend = validate_paper_backend(options.get(BACKEND_KEY, "whole_model"))
    if not requested and backend != "whole_model":
        raise ValueError("layer replay requires explicit paper objective mode")
    models = []
    try:
        models.append(worker.config.model_config.model_kwargs)
    except AttributeError:
        pass
    try:
        models.append(worker.trainer.mutable_model_config.model_kwargs)
    except AttributeError:
        pass
    for kwargs in models:
        if isinstance(kwargs, Mapping) and "ntk_paper_objective" in kwargs:
            if _flag(kwargs["ntk_paper_objective"]) != requested:
                raise ValueError("worker/server paper-objective configuration mismatch")
    worker._ntk_paper_objective = requested
    worker._ntk_paper_memory_backend = backend
    if requested:
        if not PAPER_WORKFLOW_READY:
            raise RuntimeError("paper production workflow incomplete: final handoff/memory/RNG validation pending")
        if (not _flag(options.get("ntk_enable_leader_init", True))
                or not _flag(options.get("ntk_gradient_only_surrogate", False))
                or options.get("ntk_gradient_source", "all") != "all"
                or options.get("ntk_site_weighting", "sample") != "sample"
                or options.get("ntk_gradient_transport_dtype", "float32") != "float32"
                or _flag(options.get("ntk_capture_local_gradients", False))):
            raise ValueError("paper mode requires one initialization and all-worker sample-weighted float32 exchange")
        if _flag(options.get("ntk_leader_init_use_standard_loss", False)):
            raise ValueError("paper leader initialization must use the linearized objective")
        if _flag(options.get("distribute_init_parameters", False)):
            raise ValueError("paper workflow forbids the legacy pre-initialization broadcast")
    for kwargs in models:
        if isinstance(kwargs, dict):
            kwargs.pop("ntk_paper_objective", None)
    return requested


def begin_paper_gradient(trainer, parameters):
    """Reset stale proof and verify the actually loaded tensors, not their age."""
    trainer._paper_gradient_provenance = None
    expected = getattr(trainer, "_expected_paper_broadcast_sha256", None)
    count = getattr(trainer, "_expected_paper_record_count", None)
    if (not expected or count is None or not math.isfinite(float(count))
            or float(count) <= 0 or float(count) != int(count)):
        raise ValueError("paper gradient requires broadcast and full record-count expectations")
    point = factor_point_digest(parameters)
    if point != expected:
        raise ValueError("loaded model factors differ from the balanced broadcast")
    trainer._paper_expected_factor_keys = {canonical_lora_key(n) for n in parameters}
    return {"point":point, "record_count":int(count), "batch_digest":hashlib.sha256()}


def record_paper_batch(context, prepared_inputs):
    """Opaque digest only: clinical tokens/labels are never logged or serialized."""
    if not isinstance(prepared_inputs, Mapping):
        raise ValueError("paper batch requires a mapping")
    for name, value in sorted(prepared_inputs.items()):
        if not isinstance(value, torch.Tensor):
            raise ValueError("paper batch provenance requires tensor inputs")
        raw = value.detach().cpu().contiguous()
        context["batch_digest"].update(json.dumps([name, list(raw.shape), str(raw.dtype)]).encode())
        context["batch_digest"].update(raw.numpy().tobytes())


def finish_paper_gradient(trainer, context, parameters, total_weight):
    if total_weight != context["record_count"]:
        raise ValueError("paper gradient did not cover the complete record count")
    if factor_point_digest(parameters) != context["point"]:
        raise ValueError("model factors changed during the paper gradient pass")
    trainer._paper_gradient_provenance = {
        "ntk_site_gradient_risk":"unpenalized_record_mean",
        "ntk_paper_memory_backend":validate_paper_backend(
            getattr(trainer, "ntk_paper_memory_backend", "whole_model")),
        "ntk_gradient_record_count":context["record_count"],
        "ntk_broadcast_point_sha256":context["point"],
        "ntk_gradient_batch_sha256":context["batch_digest"].hexdigest(),
    }


def attach_paper_message(worker, message):
    """Bind published proof to the actual complete gradient message."""
    trainer = worker._sft_trainer
    if trainer is None or not getattr(trainer, "ntk_paper_objective", False):
        raise ValueError("paper message cannot use a legacy/missing trainer")
    message.other_data.update(ntk_paper_objective=True, ntk_paper_objective_version=VERSION)
    if worker._is_leader_init_round():
        message.other_data.pop("lora_gradients", None)
        return
    proof = getattr(trainer, "_paper_gradient_provenance", None)
    if not isinstance(proof, Mapping) or proof.get("ntk_site_gradient_risk") != "unpenalized_record_mean":
        raise ValueError("paper message requires a completed verified site gradient")
    gradients = message.other_data.get("lora_gradients", {})
    _pairs(gradients)
    keys = [canonical_lora_key(n) for n in gradients]
    if (len(set(keys)) != len(keys)
            or set(keys) != getattr(trainer, "_paper_expected_factor_keys", set())):
        raise ValueError("paper message gradient factor coverage mismatch")
    if any(g.dtype != torch.float32 for g in gradients.values()):
        raise ValueError("paper gradient transport must be float32")
    dataset = getattr(trainer, "train_dataset", None)
    if dataset is None or len(dataset) != proof["ntk_gradient_record_count"]:
        raise ValueError("paper gradient record count differs from the trainer dataset")
    if message.aggregation_weight != proof["ntk_gradient_record_count"]:
        raise ValueError("paper aggregation weight must be the verified record count")
    message.other_data.update(proof)
