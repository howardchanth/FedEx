from __future__ import annotations
import gc
import json
import os
import re
import uuid
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
try:
    import cyy_huggingface_toolbox
except ImportError:
    cyy_huggingface_toolbox = None
HuggingFaceModelEvaluator = getattr(cyy_huggingface_toolbox, "HuggingFaceModelEvaluator", None) if cyy_huggingface_toolbox is not None else None
HuggingFaceModelEvaluatorForFinetune = getattr(cyy_huggingface_toolbox, "HuggingFaceModelEvaluatorForFinetune", None) if cyy_huggingface_toolbox is not None else None
try:
    from cyy_naive_lib.log import log_debug, log_error, log_info, log_warning
except ImportError:
    def log_debug(*args, **kwargs): pass
    def log_error(*args, **kwargs): print(*args, **kwargs)
    def log_info(*args, **kwargs): print(*args, **kwargs)
    def log_warning(*args, **kwargs): print(*args, **kwargs)
from cyy_torch_toolbox import Config, Executor, MachineLearningPhase, TensorDict, Trainer
try:
    from cyy_preprocessing_pipeline import tensor_to
except ImportError:
    from cyy_torch_toolbox import tensor_to
from datasets import Dataset
from distributed_learning_simulation import ExecutorProtocol
from peft.utils.save_and_load import set_peft_model_state_dict
from transformers import TrainerCallback
from src.command.training_failure import publish_training_progress, install_context_failure_reporting
install_context_failure_reporting()
from transformers.trainer_pt_utils import AcceleratorConfig

try:
    from peft.utils.save_and_load import (
        get_peft_model_state_dict as _get_peft_model_state_dict,
    )
except ImportError:  # pragma: no cover - older PEFT releases
    _get_peft_model_state_dict = None

try:
    from ..command.lora_state_utils import canonical_lora_key, canonicalize_lora_state
except ImportError:  # pragma: no cover - supports direct module execution
    from command.lora_state_utils import canonical_lora_key, canonicalize_lora_state

try:
    from ..command.relation_contract import (
        relation_target_from_record,
        split_relation_prompt_completion,
    )
    from ..command.relation_training_sampler import (
        add_positive_repeats_to_target_share,
        select_relation_training_indices,
    )
except ImportError:  # pragma: no cover - supports direct module execution
    from command.relation_contract import (
        relation_target_from_record,
        split_relation_prompt_completion,
    )
    from command.relation_training_sampler import (
        add_positive_repeats_to_target_share,
        select_relation_training_indices,
    )


try:
    from ..command.relation_chat import format_relation_chat_prompt
except ImportError:  # supports direct module execution
    from command.relation_chat import format_relation_chat_prompt


def _import_trl_with_optional_vllm_block():
    disable_vllm_import = os.environ.get("DISABLE_VLLM_IMPORT", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if not disable_vllm_import:
        from trl import SFTConfig as _SFTConfig, SFTTrainer as _SFTTrainer

        return _SFTConfig, _SFTTrainer

    import builtins

    original_import = builtins.__import__
    if not getattr(original_import, "_vllm_import_blocked", False):
        def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "vllm" or name.startswith("vllm."):
                raise ModuleNotFoundError(
                    "vllm import is disabled by DISABLE_VLLM_IMPORT=1"
                )
            return original_import(name, globals, locals, fromlist, level)

        blocked_import._vllm_import_blocked = True
        builtins.__import__ = blocked_import

    try:
        from trl import SFTConfig as _SFTConfig, SFTTrainer as _SFTTrainer
        return _SFTConfig, _SFTTrainer
    finally:
        builtins.__import__ = original_import


SFTConfig, SFTTrainer = _import_trl_with_optional_vllm_block()

__all__ = [
    "SFTTrainerMinxin",
    "get_SFTConfig",
    "load_perf_model_state_dict",
    "get_perf_or_peft_model_state_dict",
]


def _prepare_existing_peft_model_for_training(
    model, *, allow_inference_only: bool = False
) -> None:
    """Tell recent Transformers that an attached PEFT adapter is trainable.

    The server builds the LoRA-wrapped model before constructing ``SFTTrainer``.
    Transformers 5 checks ``_hf_peft_config_loaded`` when the base model is
    quantized; a manually attached ``PeftModel`` from the evaluator does not
    always set that marker. Without it, trainer construction incorrectly treats
    the model as a purely quantized base model and fails before the first step.
    The guard below verifies that the existing adapter still has trainable
    parameters before setting the compatibility marker. Inference-only server
    testers reuse this helper to construct an evaluation trainer, so they may
    explicitly bypass the training-only check. It does not create, replace,
    or disable an adapter.
    """
    if getattr(model, "peft_config", None) is None:
        return

    named_parameters = getattr(model, "named_parameters", None)
    if not callable(named_parameters):
        raise TypeError("An existing PEFT model must expose named_parameters()")
    trainable_adapter_count = sum(
        1
        for name, parameter in named_parameters()
        if getattr(parameter, "requires_grad", False)
        and ("lora" in str(name).lower() or "adapter" in str(name).lower())
    )
    if trainable_adapter_count <= 0:
        if allow_inference_only:
            log_info(
                "Reusing an inference-only PEFT adapter for evaluation; "
                "training compatibility marker is not set."
            )
            return
        raise ValueError(
            "The existing PEFT model has no trainable adapter parameters; "
            "refusing to fine-tune a purely quantized model."
        )

    if not getattr(model, "_hf_peft_config_loaded", False):
        # This is a Transformers compatibility marker for an already attached
        # PEFT model. SFTTrainer still receives the same model and adapter.
        setattr(model, "_hf_peft_config_loaded", True)
        log_info(
            "Marked the existing PEFT adapter as loaded for quantized training "
            "(trainable adapter parameters=%s)",
            trainable_adapter_count,
        )


def _canonicalize_peft_state_dict(state_dict: Mapping[str, torch.Tensor]):
    """Normalize LoRA keys before PEFT inserts the adapter name.

    ``set_peft_model_state_dict`` expects keys without ``.default`` and
    inserts the active adapter name itself. A trainer ``state_dict`` already
    contains that name, so passing it through unchanged produces keys such as
    ``lora_A.default.default.weight`` and silently drops the round update.
    Keep non-LoRA tensors unchanged while applying the shared namespace and
    duplicate resolution rules to LoRA tensors.
    """

    lora_state = {}
    other_state = {}
    for key, value in state_dict.items():
        key_text = str(key)
        if "lora_A" in key_text or "lora_B" in key_text:
            lora_state[key_text] = value
        else:
            other_state[key] = value

    canonical_lora_state, metadata = canonicalize_lora_state(lora_state)
    normalized = dict(other_state)
    normalized.update(canonical_lora_state)
    return normalized, metadata


def _align_state_dict_to_model(
    state_dict: Mapping[str, torch.Tensor], model_state_dict: Mapping[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], int, list[str]]:
    """Map normalized adapter tensors to the wrapper's actual parameter keys.

    Recent PEFT and Transformers releases do not expose one stable wrapper
    namespace through ``model_wrapped.state_dict()``.  In particular, the
    adapter name can be present in the model keys even though PEFT expects it
    to be absent in ``set_peft_model_state_dict`` input.  Matching through the
    shared canonical key lets us load the tensor directly into the parameter
    name that this concrete wrapper exposes.
    """

    lora_targets: dict[str, list[str]] = {}
    for model_key in model_state_dict:
        key_text = str(model_key)
        if "lora_A" not in key_text and "lora_B" not in key_text:
            continue
        lora_targets.setdefault(canonical_lora_key(key_text), []).append(model_key)

    aligned: dict[str, torch.Tensor] = {}
    matched_lora = 0
    unmatched_lora: list[str] = []
    for key, value in state_dict.items():
        key_text = str(key)
        target_key = key
        if "lora_A" in key_text or "lora_B" in key_text:
            candidates = lora_targets.get(canonical_lora_key(key_text), [])
            shape_candidates = [
                candidate
                for candidate in candidates
                if getattr(value, "shape", None)
                == getattr(model_state_dict[candidate], "shape", None)
            ]
            if shape_candidates:
                target_key = shape_candidates[0]
                matched_lora += 1
            else:
                unmatched_lora.append(key_text)
                continue
        elif key not in model_state_dict:
            continue

        target_tensor = model_state_dict.get(target_key)
        if target_tensor is not None and getattr(value, "shape", None) != getattr(
            target_tensor, "shape", None
        ):
            continue
        aligned[target_key] = value

    return aligned, matched_lora, unmatched_lora


def load_perf_model_state_dict(
    model, state_dict: TensorDict, device: torch.device
) -> None:
    if not isinstance(state_dict, Mapping):
        raise TypeError(f"state_dict should be a mapping, got {type(state_dict)}")

    filtered_state_dict = {}
    dropped_non_tensor: list[str] = []
    dropped_lambda: list[str] = []
    for key, value in state_dict.items():
        if "lora_lambda" in str(key):
            dropped_lambda.append(str(key))
            continue
        if not torch.is_tensor(value):
            dropped_non_tensor.append(str(key))
            continue
        filtered_state_dict[key] = value

    if dropped_lambda:
        log_warning("drop non-parameter lambda keys from state_dict: %s", dropped_lambda)
    if dropped_non_tensor:
        log_warning("drop non-tensor state_dict keys: %s", dropped_non_tensor)
    state_dict, canonical_metadata = _canonicalize_peft_state_dict(filtered_state_dict)
    if canonical_metadata["raw_tensor_count"]:
        log_info(
            "canonicalized LoRA state before PEFT load: raw=%s canonical=%s "
            "duplicates=%s replaced=%s",
            canonical_metadata["raw_tensor_count"],
            canonical_metadata["canonical_tensor_count"],
            canonical_metadata["duplicate_key_count"],
            canonical_metadata["replaced_duplicate_count"],
        )

    model_state_dict = model.state_dict()
    aligned_state_dict, matched_lora, unmatched_lora = _align_state_dict_to_model(
        state_dict, model_state_dict
    )
    if matched_lora:
        log_info(
            "aligned LoRA state to model keys: matched=%s unmatched=%s",
            matched_lora,
            len(unmatched_lora),
        )
        if unmatched_lora:
            log_warning("unmatched LoRA state keys: %s", unmatched_lora)

    state_dict = tensor_to(aligned_state_dict, device=device)
    total_state_size = 0
    for k in state_dict.values():
        total_state_size += k.nbytes
    log_info("total_state_size is %s", total_state_size)
    if matched_lora:
        incompatible_keys = model.load_state_dict(state_dict, strict=False)
    else:
        incompatible_keys = set_peft_model_state_dict(
            model=model,
            peft_model_state_dict=state_dict,
            ignore_mismatched_sizes=True,
        )
    unexpected_keys = ()
    if isinstance(incompatible_keys, tuple) and len(incompatible_keys) >= 2:
        unexpected_keys = incompatible_keys[1]
    if unexpected_keys:
        log_warning("unexpected state_dict keys after load: %s", unexpected_keys)


def get_perf_or_peft_model_state_dict(
    model: torch.nn.Module, *, fallback_to_model_state_dict: bool = True
) -> TensorDict:
    """Export adapter parameters across trainer and PEFT wrapper variants.

    The distributed trainer exposes two model references. A worker that
    skips leader initialization can have a plain Transformers wrapper in
    ``model_wrapped`` even though the original ``model`` is still a
    trainable PEFT model. The external evaluator asserts on the former
    instead of returning an adapter state dict. Callers that need to try a
    second model reference can disable the broad state-dict fallback and
    handle the type mismatch explicitly.
    """
    getter_errors = []
    if HuggingFaceModelEvaluatorForFinetune is not None:
        for getter_name in (
            "get_perf_model_state_dict",
            "get_peft_model_state_dict",
        ):
            getter = getattr(HuggingFaceModelEvaluatorForFinetune, getter_name, None)
            if not callable(getter):
                continue
            try:
                return getter(model)
            except (AssertionError, AttributeError, TypeError) as exc:
                getter_errors.append(f"{getter_name}:{type(exc).__name__}")

    # The external evaluator does not recognize every Transformers model class
    # used by recent Qwen releases. When the supplied object is already a PEFT
    # model, use PEFT's own exporter before falling back to a full model state
    # dictionary. The latter is especially costly and can hide an adapter
    # namespace mismatch from the federated aggregation path.
    if callable(_get_peft_model_state_dict) and getattr(model, "peft_config", None) is not None:
        try:
            adapter_state = _get_peft_model_state_dict(model)
            if adapter_state:
                return adapter_state
        except (AssertionError, AttributeError, TypeError, ValueError) as exc:
            getter_errors.append(f"peft.get_peft_model_state_dict:{type(exc).__name__}")

    if getter_errors:
        log_warning(
            "adapter state export did not recognize model type %s (%s)",
            type(model).__name__,
            ", ".join(getter_errors),
        )
    if not fallback_to_model_state_dict:
        raise TypeError(
            "the external evaluator did not recognize the supplied model "
            f"({type(model).__name__})"
        )
    return model.state_dict()



def _select_sft_execution_model(config, executor):
    """Keep the original PEFT container in paper mode; never add an adapter.

    The installed evaluator's underlying_model intentionally unwraps PEFT.
    That remains the legacy contract, but paper factor/scaling validation and
    layer replay require the evaluator's original wrapper around that same base.
    """
    from src.fedex_paper_launch import paper_flag
    evaluator = executor.running_model_evaluator
    underlying = evaluator.underlying_model
    options = getattr(config, "algorithm_kwargs", {}) or {}
    if not isinstance(options, Mapping):
        raise ValueError("SFT algorithm options must be a mapping")
    if not paper_flag(options.get("ntk_paper_objective", False)):
        return underlying
    from peft import PeftModel
    try:
        wrapped = evaluator.peft_model
    except (AttributeError, AssertionError) as exc:
        raise RuntimeError("paper SFT requires the existing evaluator PEFT wrapper") from exc
    if not isinstance(wrapped, PeftModel):
        raise RuntimeError("paper SFT requires the existing evaluator PEFT wrapper")
    if wrapped.get_base_model() is not underlying:
        raise RuntimeError("paper SFT evaluator wrapper/base identity mismatch")
    return wrapped
def get_SFTConfig(config: Config, executor: Executor, output_dir: str) -> SFTConfig:
    # torch.backends.cudnn.benchmark = True
    learning_rate = 2.0e-4
    max_grad_norm = 1.0
    if isinstance(executor, Trainer):
        assert isinstance(executor.hyper_parameter.learning_rate, float)
        learning_rate = executor.hyper_parameter.learning_rate
    algorithm_kwargs = getattr(config, "algorithm_kwargs", {})
    if isinstance(algorithm_kwargs, Mapping):
        if "local_learning_rate" in algorithm_kwargs:
            learning_rate = float(algorithm_kwargs["local_learning_rate"])
        elif "ntk_local_learning_rate" in algorithm_kwargs:
            learning_rate = float(algorithm_kwargs["ntk_local_learning_rate"])
        if "max_grad_norm" in algorithm_kwargs:
            max_grad_norm = float(algorithm_kwargs["max_grad_norm"])
        elif "ntk_max_grad_norm" in algorithm_kwargs:
            max_grad_norm = float(algorithm_kwargs["ntk_max_grad_norm"])
    accelerate_config = AcceleratorConfig()
    accelerate_config.non_blocking = True
    model_kwargs = getattr(config.model_config, "model_kwargs", {})
    dataset_kwargs = getattr(config.dc_config, "dataset_kwargs", {})
    relation_prompt = (
        str(dataset_kwargs.get("prompt_file", "")).startswith("medical_relation")
        if isinstance(dataset_kwargs, Mapping)
        else False
    )
    use_gradient_checkpointing = False
    if isinstance(model_kwargs, Mapping):
        use_gradient_checkpointing = bool(
            model_kwargs.get("use_gradient_checkpointing", False)
        )
    gradient_checkpointing_kwargs = (
        {"use_reentrant": False} if use_gradient_checkpointing else None
    )

    # Legacy methods retain library defaults. Paper experiments must declare
    # seed ownership explicitly and require fresh matched controls afterward.
    from src.fedex_paper_rng import paper_seed_kwargs
    seed_kwargs = paper_seed_kwargs(config)
    return SFTConfig(
        **seed_kwargs,
        accelerator_config=accelerate_config.to_dict(),
        per_device_train_batch_size=executor.hyper_parameter.batch_size,
        num_train_epochs=executor.hyper_parameter.epoch,
        learning_rate=learning_rate,
        max_grad_norm=max_grad_norm,
        logging_steps=10,
        bf16=True,
        completion_only_loss=relation_prompt,
        output_dir=output_dir,
        lr_scheduler_type="cosine",
        gradient_checkpointing=use_gradient_checkpointing,
        gradient_checkpointing_kwargs=gradient_checkpointing_kwargs,
        save_strategy="no",
        eval_strategy="no",
        report_to="none",
        warmup_ratio=0.05,
        logging_nan_inf_filter=False,
        eval_accumulation_steps=1,
        bf16_full_eval=True,
        prediction_loss_only=False,
        max_length=config.dc_config.dataset_kwargs.get("input_max_len", 2048),
    )


def _to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "y", "on"}:
            return True
        if lowered in {"0", "false", "no", "n", "off"}:
            return False
    return bool(value)


def _safe_float(value: object) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def preprocess_logits_for_metrics(logits: torch.Tensor | tuple, _: object) -> torch.Tensor:
    if isinstance(logits, tuple):
        logits = logits[0]
    assert isinstance(logits, torch.Tensor)
    if logits.ndim >= 3:
        return torch.argmax(logits, dim=-1)
    return logits


def _jsonable(value: object) -> object:
    if isinstance(value, (str, bool)) or value is None:
        return value
    if isinstance(value, (int, float)):
        return value
    try:
        return float(value)  # numpy numeric etc.
    except (TypeError, ValueError):
        return str(value)


def _infer_worker_id_from_output_dir(output_dir: str) -> str:
    match = re.search(r"worker_(\d+)", output_dir)
    if match is not None:
        return match.group(1)
    return "unknown"


def _append_jsonl(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True), encoding="utf-8")


def _compute_hard_ovr_auroc(
    y_true: np.ndarray, y_pred: np.ndarray, labels: np.ndarray | None = None
) -> tuple[float | None, float | None]:
    if y_true.size == 0:
        return None, None
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred], axis=0))
    if labels.size == 0:
        return None, None

    total = float(y_true.size)
    macro_values: list[float] = []
    weighted_sum = 0.0
    weighted_denominator = 0.0

    for label in labels.tolist():
        true_mask = y_true == label
        pred_mask = y_pred == label

        tp = float(np.logical_and(true_mask, pred_mask).sum())
        fn = float(np.logical_and(true_mask, np.logical_not(pred_mask)).sum())
        fp = float(np.logical_and(np.logical_not(true_mask), pred_mask).sum())
        tn = total - tp - fn - fp

        positives = tp + fn
        negatives = tn + fp
        if positives <= 0 or negatives <= 0:
            continue

        tpr = tp / positives
        tnr = tn / negatives
        auc = 0.5 * (tpr + tnr)
        macro_values.append(auc)
        weighted_sum += auc * positives
        weighted_denominator += positives

    macro_auc = (sum(macro_values) / len(macro_values)) if macro_values else None
    weighted_auc = (
        (weighted_sum / weighted_denominator) if weighted_denominator > 0 else None
    )
    return macro_auc, weighted_auc


def compute_causal_lm_metrics(eval_pred: object) -> dict[str, float]:
    predictions = getattr(eval_pred, "predictions", None)
    label_ids = getattr(eval_pred, "label_ids", None)
    if predictions is None and isinstance(eval_pred, tuple) and len(eval_pred) > 0:
        predictions = eval_pred[0]
    if label_ids is None and isinstance(eval_pred, tuple) and len(eval_pred) > 1:
        label_ids = eval_pred[1]
    if predictions is None or label_ids is None:
        return {}

    pred_arr = np.asarray(predictions)
    label_arr = np.asarray(label_ids)
    if pred_arr.ndim < 2 or label_arr.ndim < 2:
        return {}

    shifted_pred = pred_arr[..., :-1]
    shifted_label = label_arr[..., 1:]
    valid_mask = shifted_label != -100
    if not valid_mask.any():
        return {
            "accuracy": 0.0,
            "f1_micro": 0.0,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "auroc_macro_ovr_hard": 0.0,
            "auroc_weighted_ovr_hard": 0.0,
            "class_metric_label_count": 0.0,
            "token_count": 0.0,
        }

    y_true = shifted_label[valid_mask].astype(np.int64)
    y_pred = shifted_pred[valid_mask].astype(np.int64)
    token_count = float(y_true.size)

    accuracy = float((y_true == y_pred).sum() / max(1.0, token_count))
    all_labels = np.unique(np.concatenate([y_true, y_pred], axis=0))
    if all_labels.size == 0:
        return {
            "accuracy": accuracy,
            "f1_micro": accuracy,
            "f1_macro": 0.0,
            "f1_weighted": 0.0,
            "auroc_macro_ovr_hard": 0.0,
            "auroc_weighted_ovr_hard": 0.0,
            "class_metric_label_count": 0.0,
            "token_count": token_count,
        }
    max_labels_for_class_metrics = 256
    if all_labels.size > max_labels_for_class_metrics:
        true_labels, true_counts = np.unique(y_true, return_counts=True)
        order = np.argsort(true_counts)[::-1][:max_labels_for_class_metrics]
        labels = true_labels[order]
    else:
        labels = all_labels

    macro_f1_sum = 0.0
    weighted_f1_sum = 0.0
    support_sum = 0.0
    for label in labels.tolist():
        true_mask = y_true == label
        pred_mask = y_pred == label
        tp = float(np.logical_and(true_mask, pred_mask).sum())
        fn = float(np.logical_and(true_mask, np.logical_not(pred_mask)).sum())
        fp = float(np.logical_and(np.logical_not(true_mask), pred_mask).sum())
        support = tp + fn
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )
        macro_f1_sum += f1
        weighted_f1_sum += f1 * support
        support_sum += support

    macro_f1 = macro_f1_sum / float(labels.size)
    weighted_f1 = weighted_f1_sum / support_sum if support_sum > 0 else 0.0
    macro_auc, weighted_auc = _compute_hard_ovr_auroc(
        y_true=y_true,
        y_pred=y_pred,
        labels=labels,
    )

    return {
        "accuracy": accuracy,
        "f1_micro": accuracy,
        "f1_macro": float(macro_f1),
        "f1_weighted": float(weighted_f1),
        "auroc_macro_ovr_hard": float(macro_auc) if macro_auc is not None else 0.0,
        "auroc_weighted_ovr_hard": float(weighted_auc)
        if weighted_auc is not None
        else 0.0,
        "class_metric_label_count": float(labels.size),
        "token_count": token_count,
    }


def compute_lora_sparsity(
    model: torch.nn.Module | None, threshold: float
) -> dict[str, float]:
    result = {
        "sparsity_ratio": 0.0,
        "zero_count": 0.0,
        "total_count": 0.0,
        "a_sparsity_ratio": 0.0,
        "b_sparsity_ratio": 0.0,
    }
    if model is None:
        return result

    total = 0
    zeros = 0
    a_total = 0
    a_zeros = 0
    b_total = 0
    b_zeros = 0
    for name, param in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            continue
        if not torch.is_tensor(param):
            continue
        data = param.detach()
        cnt = int(data.numel())
        z = int((data.abs() <= threshold).sum().item())
        total += cnt
        zeros += z
        if "lora_A" in name:
            a_total += cnt
            a_zeros += z
        elif "lora_B" in name:
            b_total += cnt
            b_zeros += z

    result["zero_count"] = float(zeros)
    result["total_count"] = float(total)
    result["sparsity_ratio"] = float(zeros / total) if total > 0 else 0.0
    result["a_sparsity_ratio"] = float(a_zeros / a_total) if a_total > 0 else 0.0
    result["b_sparsity_ratio"] = float(b_zeros / b_total) if b_total > 0 else 0.0
    return result


class EpochTrainMetricCallback(TrainerCallback):
    def __init__(
        self,
        threshold: float = 1e-6,
        eval_each_epoch: bool = True,
        allow_train_dataset_eval: bool = False,
        eval_dataset_role: str = "auto",
    ) -> None:
        self._threshold = threshold
        self._eval_each_epoch = eval_each_epoch
        self._allow_train_dataset_eval = allow_train_dataset_eval
        role = str(eval_dataset_role).strip().lower()
        if role not in {"auto", "train", "validation"}:
            role = "auto"
        self._eval_dataset_role = role
        self._trainer: SFTTrainer | None = None
        self._last_step_exported = -1

    def bind_trainer(self, trainer: SFTTrainer) -> None:
        self._trainer = trainer

    def _export_lora_adapter_snapshot(self, *, state, tag: str) -> None:
        if self._trainer is None:
            return
        output_dir = str(getattr(self._trainer.args, "output_dir", ""))
        if not output_dir:
            return
        model = (
            getattr(self._trainer, "model_wrapped", None)
            or getattr(self._trainer, "model", None)
        )
        if model is None or not hasattr(model, "save_pretrained"):
            return

        output_path = Path(output_dir)
        snapshot_dir = output_path / "adapter_snapshots" / tag
        metadata = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": _safe_float(getattr(state, "epoch", 0.0)),
            "global_step": int(getattr(state, "global_step", 0)),
            "tag": tag,
            "output_dir": output_dir,
        }

        try:
            output_path.mkdir(parents=True, exist_ok=True)
            snapshot_dir.mkdir(parents=True, exist_ok=True)
            try:
                model.save_pretrained(str(output_path), safe_serialization=True)
                model.save_pretrained(str(snapshot_dir), safe_serialization=True)
            except TypeError:
                model.save_pretrained(str(output_path))
                model.save_pretrained(str(snapshot_dir))
            _write_json(snapshot_dir / "snapshot_meta.json", metadata)
            _write_json(output_path / "adapter_export_latest.json", metadata)
        except Exception as e:
            log_warning("failed to export LoRA adapter snapshot (%s): %s", tag, e)

    def _persist_epoch_metrics(
        self,
        *,
        state,
        metrics: dict[str, object],
        sparsity: dict[str, float],
        eval_prefix: str,
    ) -> None:
        if self._trainer is None:
            return
        output_dir = str(getattr(self._trainer.args, "output_dir", ""))
        if not output_dir:
            return
        worker_id = _infer_worker_id_from_output_dir(output_dir)
        payload = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "epoch": _safe_float(getattr(state, "epoch", 0.0)),
            "global_step": int(getattr(state, "global_step", 0)),
            "worker_id": worker_id,
            "output_dir": output_dir,
            "metric_prefix": eval_prefix,
            "metrics": {k: _jsonable(v) for k, v in metrics.items()},
            "sparsity": {k: _jsonable(v) for k, v in sparsity.items()},
        }

        destinations: list[Path] = [Path(output_dir) / "epoch_metrics"]
        run_artifact_dir = os.environ.get("RUN_ARTIFACT_DIR", "").strip()
        if run_artifact_dir:
            destinations.append(Path(run_artifact_dir) / "epoch_metrics")

        for root in destinations:
            try:
                jsonl_path = root / f"worker_{worker_id}.jsonl"
                latest_path = root / f"worker_{worker_id}_latest.json"
                _append_jsonl(jsonl_path, payload)
                _write_json(latest_path, payload)
            except Exception as e:
                log_warning("failed to persist epoch metrics under %s: %s", root, e)

    def on_train_begin(self, args, state, control, **kwargs):
        publish_training_progress(stage="training_started",
            worker_id=_infer_worker_id_from_output_dir(str(args.output_dir)), step=state.global_step)
        self._export_lora_adapter_snapshot(state=state, tag="initial")
        return control

    def on_train_end(self, args, state, control, **kwargs):
        self._export_lora_adapter_snapshot(state=state, tag="final")
        return control

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        sparsity = compute_lora_sparsity(model=model, threshold=self._threshold)
        epoch_token = f"{_safe_float(getattr(state, 'epoch', 0.0)):06.2f}".replace(
            ".", "p"
        )
        step_token = f"{int(getattr(state, 'global_step', 0)):08d}"
        self._export_lora_adapter_snapshot(
            state=state,
            tag=f"epoch_{epoch_token}_step_{step_token}",
        )
        log_info(
            "epoch %.2f LoRA sparsity ratio=%.6f (A=%.6f, B=%.6f, zeros=%s/%s)",
            _safe_float(state.epoch),
            sparsity["sparsity_ratio"],
            sparsity["a_sparsity_ratio"],
            sparsity["b_sparsity_ratio"],
            int(sparsity["zero_count"]),
            int(sparsity["total_count"]),
        )
        if self._eval_each_epoch and self._trainer is not None:
            eval_dataset = (
                self._trainer.eval_dataset
                if self._trainer.eval_dataset is not None
                else self._trainer.train_dataset
            )
            looks_like_train_eval = (
                self._eval_dataset_role == "train"
                or eval_dataset is self._trainer.train_dataset
            )
            metric_key_prefix = "train" if looks_like_train_eval else "eval"
            if (
                looks_like_train_eval
                and not self._allow_train_dataset_eval
            ):
                log_info(
                    "epoch %.2f skipped per-epoch train-dataset evaluation "
                    "(set epoch_eval_allow_train_dataset=1 to enable).",
                    _safe_float(state.epoch),
                )
                self._persist_epoch_metrics(
                    state=state,
                    metrics={},
                    sparsity=sparsity,
                    eval_prefix=f"{metric_key_prefix}_skipped",
                )
                return control
            try:
                metrics = self._trainer.evaluate(
                    eval_dataset=eval_dataset,
                    metric_key_prefix=metric_key_prefix,
                )
            except Exception as e:
                log_warning(
                    "epoch %.2f per-epoch evaluation failed: %s",
                    _safe_float(state.epoch),
                    e,
                )
                self._persist_epoch_metrics(
                    state=state,
                    metrics={"error": str(e)},
                    sparsity=sparsity,
                    eval_prefix=f"{metric_key_prefix}_error",
                )
                return control
            metrics.update(
                {
                    f"{metric_key_prefix}_sparsity_ratio": sparsity["sparsity_ratio"],
                    f"{metric_key_prefix}_lora_zero_count": sparsity["zero_count"],
                    f"{metric_key_prefix}_lora_total_count": sparsity["total_count"],
                    f"{metric_key_prefix}_lora_a_sparsity_ratio": sparsity["a_sparsity_ratio"],
                    f"{metric_key_prefix}_lora_b_sparsity_ratio": sparsity["b_sparsity_ratio"],
                }
            )
            self._trainer.log(metrics)
            self._persist_epoch_metrics(
                state=state,
                metrics=metrics,
                sparsity=sparsity,
                eval_prefix=metric_key_prefix,
            )
            loss_key = f"{metric_key_prefix}_loss"
            acc_key = f"{metric_key_prefix}_accuracy"
            f1_macro_key = f"{metric_key_prefix}_f1_macro"
            auroc_macro_key = f"{metric_key_prefix}_auroc_macro_ovr_hard"
            auroc_weighted_key = f"{metric_key_prefix}_auroc_weighted_ovr_hard"
            log_info(
                "epoch %.2f summary[%s]: loss=%.6f acc=%.6f f1_macro=%.6f auroc_macro=%.6f auroc_weighted=%.6f sparsity=%.6f",
                _safe_float(state.epoch),
                metric_key_prefix,
                _safe_float(metrics.get(loss_key)),
                _safe_float(metrics.get(acc_key)),
                _safe_float(metrics.get(f1_macro_key)),
                _safe_float(metrics.get(auroc_macro_key)),
                _safe_float(metrics.get(auroc_weighted_key)),
                sparsity["sparsity_ratio"],
            )
        else:
            self._persist_epoch_metrics(
                state=state,
                metrics={},
                sparsity=sparsity,
                eval_prefix="none",
            )
        return control

    def on_log(self, args, state, control, logs=None, **kwargs):
        publish_training_progress(stage="training_step",
            worker_id=_infer_worker_id_from_output_dir(str(args.output_dir)), step=state.global_step)
        # The relation-evaluation watchdog waits for an adapter export whose
        # metadata global step is at least the latest logged training step.
        # Long epochs otherwise leave only the initial export available, so
        # every interim evaluation is skipped until training ends. Export
        # once at each configured interim boundary while retaining the normal
        # step-metric logging below.
        raw_interval = os.environ.get("INTERIM_EVAL_INTERVAL_STEPS", "0").strip()
        try:
            interval = int(raw_interval)
        except (TypeError, ValueError):
            interval = 0
        step = int(getattr(state, "global_step", 0) or 0)
        if interval > 0 and step > 0 and step % interval == 0 and step != self._last_step_exported:
            self._export_lora_adapter_snapshot(
                state=state,
                tag=f"step_{step:08d}",
            )
            self._last_step_exported = step
        if not isinstance(logs, dict):
            return
        keys = (
            "loss",
            "learning_rate",
            "grad_norm",
            "train_loss",
            "eval_loss",
            "train_accuracy",
            "eval_accuracy",
            "train_f1_micro",
            "eval_f1_micro",
            "train_f1_macro",
            "eval_f1_macro",
            "train_f1_weighted",
            "eval_f1_weighted",
            "train_auroc_macro_ovr_hard",
            "eval_auroc_macro_ovr_hard",
            "train_auroc_weighted_ovr_hard",
            "eval_auroc_weighted_ovr_hard",
            "train_class_metric_label_count",
            "eval_class_metric_label_count",
            "train_sparsity_ratio",
            "eval_sparsity_ratio",
            "epoch",
        )
        parts = []
        for key in keys:
            if key in logs:
                value = logs[key]
                if isinstance(value, float):
                    parts.append(f"{key}={value:.6f}")
                else:
                    parts.append(f"{key}={value}")
        if parts:
            log_info("step %s metrics: %s", state.global_step, ", ".join(parts))


class SFTTrainerMinxin(ExecutorProtocol, Protocol):
    _sft_trainer: None | SFTTrainer = None
    _sft_original_model: torch.nn.Module | None = None

    @property
    def sft_trainer(self) -> SFTTrainer:
        assert self._sft_trainer is not None
        return self._sft_trainer

    def get_sft_trainer_cls(self) -> type[SFTTrainer]:
        return SFTTrainer

    def get_sft_trainer_kwargs(self, executor: Executor) -> dict:
        return {}

    def get_sft_trainer(self, executor: Executor | None = None) -> SFTTrainer:
        os.environ["NO_TOKENIZER_TRANSFORMS"] = "1"
        if self._sft_trainer is not None:
            return self._sft_trainer
        assert executor is not None
        device = self.context.get_device(set_visible_device=True)
        self.context.release_device_lock()
        log_debug("use device %s", device)
        executor.set_device(device)

        output_dir = os.path.join(self.save_dir, "SFTTrainer")
        training_args = get_SFTConfig(
            config=self.config, executor=executor, output_dir=output_dir
        )
        if self.hold_log_lock:
            log_info("SFTConfig is %s", training_args)

        model = _select_sft_execution_model(self.config, executor)
        # Recent Trainer/Accelerate versions may expose the underlying
        # Transformers model through ``model_wrapped`` even when the executor
        # supplied a trainable PeftModel. Keep the original reference so state
        # export can use the adapter-aware model after training.
        self._sft_original_model = model
        train_dataset = self.get_sft_trainer_dataset(executor, is_training=True)
        eval_dataset = train_dataset
        trainer_cls = self.get_sft_trainer_cls()
        trainer_kwargs = self.get_sft_trainer_kwargs(executor)
        algorithm_kwargs = self.config.algorithm_kwargs
        eval_each_epoch = True
        sparsity_threshold = 1e-6
        epoch_eval_use_validation = False
        eval_dataset_role = "train"
        allow_train_dataset_eval = _to_bool(
            os.environ.get("EPOCH_EVAL_ALLOW_TRAIN_DATASET", "0")
        )
        if isinstance(algorithm_kwargs, Mapping):
            if "eval_each_epoch" in algorithm_kwargs:
                eval_each_epoch = _to_bool(algorithm_kwargs["eval_each_epoch"])
            elif "epoch_eval_each_epoch" in algorithm_kwargs:
                eval_each_epoch = _to_bool(algorithm_kwargs["epoch_eval_each_epoch"])
            if "epoch_eval_use_validation" in algorithm_kwargs:
                epoch_eval_use_validation = _to_bool(
                    algorithm_kwargs["epoch_eval_use_validation"]
                )
            elif "enable_epoch_validation" in algorithm_kwargs:
                epoch_eval_use_validation = _to_bool(
                    algorithm_kwargs["enable_epoch_validation"]
                )
            if "sparsity_threshold" in algorithm_kwargs:
                sparsity_threshold = float(algorithm_kwargs["sparsity_threshold"])
            if "epoch_eval_allow_train_dataset" in algorithm_kwargs:
                allow_train_dataset_eval = _to_bool(
                    algorithm_kwargs["epoch_eval_allow_train_dataset"]
                )
        if epoch_eval_use_validation:
            try:
                tester_getter = getattr(self, "get_tester", None)
                if callable(tester_getter):
                    validation_tester = tester_getter(
                        phase=MachineLearningPhase.Validation, for_evaluation=True
                    )
                    eval_dataset = self.get_sft_trainer_dataset(
                        executor=validation_tester, is_training=False
                    )
                    eval_dataset_role = "validation"
                    log_info(
                        "Using validation dataset for epoch-level metrics, size=%s",
                        len(eval_dataset),
                    )
                else:
                    eval_dataset = None
                    eval_dataset_role = "unavailable"
                    log_warning(
                        "epoch validation was requested but get_tester is unavailable; "
                        "built-in validation is disabled and training data will not be used as validation"
                    )
            except Exception as e:
                eval_dataset = None
                eval_dataset_role = "unavailable"
                log_warning(
                    "Failed to build the validation dataset for epoch metrics; "
                    "built-in validation is disabled and training data will not be used as validation: %s",
                    e,
                )
        trainer_init_kwargs = {
            "train_dataset": train_dataset,
            "eval_dataset": eval_dataset,
            "args": training_args,
            "compute_metrics": compute_causal_lm_metrics,
            "preprocess_logits_for_metrics": preprocess_logits_for_metrics,
            **trainer_kwargs,
        }
        # The executor normally returns a model that is already wrapped by
        # PEFT. Passing peft_config again makes SFTTrainer add a second
        # adapter, which changes the trainable path and emits a warning.
        if getattr(model, "peft_config", None) is None:
            trainer_init_kwargs.setdefault(
                "peft_config", executor.running_model_evaluator.peft_config
            )
        else:
            log_info("Reusing the existing PEFT adapter for SFTTrainer")
            phase = getattr(executor, "phase", MachineLearningPhase.Training)
            _prepare_existing_peft_model_for_training(
                model,
                allow_inference_only=phase is not MachineLearningPhase.Training,
            )
        sft_trainer = trainer_cls(model, **trainer_init_kwargs)
        assert sft_trainer.model is sft_trainer.model_wrapped
        metric_callback = EpochTrainMetricCallback(
            threshold=sparsity_threshold,
            eval_each_epoch=eval_each_epoch,
            allow_train_dataset_eval=allow_train_dataset_eval,
            eval_dataset_role=eval_dataset_role,
        )
        metric_callback.bind_trainer(sft_trainer)
        sft_trainer.add_callback(metric_callback)
        self._sft_trainer = sft_trainer
        return self._sft_trainer

    def get_sft_trainer_dataset(
        self, executor: Executor, *, is_training: bool = False
    ) -> Dataset:
        records = executor.dataloader.dataset
        source_record_count = len(records)
        assert isinstance(executor.model_evaluator, HuggingFaceModelEvaluator)
        tokenizer = executor.model_evaluator.tokenizer

        dataset_kwargs = getattr(self.config.dc_config, "dataset_kwargs", {})
        relation_prompt = (
            str(dataset_kwargs.get("prompt_file", "")).startswith("medical_relation")
            if isinstance(dataset_kwargs, Mapping)
            else False
        )
        if relation_prompt:
            train_record_cap = int(os.environ.get("RELATION_TRAIN_MAX_RECORDS", "0"))
            if is_training and train_record_cap > 0 and len(records) > train_record_cap:
                selected_indices, sample_summary = select_relation_training_indices(
                    records,
                    max_records=train_record_cap,
                    positive_share=float(
                        os.environ.get("RELATION_POSITIVE_TARGET_SHARE", "0.25")
                    ),
                    seed=int(os.environ.get("EXPERIMENT_SEED", "17")),
                )
                records = [records[index] for index in selected_indices]
                log_info(
                    "relation_training_mini_sample source_rows=%d selected_rows=%d "
                    "positive_rows=%d negative_rows=%d positive_share=%.4f "
                    "relation_types=%s seed=%d",
                    sample_summary["source_records"],
                    sample_summary["selected_records"],
                    sample_summary["positive_records"],
                    sample_summary["negative_records"],
                    sample_summary.get("positive_share", 0.0),
                    ",".join(sample_summary["relation_types"]),
                    sample_summary["seed"],
                )
            log_info(
                "dataset size is %s (source_rows=%s training_split=%s cap=%s)",
                len(records),
                source_record_count,
                is_training,
                train_record_cap if is_training else 0,
            )
            max_length = int(dataset_kwargs.get("input_max_len", 2048))
            targets: list[str] = []
            prompts: list[str] = []
            positive_flags: list[bool] = []
            inline_target_flags: list[bool] = []
            for record in records:
                if not isinstance(record, Mapping):
                    raise TypeError("medical relation SFT expects mapping records")
                formatted_text = record.get("input")
                if not isinstance(formatted_text, str):
                    raise TypeError("medical relation SFT record is missing string input")
                has_relation_target, relation_target = relation_target_from_record(record)
                if has_relation_target:
                    target = str(relation_target)
                else:
                    target_value = record.get("output")
                    if not isinstance(target_value, str):
                        raise ValueError("medical relation SFT record is missing its target")
                    target = target_value
                prompt, completion, has_inline_target = split_relation_prompt_completion(
                    formatted_text, target
                )
                chat_enabled = _to_bool(os.environ.get("RELATION_CHAT_TEMPLATE", "0"))
                compaction_mode = os.environ.get("FEDEX_PAPER_TRAIN_CONTEXT_COMPACTION", "")
                if is_training and getattr(self, "_ntk_paper_objective", False) and compaction_mode:
                    from src.command.relation_train_compaction import MODE, fit_training_prompt
                    if compaction_mode != MODE:
                        raise ValueError("unqualified paper TRAIN context compaction mode")
                    prompt, context_audit = fit_training_prompt(
                        prompt, completion, record, tokenizer,
                        max_length=max_length, chat=chat_enabled,
                    )
                    if context_audit["compacted"]:
                        log_info(
                            "paper_train_context_compaction mode=%s before_tokens=%d "
                            "after_tokens=%d entity_count=%d radius=%d gold_target_unchanged=1",
                            compaction_mode, context_audit["before_tokens"],
                            context_audit["after_tokens"], context_audit["entity_count"],
                            context_audit["radius"],
                        )
                elif chat_enabled:
                    prompt = format_relation_chat_prompt(prompt, tokenizer)
                prompts.append(prompt)
                targets.append(completion)
                inline_target_flags.append(has_inline_target)
                relations = record.get("relations")
                positive_flags.append(bool(relations) if isinstance(relations, list) else False)

            if any(inline_target_flags) and not all(inline_target_flags):
                raise ValueError(
                    "medical relation training batch mixes target-bearing and evaluation prompts"
                )
            training_data = bool(inline_target_flags and all(inline_target_flags))
            eos = str(getattr(tokenizer, "eos_token", "") or "")
            tokenized = tokenizer(
                [prompt + target + eos for prompt, target in zip(prompts, targets)],
                add_special_tokens=True,
                padding=False,
                truncation=False,
            )
            sequence_lengths = [len(ids) for ids in tokenized["input_ids"]]
            keep_indices = [
                index for index, length in enumerate(sequence_lengths)
                if length <= max_length
            ]
            dropped_oversize = len(records) - len(keep_indices)
            if (is_training and getattr(self, "_ntk_paper_objective", False)
                    and dropped_oversize):
                raise RuntimeError(
                    "paper training cannot discard selected source records: "
                    f"selected_rows={len(records)} kept_rows={len(keep_indices)} "
                    f"oversized_dropped={dropped_oversize}; "
                    "zero-skip input preparation requires explicit qualification"
                )
            max_drop_fraction = float(
                os.environ.get("RELATION_MAX_OVERSIZE_DROP_FRACTION", "0.05")
            )
            if dropped_oversize / max(1, len(records)) > max_drop_fraction:
                raise RuntimeError(
                    "medical relation SFT would drop "
                    f"{dropped_oversize}/{len(records)} records because the full target "
                    f"does not fit max_length={max_length}; compact the entity context or "
                    "increase the validated context budget"
                )

            prepared = [
                {"prompt": prompts[index], "completion": targets[index]}
                for index in keep_indices
            ]
            kept_positive = [
                prepared_index
                for prepared_index, original_index in enumerate(keep_indices)
                if positive_flags[original_index]
            ]
            positive_count = len(kept_positive)
            negative_count = len(prepared) - positive_count
            if training_data and positive_count == 0:
                raise RuntimeError(
                    "medical relation SFT training split contains no positive relation rows"
                )
            target_share = 0.0
            balance_summary = {
                "positive_duplicates_added": 0,
                "final_positive_share": positive_count / max(1, len(prepared)),
                "max_positive_multiplicity": 1,
            }
            if training_data and positive_count and negative_count:
                target_share = min(
                    0.8,
                    max(0.05, float(os.environ.get("RELATION_POSITIVE_TARGET_SHARE", "0.25"))),
                )
                repeat_cap = max(1, int(os.environ.get("RELATION_POSITIVE_MAX_REPEAT", "10")))
                prepared, balance_summary = add_positive_repeats_to_target_share(
                    prepared,
                    kept_positive,
                    target_share=target_share,
                    seed=int(os.environ.get("EXPERIMENT_SEED", "17")),
                    max_repeat=repeat_cap,
                )

            log_info(
                "relation_sft_preflight source_rows=%d selected_rows=%d kept=%d oversized_dropped=%d "
                "max_length=%d completion_only_loss=1 positive_rows=%d "
                "negative_rows=%d target_positive_share=%.4f positive_duplicates_added=%d "
                "max_positive_repeat=%d final_positive_share=%.4f",
                source_record_count,
                len(records),
                len(keep_indices),
                dropped_oversize,
                max_length,
                positive_count,
                negative_count,
                target_share,
                balance_summary["positive_duplicates_added"],
                balance_summary["max_positive_multiplicity"],
                balance_summary["final_positive_share"],
            )
            if not prepared:
                raise RuntimeError("medical relation SFT preflight kept no records")
            return Dataset.from_list(prepared)

        dataset = Dataset.from_list(records)

        def preprocess_function(examples):
            res = tokenizer(
                examples["input"],
                truncation=True,
                padding=True,
                max_length=self.config.dc_config.dataset_kwargs["input_max_len"],
            ).to(device=executor.device, non_blocking=True)
            return res

        return dataset.map(
            preprocess_function, batched=True, new_fingerprint=str(uuid.uuid4())
        )

    def sft_get_perf_model_state_dict(self) -> TensorDict:
        assert self._sft_trainer is not None
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        model_candidates = []
        seen_model_ids = set()
        original_model = getattr(self, "_sft_original_model", None)
        if original_model is not None:
            model_candidates.append(original_model)
        accelerator = getattr(self._sft_trainer, "accelerator", None)
        unwrap_model = getattr(accelerator, "unwrap_model", None)
        wrapped_model = getattr(self._sft_trainer, "model_wrapped", None)
        if callable(unwrap_model) and wrapped_model is not None:
            try:
                unwrapped_model = unwrap_model(wrapped_model)
            except Exception:
                unwrapped_model = None
            if unwrapped_model is not None:
                model_candidates.append(unwrapped_model)
        for model_candidate in (
            wrapped_model,
            getattr(self._sft_trainer, "model", None),
        ):
            if model_candidate is None:
                continue
            if id(model_candidate) in seen_model_ids:
                continue
            seen_model_ids.add(id(model_candidate))
            model_candidates.append(model_candidate)

        export_errors = []
        data = None
        for model_candidate in model_candidates:
            try:
                data = get_perf_or_peft_model_state_dict(
                    model_candidate,
                    fallback_to_model_state_dict=False,
                )
                break
            except (AssertionError, AttributeError, TypeError) as exc:
                export_errors.append(
                    f"{type(model_candidate).__name__}:{type(exc).__name__}"
                )

        if data is None:
            if not model_candidates:
                raise RuntimeError("SFTTrainer did not expose a model for adapter export")
            fallback_model = model_candidates[-1]
            log_warning(
                "falling back to the trainer model state dict for adapter export "
                "after candidates failed: %s",
                ", ".join(export_errors),
            )
            data = fallback_model.state_dict()
        return tensor_to(data, device=torch.device("cpu"))

    def clear_sft_trainer(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            log_info("before clear used cuda memory: %s", torch.cuda.memory_allocated())
        if self._sft_trainer is not None:
            self._sft_trainer.model.to("cpu")
        self._sft_trainer = None
        self._sft_original_model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            gc.collect()
            torch.cuda.empty_cache()
            log_info("after clear used cuda memory: %s", torch.cuda.memory_allocated())
