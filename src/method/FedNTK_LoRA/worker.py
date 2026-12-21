from __future__ import annotations

from collections.abc import Mapping
import os
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

try:
    from torch.func import functional_call as torch_functional_call
except Exception:
    torch_functional_call = None

try:
    from torch.nn.utils.stateless import functional_call as stateless_functional_call
except Exception:
    stateless_functional_call = None

try:
    from cyy_naive_lib.log import log_debug, log_warning
except ImportError:
    def log_debug(*args, **kwargs):
        pass

    def log_warning(*args, **kwargs):
        print(*args, **kwargs)

try:
    from cyy_torch_toolbox import Executor, TensorDict
    try:
        from cyy_preprocessing_pipeline import tensor_clone
    except ImportError:
        from cyy_torch_toolbox import tensor_clone
except ImportError:
    class Executor:
        pass

    class TensorDict(dict):
        pass

    def tensor_clone(x):
        return x

from trl import SFTTrainer
from cyy_torch_toolbox.ml_type import StopExecutingException

from src.fedex_paper_backend import paper_execution_logits, validate_paper_backend
from src.fedex_paper_objective import (
    paper_model_logits, paper_group_penalty, record_mean_causal_loss,
)
from src.fedex_paper_worker import (
    configure_paper_worker, begin_paper_gradient, record_paper_batch,
    finish_paper_gradient, attach_paper_message,
)
from src.fedntk_pruning import apply_bounded_lora_threshold
from src.command.lora_state_utils import canonical_lora_key, canonicalize_lora_state
from src.sft import load_perf_model_state_dict

from ..method_forward import SFTTrainerWorker


def _to_bool(value: Any) -> bool:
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


def _canonical_lora_name(name: str) -> str:
    """Normalize PEFT names for reference-state lookup."""
    return canonical_lora_key(name)


def _get_output_logits(outputs: Any) -> torch.Tensor:
    if isinstance(outputs, Mapping):
        logits = outputs.get("logits", None)
        if logits is not None:
            return logits
    logits = getattr(outputs, "logits", None)
    if logits is None:
        raise RuntimeError("Model output does not provide logits")
    return logits


def _select_evenly_spaced_indices(
    total_count: int, max_count: int
) -> set[int] | None:
    """Select a deterministic, evenly spaced subset of batch indices."""
    if total_count <= 0 or max_count <= 0 or total_count <= max_count:
        return None
    if max_count == 1:
        return {0}
    return {
        int(round(index * (total_count - 1) / (max_count - 1)))
        for index in range(max_count)
    }


class FedNTKLoRATrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        # Trainer-only opt-in until the complete server/leader workflow is ready.
        self.ntk_paper_objective = _to_bool(kwargs.pop("ntk_paper_objective", False))
        self.ntk_paper_memory_backend = validate_paper_backend(
            kwargs.pop("ntk_paper_memory_backend", "whole_model"))
        if not self.ntk_paper_objective and self.ntk_paper_memory_backend != "whole_model":
            raise ValueError("layer replay requires explicit paper objective mode")
        self.ntk_lambda_a = float(kwargs.pop("ntk_lambda_a", 0.0))
        self.ntk_lambda_b = float(kwargs.pop("ntk_lambda_b", 0.0))
        self.ntk_hard_threshold = float(kwargs.pop("ntk_hard_threshold", 0.0))
        self.ntk_hard_threshold_a = float(
            kwargs.pop("ntk_hard_threshold_a", self.ntk_hard_threshold)
        )
        self.ntk_hard_threshold_b = float(
            kwargs.pop("ntk_hard_threshold_b", self.ntk_hard_threshold)
        )
        self.ntk_max_layer_sparsity = float(
            kwargs.pop("ntk_max_layer_sparsity", 0.70)
        )
        self.ntk_max_lora_b_sparsity = float(
            kwargs.pop("ntk_max_lora_b_sparsity", 0.20)
        )
        self.ntk_min_layer_nonzero = int(kwargs.pop("ntk_min_layer_nonzero", 2048))
        self.ntk_linearization_eps = float(kwargs.pop("ntk_linearization_eps", 0.05))
        self.ntk_correction_clip_value = float(
            kwargs.pop("ntk_correction_clip_value", 20.0)
        )
        self.ntk_sent_grad_max_norm = float(
            kwargs.pop("ntk_sent_grad_max_norm", 50.0)
        )
        self.ntk_gradient_transport_dtype = str(
            kwargs.pop("ntk_gradient_transport_dtype", "float32")
        ).strip().lower()
        self.ntk_capture_local_gradients = _to_bool(
            kwargs.pop("ntk_capture_local_gradients", False)
        )
        self.ntk_leader_init_use_standard_loss = _to_bool(
            kwargs.pop("ntk_leader_init_use_standard_loss", True)
        )
        self.latest_lora_gradients: dict[str, torch.Tensor] = {}
        self._reference_lora_state: dict[str, torch.Tensor] | None = None
        self._reference_parameter_count = 0
        self._reference_match_count = 0
        self._last_gradient_norm = 0.0
        self._last_gradient_batch_count = 0
        self._last_gradient_available_batch_count = 0
        self._standard_loss_mode = False
        super().__init__(*args, **kwargs)

    def set_ntk_reference_state(self, reference_state: TensorDict | None) -> None:
        if not reference_state:
            self._reference_lora_state = None
            return
        normalized_reference_state, _ = canonicalize_lora_state({
            name: tensor for name, tensor in reference_state.items()
            if "lora_A" in str(name) or "lora_B" in str(name)
        })
        self._reference_lora_state = normalized_reference_state
        self._reference_parameter_count = len(self._reference_lora_state)
        log_debug(
            "FedNTK-LoRA reference layers: %s", list(self._reference_lora_state.keys())
        )

    def set_ntk_standard_loss_mode(self, enabled: bool) -> None:
        self._standard_loss_mode = bool(
            enabled and self.ntk_leader_init_use_standard_loss
        )

    def get_ntk_diagnostics(self) -> dict[str, Any]:
        parameter_count = int(self._reference_parameter_count)
        match_count = int(self._reference_match_count)
        return {
            "ntk_reference_layer_count": parameter_count,
            "ntk_reference_match_count": match_count,
            "ntk_reference_match_ratio": (
                float(match_count / parameter_count) if parameter_count else 0.0
            ),
            "ntk_gradient_layer_count": len(self.latest_lora_gradients),
            "ntk_gradient_norm": float(self._last_gradient_norm),
            "ntk_gradient_transport_dtype": self.ntk_gradient_transport_dtype,
            "ntk_gradient_batch_count": int(self._last_gradient_batch_count),
            "ntk_gradient_available_batch_count": int(
                self._last_gradient_available_batch_count
            ),
            "ntk_standard_loss_mode": self._standard_loss_mode,
        }

    def _get_lora_named_parameters(self, model) -> dict[str, nn.Parameter]:
        return {
            name: param
            for name, param in model.named_parameters()
            if param.requires_grad and ("lora_A" in name or "lora_B" in name)
        }

    def _split_inputs(self, inputs: dict[str, Any]) -> tuple[dict[str, Any], Any]:
        labels = inputs.get("labels", None)
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        return model_inputs, labels

    def _call_model_functionally(
        self, model, params: dict[str, torch.Tensor], model_inputs: dict[str, Any]
    ):
        if torch_functional_call is not None:
            for runner in (
                lambda: torch_functional_call(
                    model, params, args=(), kwargs=model_inputs, strict=False
                ),
                lambda: torch_functional_call(
                    model, params, args=(), kwargs=model_inputs
                ),
                lambda: torch_functional_call(model, params, (), model_inputs),
            ):
                try:
                    return runner()
                except TypeError:
                    continue

        if stateless_functional_call is not None:
            for runner in (
                lambda: stateless_functional_call(
                    model, params, args=(), kwargs=model_inputs
                ),
                lambda: stateless_functional_call(model, params, (), model_inputs),
            ):
                try:
                    return runner()
                except TypeError:
                    continue

        raise RuntimeError("No compatible functional_call implementation available")

    def _build_parameter_overrides(
        self,
        lora_named_params: dict[str, nn.Parameter],
        eps: float,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        assert self._reference_lora_state is not None
        ref_overrides: dict[str, torch.Tensor] = {}
        eps_overrides: dict[str, torch.Tensor] = {}
        match_count = 0
        for name, param in lora_named_params.items():
            ref = self._reference_lora_state.get(_canonical_lora_name(name), None)
            if ref is None:
                ref_param = param.detach()
            else:
                match_count += 1
                ref_param = ref.to(device=param.device, dtype=param.dtype)
            ref_overrides[name] = ref_param
            eps_overrides[name] = ref_param + eps * (param - ref_param)
        self._reference_parameter_count = len(lora_named_params)
        self._reference_match_count = match_count
        self._at_reference = bool(lora_named_params) and match_count == len(lora_named_params) and all(
            torch.equal(param.detach(), ref_overrides[name])
            for name, param in lora_named_params.items()
        )
        if lora_named_params and match_count < len(lora_named_params):
            log_warning(
                "FedNTK-LoRA reference coverage: matched=%s/%s ratio=%.4f",
                match_count,
                len(lora_named_params),
                match_count / len(lora_named_params),
            )
        return ref_overrides, eps_overrides

    def _compute_ntk_logits(
        self,
        model,
        inputs: dict[str, Any],
        lora_named_params: dict[str, nn.Parameter],
    ) -> tuple[torch.Tensor, Any]:
        model_inputs, labels = self._split_inputs(inputs)
        if getattr(self, "ntk_paper_objective", False):
            return paper_execution_logits(
                model, model_inputs, lora_named_params,
                backend=getattr(self, "ntk_paper_memory_backend", "whole_model")), labels
        if (
            not lora_named_params
            or not self._reference_lora_state
            or self._standard_loss_mode
        ):
            outputs = model(**model_inputs)
            return _get_output_logits(outputs), labels

        eps = self.ntk_linearization_eps
        if eps == 0:
            raise ValueError("ntk_linearization_eps must be non-zero")
        ref_overrides, eps_overrides = self._build_parameter_overrides(
            lora_named_params=lora_named_params, eps=eps
        )

        # At the expansion point the linearized model and its derivative
        # exactly equal the ordinary forward and its derivative. Avoid two
        # functional calls and checkpoint parameter swapping in this case.
        if self._at_reference:
            outputs = model(**model_inputs)
            return _get_output_logits(outputs), labels

        base_params = dict(model.named_parameters())
        ref_params = dict(base_params)
        ref_params.update(ref_overrides)
        with torch.no_grad():
            ref_logits = _get_output_logits(
                self._call_model_functionally(
                    model=model, params=ref_params, model_inputs=model_inputs
                )
            ).detach()

        eps_params = dict(base_params)
        eps_params.update(eps_overrides)
        eps_logits = _get_output_logits(
            self._call_model_functionally(
                model=model, params=eps_params, model_inputs=model_inputs
            )
        )
        correction = (eps_logits - ref_logits) / eps
        correction = torch.nan_to_num(correction, nan=0.0, posinf=0.0, neginf=0.0)
        if self.ntk_correction_clip_value > 0:
            correction = correction.clamp(
                min=-self.ntk_correction_clip_value,
                max=self.ntk_correction_clip_value,
            )
        ntk_logits = ref_logits + correction
        return ntk_logits, labels

    def _compute_task_loss(self, logits: torch.Tensor, labels: Any) -> torch.Tensor:
        if getattr(self, "ntk_paper_objective", False):
            return record_mean_causal_loss(logits, labels)
        if labels is None:
            return logits.new_zeros(())
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
        )

    def optimize_paper_correction(
        self, payload, batch_factory, *, step_size: float,
        max_steps: int, tolerance: float = 1e-6,
    ):
        """Leader-only opt-in solver; caller must perform validated final handoff.

        The batch factory must enumerate the complete same leader dataset in a
        repeatable order. This entry point does not save/export an adapter or
        communicate with sites and cannot mark the production workflow complete.
        """
        if not getattr(self, "ntk_paper_objective", False):
            raise ValueError("leader correction requires paper objective mode")
        if getattr(self, "_ntk_worker_id", None) != payload.get("leader_worker_id"):
            raise ValueError("only the designated leader can optimize the correction")
        if not callable(batch_factory):
            raise ValueError("leader batches require a repeatable factory")
        from src.fedex_paper_leader import optimize_leader_correction
        from src.fedex_paper_progress import progress_from_environment
        progress = progress_from_environment(self._ntk_worker_id, 2)
        def prepared_batches():
            for raw in batch_factory():
                yield self._prepare_inputs(raw)
        speed = {}
        for key, option in (("FEDEX_SPEED_LEADER_WARM_START", "warm_start"),
                            ("FEDEX_SPEED_LEADER_TRACE", "trace")):
            value = os.environ.get(key, "0").strip() or "0"
            if value not in ("0", "1"):
                raise ValueError(key + " must be 0 or 1")
            if value == "1" and option == "warm_start":
                speed["warm_start"] = True
            if value == "1" and option == "trace":
                artifacts = os.environ.get("RUN_ARTIFACT_DIR", "").strip()
                if not artifacts:
                    raise ValueError("FEDEX_SPEED_LEADER_TRACE=1 requires RUN_ARTIFACT_DIR")
                speed["trace_path"] = os.path.join(artifacts, "paper_leader_trace.jsonl")
        growth = os.environ.get("FEDEX_SPEED_LEADER_STEP_GROWTH", "1").strip() or "1"
        try:
            growth_value = float(growth)
        except ValueError:
            raise ValueError("FEDEX_SPEED_LEADER_STEP_GROWTH must be a finite number >= 1") from None
        if not 1 <= growth_value < float("inf"):
            raise ValueError("FEDEX_SPEED_LEADER_STEP_GROWTH must be a finite number >= 1")
        if growth_value != 1:
            speed["step_growth"] = growth_value
        anchor_text = os.environ.get("FEDEX_FIX_PROX_ANCHOR_ALPHA", "0").strip() or "0"
        try:
            anchor_value = float(anchor_text)
        except ValueError:
            raise ValueError("FEDEX_FIX_PROX_ANCHOR_ALPHA must be a finite number >= 0") from None
        if not 0 <= anchor_value < float("inf"):
            raise ValueError("FEDEX_FIX_PROX_ANCHOR_ALPHA must be a finite number >= 0")
        if anchor_value != 0:
            speed["anchor_alpha"] = anchor_value
        model = self.model_wrapped if hasattr(self, "model_wrapped") else self.model
        return optimize_leader_correction(
            model, payload, prepared_batches,
            lambda_output=self.ntk_lambda_a, lambda_input=self.ntk_lambda_b,
            step_size=step_size, max_steps=max_steps, tolerance=tolerance,
            progress=progress,
            memory_backend=getattr(self, "ntk_paper_memory_backend", "whole_model"),
            **speed,
        )

    def _compute_regularization_loss(
        self, lora_named_params: dict[str, nn.Parameter], device: torch.device,
        model=None,
    ) -> torch.Tensor:
        if getattr(self, "ntk_paper_objective", False):
            if model is None:
                raise ValueError("paper penalty requires model scaling metadata")
            return paper_group_penalty(model, lora_named_params,
                                       self.ntk_lambda_a, self.ntk_lambda_b)
        reg = torch.zeros((), device=device)
        for name, param in lora_named_params.items():
            if "lora_A" in name and self.ntk_lambda_a > 0:
                reg = reg + 0.5 * self.ntk_lambda_a * param.pow(2).sum()
            elif "lora_B" in name and self.ntk_lambda_b > 0:
                reg = reg + 0.5 * self.ntk_lambda_b * param.pow(2).sum()
        return reg

    def _get_batch_weight(self, prepared_inputs: dict[str, Any], labels: Any) -> float:
        if torch.is_tensor(labels) and labels.ndim > 0:
            return float(labels.shape[0])
        input_ids = prepared_inputs.get("input_ids", None)
        if torch.is_tensor(input_ids) and input_ids.ndim > 0:
            return float(input_ids.shape[0])
        return 1.0

    def _configure_ntk_gradient_checkpointing(self, model) -> None:
        """Keep parameter gradients connected during the NTK-only pass.

        Reentrant checkpointing drops gradients when none of the checkpoint
        inputs require gradients. The normal SFT trainer may configure this
        through ``SFTConfig``, but the temporary trainer used for the NTK pass
        must make the choice explicit.
        """
        candidates = [model]
        for attribute in ("base_model", "model"):
            candidate = getattr(model, attribute, None)
            if candidate is not None and candidate not in candidates:
                candidates.append(candidate)

        for candidate in candidates:
            if not bool(getattr(candidate, "is_gradient_checkpointing", False)):
                continue
            enable = getattr(candidate, "gradient_checkpointing_enable", None)
            if not callable(enable):
                continue
            try:
                enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                log_warning(
                    "FedNTK-LoRA: using nonreentrant gradient checkpointing "
                    "for the NTK gradient-only pass"
                )
            except TypeError:
                disable = getattr(candidate, "gradient_checkpointing_disable", None)
                if callable(disable):
                    disable()
                    log_warning(
                        "FedNTK-LoRA: disabled gradient checkpointing for the "
                        "NTK gradient-only pass because nonreentrant mode is "
                        "unsupported"
                    )
            break

    def _compute_lora_gradients(
        self, loss: torch.Tensor, lora_named_params: dict[str, nn.Parameter]
    ) -> dict[str, torch.Tensor]:
        if (
            not self.ntk_capture_local_gradients
            or not lora_named_params
            or not torch.is_grad_enabled()
        ):
            return {}
        grads = torch.autograd.grad(
            loss,
            list(lora_named_params.values()),
            retain_graph=True,
            allow_unused=True,
        )
        result: dict[str, torch.Tensor] = {}
        for (name, param), grad in zip(lora_named_params.items(), grads):
            if grad is None:
                grad = torch.zeros_like(param)
            result[name] = grad.detach().cpu()
        return self._clip_gradient_dict(result)

    def _clip_gradient_dict(
        self, gradients: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if not gradients:
            return gradients
        if getattr(self, "ntk_paper_objective", False):
            if not all(bool(torch.isfinite(g).all()) for g in gradients.values()):
                raise ValueError("nonfinite paper site gradient")
            self._last_gradient_norm = sum(float(g.double().square().sum())
                                           for g in gradients.values()) ** 0.5
            return gradients  # Clipping would change the prescribed correction.
        max_norm = self.ntk_sent_grad_max_norm
        if max_norm <= 0:
            return gradients

        squared_norm = 0.0
        for grad in gradients.values():
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            squared_norm += float(grad.pow(2).sum().item())
        total_norm = squared_norm ** 0.5
        if not torch.isfinite(torch.tensor(total_norm)):
            log_warning("FedNTK-LoRA: non-finite LoRA gradient norm, zeroing sent gradients")
            return {name: torch.zeros_like(grad) for name, grad in gradients.items()}
        self._last_gradient_norm = float(total_norm)
        if total_norm <= max_norm or total_norm == 0.0:
            return {
                name: torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                for name, grad in gradients.items()
            }

        scale = max_norm / (total_norm + 1e-12)
        log_warning(
            "FedNTK-LoRA: clip sent LoRA gradients from norm %.6f to %.6f",
            total_norm,
            max_norm,
        )
        return {
            name: torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0) * scale
            for name, grad in gradients.items()
        }

    def apply_hard_threshold_to_lora(self, model) -> dict[str, Any]:
        if getattr(self, "ntk_paper_objective", False):
            return {"total": 0, "total_entries": 0, "pruned_nonzero": 0,
                    "paper_entrywise_pruning_disabled": True}
        if self.ntk_hard_threshold_a <= 0 and self.ntk_hard_threshold_b <= 0:
            return {"total": 0, "total_entries": 0, "pruned_nonzero": 0}
        lora_named_params = self._get_lora_named_parameters(model)
        return apply_bounded_lora_threshold(
            lora_named_params,
            base_threshold=self.ntk_hard_threshold,
            threshold_a=self.ntk_hard_threshold_a,
            threshold_b=self.ntk_hard_threshold_b,
            max_layer_sparsity=self.ntk_max_layer_sparsity,
            max_lora_b_sparsity=self.ntk_max_lora_b_sparsity,
            min_layer_nonzero=self.ntk_min_layer_nonzero,
        )

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        lora_named_params = self._get_lora_named_parameters(model)
        ntk_logits, labels = self._compute_ntk_logits(
            model=model, inputs=inputs, lora_named_params=lora_named_params
        )
        task_loss = self._compute_task_loss(logits=ntk_logits, labels=labels)
        regularization_loss = self._compute_regularization_loss(
            lora_named_params=lora_named_params, device=task_loss.device, model=model
        )
        total_loss = task_loss + regularization_loss

        audit = getattr(self, "_paper_initialization_loss_audit", None)
        if audit is not None:
            audit(task_loss, regularization_loss, total_loss, labels, self.state)

        self.latest_lora_gradients = self._compute_lora_gradients(
            loss=(task_loss if getattr(self, "ntk_paper_objective", False) else total_loss),
            lora_named_params=lora_named_params
        )

        if return_outputs:
            return total_loss, {"logits": ntk_logits}
        return total_loss

    def _publish_gradient_progress(self, stage: str, batch: int = 0) -> None:
        root = os.environ.get("RUN_ARTIFACT_DIR", "").strip()
        if not root:
            return
        worker_id = int(getattr(self, "_ntk_worker_id", -1))
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"ntk_worker_progress_{worker_id}.json"
        payload = {"worker_id": worker_id, "stage": stage, "batch": batch,
                   "pid": os.getpid(), "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(payload) + "\n")
        tmp.replace(path)

    def compute_site_gradient_at_broadcast(self) -> dict[str, torch.Tensor]:
        model = self.model_wrapped if hasattr(self, "model_wrapped") else self.model
        lora_named_params = self._get_lora_named_parameters(model)
        paper_context = None
        if getattr(self, "ntk_paper_objective", False):
            self.latest_lora_gradients = {}
            paper_context = begin_paper_gradient(self, lora_named_params)
        if not lora_named_params:
            self.latest_lora_gradients = {}
            return {}

        self._publish_gradient_progress("gradient_setup")
        self._configure_ntk_gradient_checkpointing(model)
        model.train()
        try:
            progress_log_every = int(
                os.environ.get("NTK_GRADIENT_PROGRESS_LOG_EVERY", "200")
            )
        except Exception:
            progress_log_every = 200
        if progress_log_every < 0:
            progress_log_every = 0
        accumulated: dict[str, torch.Tensor] = {
            # Keep accumulation on-device and move once at the end.
            name: torch.zeros_like(param, device=param.device, dtype=torch.float32)
            for name, param in lora_named_params.items()
        }
        total_weight = 0.0
        batch_count = 0
        processed_batch_count = 0
        try:
            max_gradient_batches = int(
                os.environ.get("NTK_GRADIENT_MAX_BATCHES", "0")
            )
        except (TypeError, ValueError):
            max_gradient_batches = 0
        if getattr(self, "ntk_paper_objective", False) and max_gradient_batches != 0:
            raise ValueError("paper site risk requires every configured training record")
        if max_gradient_batches < 0:
            max_gradient_batches = 0
        if paper_context is not None:
            from src.fedex_paper_replay import PaperBatchReplay
            replay = getattr(self, "_paper_batch_replay", None)
            if replay is None:
                replay = PaperBatchReplay.from_trainer(self)
                self._paper_batch_replay = replay
            dataloader = replay
        else:
            dataloader = self.get_train_dataloader()
        try:
            available_batch_count = int(len(dataloader))
        except (TypeError, ValueError):
            available_batch_count = 0
        selected_batch_indices = _select_evenly_spaced_indices(
            available_batch_count, max_gradient_batches
        )
        self._last_gradient_available_batch_count = available_batch_count
        log_warning(
            "FedNTK-LoRA gradient-only pass start: gradients=%s progress_every=%s "
            "available_batches=%s selected_batches=%s",
            len(lora_named_params),
            progress_log_every,
            available_batch_count,
            len(selected_batch_indices)
            if selected_batch_indices is not None
            else available_batch_count,
        )
        for batch_index, raw_inputs in enumerate(dataloader, start=1):
            batch_count = batch_index
            if selected_batch_indices is not None and (batch_index - 1) not in selected_batch_indices:
                continue
            processed_batch_count += 1
            self._publish_gradient_progress("gradient_forward", batch_index)
            prepared_inputs = self._prepare_inputs(raw_inputs)
            if paper_context is not None:
                record_paper_batch(paper_context, prepared_inputs)
            ntk_logits, labels = self._compute_ntk_logits(
                model=model,
                inputs=prepared_inputs,
                lora_named_params=lora_named_params,
            )
            task_loss = self._compute_task_loss(logits=ntk_logits, labels=labels)
            if getattr(self, "ntk_paper_objective", False):
                total_loss = task_loss  # Upload unpenalized empirical-risk gradients.
            else:
                regularization_loss = self._compute_regularization_loss(
                    lora_named_params=lora_named_params, device=task_loss.device
                )
                total_loss = task_loss + regularization_loss
            self._publish_gradient_progress("gradient_backward", batch_index)
            grads = torch.autograd.grad(
                total_loss,
                list(lora_named_params.values()),
                retain_graph=False,
                allow_unused=True,
            )
            batch_weight = self._get_batch_weight(
                prepared_inputs=prepared_inputs, labels=labels
            )
            total_weight += batch_weight
            for (name, param), grad in zip(lora_named_params.items(), grads):
                if grad is None:
                    grad = torch.zeros_like(param)
                grad_to_add = grad.detach()
                if grad_to_add.device != accumulated[name].device or grad_to_add.dtype != torch.float32:
                    grad_to_add = grad_to_add.to(
                        device=accumulated[name].device, dtype=torch.float32
                    )
                accumulated[name].add_(grad_to_add * batch_weight)

            self._publish_gradient_progress("gradient_batch_complete", batch_index)
            if progress_log_every > 0 and (batch_index == 1 or batch_index % progress_log_every == 0):
                log_warning(
                    "FedNTK-LoRA gradient-only pass progress: batch=%s weight=%.0f",
                    batch_index,
                    total_weight,
                )

        if paper_context is not None:
            finish_paper_gradient(self, paper_context, lora_named_params, total_weight)
            self._paper_batch_replay.seal(self._paper_gradient_provenance)
        if total_weight > 0:
            accumulated = {
                name: grad / total_weight for name, grad in accumulated.items()
            }
        if self.ntk_gradient_transport_dtype in {"float64", "fp64", "double"}:
            gradients_cpu = {
                name: grad.to(device="cpu", dtype=torch.float64)
                for name, grad in accumulated.items()
            }
        else:
            gradients_cpu = {
                name: grad.to(device="cpu", dtype=torch.float32)
                for name, grad in accumulated.items()
            }
        self.latest_lora_gradients = self._clip_gradient_dict(gradients_cpu)
        self._last_gradient_batch_count = processed_batch_count
        self._publish_gradient_progress("gradient_complete", batch_count)
        log_warning(
            "FedNTK-LoRA gradient-only pass complete: batches=%s processed=%s "
            "weight=%.0f gradients=%s",
            batch_count,
            processed_batch_count,
            total_weight,
            len(self.latest_lora_gradients),
        )
        return self.latest_lora_gradients


class FedNTKLoRAWorker(SFTTrainerWorker):
    _ntk_paper_objective: bool = False
    _ntk_paper_memory_backend: str = "whole_model"
    _ntk_lambda_a: float = 0.0
    _ntk_lambda_b: float = 0.0
    _ntk_hard_threshold: float = 0.0
    _ntk_hard_threshold_a: float | None = None
    _ntk_hard_threshold_b: float | None = None
    _ntk_max_layer_sparsity: float = 0.70
    _ntk_max_lora_b_sparsity: float = 0.20
    _ntk_min_layer_nonzero: int = 2048
    _ntk_apply_worker_hard_threshold: bool = False
    _ntk_linearization_eps: float = 0.05
    _ntk_correction_clip_value: float = 20.0
    _ntk_sent_grad_max_norm: float = 50.0
    _ntk_gradient_transport_dtype: str = "float32"
    _ntk_capture_local_gradients: bool = False
    _ntk_leader_init_use_standard_loss: bool = True
    _ntk_gradient_only_surrogate: bool = False
    _enable_leader_init: bool = True
    _leader_worker_id: int = 0
    _leader_site_name: str | None = None
    _ntk_reference_source: str = "leader_init"
    _reference_lora_state: TensorDict | None = None
    _leader_init_reference_lora_state: TensorDict | None = None
    _awaiting_round_result: bool = False
    _dataset_sample_count: float | None = None

    @staticmethod
    def _normalize_reference_source(source: Any) -> str:
        mode = str(source).strip().lower()
        if mode in {"leader", "leader_init"}:
            return "leader_init"
        if mode in {"global", "fedavg"}:
            return "global"
        return "leader_init"

    def _before_training(self) -> None:
        configure_paper_worker(self)
        self._leader_init_reference_lora_state = None
        self._reference_lora_state = None
        self._awaiting_round_result = False
        self._dataset_sample_count = None
        candidates = []
        try:
            candidates.append(self.config.model_config.model_kwargs)
        except Exception:
            pass
        try:
            candidates.append(self.trainer.mutable_model_config.model_kwargs)
        except Exception:
            pass
        for kwargs in candidates:
            if not isinstance(kwargs, Mapping):
                continue
            if "ntk_lambda_a" in kwargs:
                self._ntk_lambda_a = float(kwargs["ntk_lambda_a"])
                try:
                    kwargs.pop("ntk_lambda_a")
                except Exception:
                    pass
            if "ntk_lambda_b" in kwargs:
                self._ntk_lambda_b = float(kwargs["ntk_lambda_b"])
                try:
                    kwargs.pop("ntk_lambda_b")
                except Exception:
                    pass
            if "ntk_hard_threshold" in kwargs:
                self._ntk_hard_threshold = float(kwargs["ntk_hard_threshold"])
                try:
                    kwargs.pop("ntk_hard_threshold")
                except Exception:
                    pass
            if "ntk_hard_threshold_a" in kwargs:
                self._ntk_hard_threshold_a = float(kwargs["ntk_hard_threshold_a"])
                try:
                    kwargs.pop("ntk_hard_threshold_a")
                except Exception:
                    pass
            if "ntk_hard_threshold_b" in kwargs:
                self._ntk_hard_threshold_b = float(kwargs["ntk_hard_threshold_b"])
                try:
                    kwargs.pop("ntk_hard_threshold_b")
                except Exception:
                    pass
            if "ntk_max_layer_sparsity" in kwargs:
                self._ntk_max_layer_sparsity = float(kwargs["ntk_max_layer_sparsity"])
                try:
                    kwargs.pop("ntk_max_layer_sparsity")
                except Exception:
                    pass
            if "ntk_max_lora_b_sparsity" in kwargs:
                self._ntk_max_lora_b_sparsity = float(
                    kwargs["ntk_max_lora_b_sparsity"]
                )
                try:
                    kwargs.pop("ntk_max_lora_b_sparsity")
                except Exception:
                    pass
            if "ntk_min_layer_nonzero" in kwargs:
                self._ntk_min_layer_nonzero = int(kwargs["ntk_min_layer_nonzero"])
                try:
                    kwargs.pop("ntk_min_layer_nonzero")
                except Exception:
                    pass
            if "ntk_apply_worker_hard_threshold" in kwargs:
                self._ntk_apply_worker_hard_threshold = _to_bool(
                    kwargs["ntk_apply_worker_hard_threshold"]
                )
                try:
                    kwargs.pop("ntk_apply_worker_hard_threshold")
                except Exception:
                    pass
            if "ntk_linearization_eps" in kwargs:
                self._ntk_linearization_eps = float(kwargs["ntk_linearization_eps"])
                try:
                    kwargs.pop("ntk_linearization_eps")
                except Exception:
                    pass
            if "ntk_correction_clip_value" in kwargs:
                self._ntk_correction_clip_value = float(
                    kwargs["ntk_correction_clip_value"]
                )
                try:
                    kwargs.pop("ntk_correction_clip_value")
                except Exception:
                    pass
            if "ntk_sent_grad_max_norm" in kwargs:
                self._ntk_sent_grad_max_norm = float(kwargs["ntk_sent_grad_max_norm"])
                try:
                    kwargs.pop("ntk_sent_grad_max_norm")
                except Exception:
                    pass
            if "ntk_enable_leader_init" in kwargs:
                self._enable_leader_init = _to_bool(kwargs["ntk_enable_leader_init"])
                try:
                    kwargs.pop("ntk_enable_leader_init")
                except Exception:
                    pass
            if "ntk_gradient_only_surrogate" in kwargs:
                self._ntk_gradient_only_surrogate = _to_bool(
                    kwargs["ntk_gradient_only_surrogate"]
                )
                try:
                    kwargs.pop("ntk_gradient_only_surrogate")
                except Exception:
                    pass
            if "ntk_leader_worker_id" in kwargs:
                self._leader_worker_id = int(kwargs["ntk_leader_worker_id"])
                try:
                    kwargs.pop("ntk_leader_worker_id")
                except Exception:
                    pass
            if "ntk_leader_site_name" in kwargs:
                value = str(kwargs["ntk_leader_site_name"]).strip()
                self._leader_site_name = value if value else None
                try:
                    kwargs.pop("ntk_leader_site_name")
                except Exception:
                    pass
            if "ntk_reference_source" in kwargs:
                self._ntk_reference_source = self._normalize_reference_source(
                    kwargs["ntk_reference_source"]
                )
                try:
                    kwargs.pop("ntk_reference_source")
                except Exception:
                    pass

        try:
            algo_kwargs = self.config.algorithm_kwargs
            if isinstance(algo_kwargs, Mapping):
                if "ntk_lambda_a" in algo_kwargs:
                    self._ntk_lambda_a = float(algo_kwargs["ntk_lambda_a"])
                if "ntk_lambda_b" in algo_kwargs:
                    self._ntk_lambda_b = float(algo_kwargs["ntk_lambda_b"])
                if "ntk_hard_threshold" in algo_kwargs:
                    self._ntk_hard_threshold = float(
                        algo_kwargs["ntk_hard_threshold"]
                    )
                if "ntk_hard_threshold_a" in algo_kwargs:
                    self._ntk_hard_threshold_a = float(
                        algo_kwargs["ntk_hard_threshold_a"]
                    )
                if "ntk_hard_threshold_b" in algo_kwargs:
                    self._ntk_hard_threshold_b = float(
                        algo_kwargs["ntk_hard_threshold_b"]
                    )
                if "ntk_max_layer_sparsity" in algo_kwargs:
                    self._ntk_max_layer_sparsity = float(
                        algo_kwargs["ntk_max_layer_sparsity"]
                    )
                if "ntk_max_lora_b_sparsity" in algo_kwargs:
                    self._ntk_max_lora_b_sparsity = float(
                        algo_kwargs["ntk_max_lora_b_sparsity"]
                    )
                if "ntk_min_layer_nonzero" in algo_kwargs:
                    self._ntk_min_layer_nonzero = int(
                        algo_kwargs["ntk_min_layer_nonzero"]
                    )
                if "ntk_apply_worker_hard_threshold" in algo_kwargs:
                    self._ntk_apply_worker_hard_threshold = _to_bool(
                        algo_kwargs["ntk_apply_worker_hard_threshold"]
                    )
                if "ntk_linearization_eps" in algo_kwargs:
                    self._ntk_linearization_eps = float(
                        algo_kwargs["ntk_linearization_eps"]
                    )
                if "ntk_correction_clip_value" in algo_kwargs:
                    self._ntk_correction_clip_value = float(
                        algo_kwargs["ntk_correction_clip_value"]
                    )
                if "ntk_sent_grad_max_norm" in algo_kwargs:
                    self._ntk_sent_grad_max_norm = float(
                        algo_kwargs["ntk_sent_grad_max_norm"]
                    )
                if "ntk_gradient_transport_dtype" in algo_kwargs:
                    self._ntk_gradient_transport_dtype = str(
                        algo_kwargs["ntk_gradient_transport_dtype"]
                    ).strip().lower()
                if "ntk_capture_local_gradients" in algo_kwargs:
                    self._ntk_capture_local_gradients = _to_bool(
                        algo_kwargs["ntk_capture_local_gradients"]
                    )
                if "ntk_leader_init_use_standard_loss" in algo_kwargs:
                    self._ntk_leader_init_use_standard_loss = _to_bool(
                        algo_kwargs["ntk_leader_init_use_standard_loss"]
                    )
                if "ntk_enable_leader_init" in algo_kwargs:
                    self._enable_leader_init = _to_bool(
                        algo_kwargs["ntk_enable_leader_init"]
                    )
                if "ntk_gradient_only_surrogate" in algo_kwargs:
                    self._ntk_gradient_only_surrogate = _to_bool(
                        algo_kwargs["ntk_gradient_only_surrogate"]
                    )
                if "ntk_leader_worker_id" in algo_kwargs:
                    self._leader_worker_id = int(algo_kwargs["ntk_leader_worker_id"])
                if "ntk_leader_site_name" in algo_kwargs:
                    value = str(algo_kwargs["ntk_leader_site_name"]).strip()
                    self._leader_site_name = value if value else None
                if "ntk_reference_source" in algo_kwargs:
                    self._ntk_reference_source = self._normalize_reference_source(
                        algo_kwargs["ntk_reference_source"]
                    )
        except Exception:
            pass
        if self._ntk_hard_threshold_a is None:
            self._ntk_hard_threshold_a = self._ntk_hard_threshold
        if self._ntk_hard_threshold_b is None:
            self._ntk_hard_threshold_b = self._ntk_hard_threshold
        self._leader_worker_id = self._resolve_leader_worker_id(
            configured_leader_id=self._leader_worker_id,
            leader_site_name=self._leader_site_name,
        )
        log_warning("FedNTK-LoRA leader worker id: %s", self._leader_worker_id)
        log_warning(
            "FedNTK-LoRA reference source mode: %s", self._ntk_reference_source
        )
        super()._before_training()

    def _resolve_leader_worker_id(
        self, configured_leader_id: int, leader_site_name: str | None
    ) -> int:
        if not leader_site_name:
            return configured_leader_id
        try:
            dataset_kwargs = self.config.dc_config.dataset_kwargs
            if isinstance(dataset_kwargs, Mapping):
                train_files = dataset_kwargs.get("train_files", None)
                if isinstance(train_files, (list, tuple)):
                    normalized_target = leader_site_name.strip().lower()
                    for idx, file_name in enumerate(train_files):
                        stem = Path(str(file_name)).stem.lower()
                        if normalized_target in stem:
                            return idx
        except Exception:
            pass
        return configured_leader_id

    def get_sft_trainer_cls(self) -> type[SFTTrainer]:
        return FedNTKLoRATrainer

    def get_sft_trainer_kwargs(self, executor: Executor) -> dict:
        return {
            "ntk_paper_objective": self._ntk_paper_objective,
            "ntk_paper_memory_backend": self._ntk_paper_memory_backend,
            "ntk_lambda_a": self._ntk_lambda_a,
            "ntk_lambda_b": self._ntk_lambda_b,
            "ntk_hard_threshold": self._ntk_hard_threshold,
            "ntk_hard_threshold_a": (
                self._ntk_hard_threshold
                if self._ntk_hard_threshold_a is None
                else self._ntk_hard_threshold_a
            ),
            "ntk_hard_threshold_b": (
                self._ntk_hard_threshold
                if self._ntk_hard_threshold_b is None
                else self._ntk_hard_threshold_b
            ),
            "ntk_max_layer_sparsity": self._ntk_max_layer_sparsity,
            "ntk_max_lora_b_sparsity": self._ntk_max_lora_b_sparsity,
            "ntk_min_layer_nonzero": self._ntk_min_layer_nonzero,
            "ntk_linearization_eps": self._ntk_linearization_eps,
            "ntk_correction_clip_value": self._ntk_correction_clip_value,
            "ntk_sent_grad_max_norm": self._ntk_sent_grad_max_norm,
            "ntk_gradient_transport_dtype": self._ntk_gradient_transport_dtype,
            "ntk_capture_local_gradients": self._ntk_capture_local_gradients,
            "ntk_leader_init_use_standard_loss": self._ntk_leader_init_use_standard_loss,
        }

    def _apply_hard_threshold_to_trainer(self, sft_trainer: SFTTrainer) -> None:
        if not self._ntk_apply_worker_hard_threshold:
            return
        threshold_a = (
            self._ntk_hard_threshold
            if self._ntk_hard_threshold_a is None
            else self._ntk_hard_threshold_a
        )
        threshold_b = (
            self._ntk_hard_threshold
            if self._ntk_hard_threshold_b is None
            else self._ntk_hard_threshold_b
        )
        if threshold_a <= 0 and threshold_b <= 0:
            return
        if not hasattr(sft_trainer, "apply_hard_threshold_to_lora"):
            return
        try:
            stats = sft_trainer.apply_hard_threshold_to_lora(sft_trainer.model)
        except Exception as e:
            log_warning("FedNTK-LoRA hard-threshold pruning failed: %s", e)
            return
        pruned_nonzero = int(stats.get("pruned_nonzero", 0))
        if pruned_nonzero > 0:
            log_warning(
                "FedNTK-LoRA worker hard-threshold pruned %s LoRA entries "
                "(threshold_a=%s, threshold_b=%s, capped_layers=%s)",
                pruned_nonzero,
                threshold_a,
                threshold_b,
                int(stats.get("capped_layers", 0)),
            )

    def _get_lora_state(self, state: TensorDict) -> TensorDict:
        return {
            k: v
            for k, v in state.items()
            if "lora_A" in str(k) or "lora_B" in str(k)
        }

    def _get_parameters(self) -> TensorDict:
        state = super()._get_parameters()
        lora_state = self._get_lora_state(state)
        assert lora_state
        return lora_state

    def _load_adaptor(self, adaptor_parameter: TensorDict) -> None:
        lora_state, _ = canonicalize_lora_state(self._get_lora_state(adaptor_parameter))
        if not lora_state:
            super()._load_adaptor(adaptor_parameter)
            return
        log_debug("FedNTK-LoRA receive layers: %s", list(lora_state.keys()))

        if (
            self._awaiting_round_result
            and self._is_leader_init_round()
            and self._leader_init_reference_lora_state is None
        ):
            self._leader_init_reference_lora_state = tensor_clone(lora_state)
            log_warning(
                "FedNTK-LoRA captured persistent leader-init LoRA reference (%s layers)",
                len(self._leader_init_reference_lora_state),
            )

        if (
            self._ntk_reference_source == "leader_init"
            and self._leader_init_reference_lora_state is not None
        ):
            reference_state = self._leader_init_reference_lora_state
        else:
            reference_state = lora_state
        self._reference_lora_state = tensor_clone(reference_state)
        super()._load_adaptor(lora_state)
        if self._sft_trainer is not None:
            sft_trainer = self.get_sft_trainer()
            if hasattr(sft_trainer, "set_ntk_reference_state"):
                sft_trainer.set_ntk_reference_state(self._reference_lora_state)
        if self._awaiting_round_result:
            self._awaiting_round_result = False

    def _is_leader_init_round(self) -> bool:
        return self._enable_leader_init and self.round_index == 1

    def _should_skip_local_training(self) -> bool:
        from src.fedex_paper_exchange import parallel_local   # FEDEX_FIX_PARALLEL_LOCAL (opt-in): every site trains
        return (self._is_leader_init_round() and self.worker_id != self._leader_worker_id
                and not parallel_local())

    def _parameter_transport_mode(self) -> str:
        """Return the adapter payload mode for the current worker phase.

        The external simulator completes an incomplete ``ParameterMessage``
        from its cached broadcast parameter before the server algorithm sees
        it. This lets gradient-only rounds omit the redundant adapter upload
        while preserving the existing server update and broadcast protocol.
        """
        if not self._ntk_gradient_only_surrogate:
            return "full_lora"
        if self._is_leader_init_round():
            from src.fedex_paper_exchange import parallel_local   # FEDEX_FIX_PARALLEL_LOCAL (opt-in): every site uploads
            if self.worker_id == self._leader_worker_id or parallel_local():
                return "leader_init_full"
            return "leader_init_empty"
        return "gradient_only"

    def _get_sent_data(self):
        sent_data = super()._get_sent_data()
        phase = (
            "leader_init" if self._is_leader_init_round() else "federated_round"
        )
        sent_data.other_data["ntk_phase"] = phase
        transport_mode = self._parameter_transport_mode()
        sent_data.other_data["ntk_parameter_transport"] = transport_mode
        sent_data.other_data[
            "ntk_gradient_only_surrogate"
        ] = self._ntk_gradient_only_surrogate
        if transport_mode in {"leader_init_empty", "gradient_only"}:
            sent_data.parameter = {}
        if transport_mode == "leader_init_empty":
            # The inherited message builder may compute its own aggregation
            # weight, so enforce the leader-only initialization contract here.
            sent_data.aggregation_weight = 0.0
        if self._ntk_paper_objective and transport_mode == "leader_init_full":
            # The inherited builder promotes parameters to float64. Balance in
            # the actual adapter storage precision so every worker can load
            # the identical common point without a lossy dtype conversion.
            sent_data.parameter = {
                name: value.detach().to(device="cpu").clone()
                for name, value in self._get_parameters().items()
            }
        if self._sft_trainer is not None and hasattr(
            self._sft_trainer, "latest_lora_gradients"
        ):
            gradients = self._sft_trainer.latest_lora_gradients
            if isinstance(gradients, dict) and gradients:
                transport_dtype = torch.float64
                if self._ntk_gradient_transport_dtype not in {
                    "float64",
                    "fp64",
                    "double",
                }:
                    transport_dtype = torch.float32
                sent_data.other_data["lora_gradients"] = {
                    name: tensor.detach().to(device="cpu", dtype=transport_dtype)
                    for name, tensor in gradients.items()
                    if torch.is_tensor(tensor)
                }
        if self._sft_trainer is not None and hasattr(
            self._sft_trainer, "get_ntk_diagnostics"
        ):
            sent_data.other_data.update(self._sft_trainer.get_ntk_diagnostics())
        if self._ntk_paper_objective:
            attach_paper_message(self, sent_data)
        return sent_data

    def get_aggregation_weight(self) -> float:
        from src.fedex_paper_exchange import parallel_local   # FEDEX_FIX_PARALLEL_LOCAL (opt-in): sites report counts
        if self._is_leader_init_round() and self.worker_id != self._leader_worker_id and not parallel_local():
            return 0.0
        if self._dataset_sample_count is None:
            try:
                sft_trainer = self.get_sft_trainer(self.trainer)
                train_dataset = getattr(sft_trainer, "train_dataset", None)
                if train_dataset is not None:
                    self._dataset_sample_count = float(len(train_dataset))
            except Exception:
                self._dataset_sample_count = None
        if self._dataset_sample_count is not None and self._dataset_sample_count > 0:
            return self._dataset_sample_count
        return super().get_aggregation_weight()

    def _train(self, first_training: bool) -> None:
        if self._ntk_paper_objective and self.round_index not in (1, 2):
            raise ValueError("paper mode permits only initialization and one gradient exchange")
        if self._ntk_paper_objective:
            from src.fedex_paper_rng import prepare_paper_trainer
            sft_trainer = prepare_paper_trainer(self, first_training=first_training)
        else:
            if first_training:
                self.trainer._prepare_execution()
            sft_trainer = self.get_sft_trainer(self.trainer)
        if self._pending_adaptor_parameter:
            load_perf_model_state_dict(
                model=sft_trainer.model_wrapped,
                state_dict=self._pending_adaptor_parameter,
                device=self.trainer.device,
            )
            self._pending_adaptor_parameter = None
            log_warning("FedNTK-LoRA worker %s loaded cached server broadcast for round %s",
                        self.worker_id, self.round_index)
        sft_trainer._ntk_worker_id = self.worker_id
        if self._ntk_paper_objective and not self._is_leader_init_round():
            if not self._reference_lora_state:
                raise ValueError("paper gradient phase requires a received balanced broadcast")
            from src.fedex_paper_exchange import factor_point_digest
            sft_trainer._expected_paper_broadcast_sha256 = factor_point_digest(self._reference_lora_state)
            sft_trainer._expected_paper_record_count = len(sft_trainer.train_dataset)
        if hasattr(sft_trainer, "set_ntk_reference_state"):
            sft_trainer.set_ntk_reference_state(self._reference_lora_state)
        if hasattr(sft_trainer, "set_ntk_standard_loss_mode"):
            sft_trainer.set_ntk_standard_loss_mode(self._is_leader_init_round())
        if self._should_skip_local_training():
            log_warning(
                "FedNTK-LoRA leader initialization: worker %s skips round %s training",
                self.worker_id,
                self.round_index,
            )
        elif self._is_leader_init_round():
            if self._ntk_paper_objective:
                from src.fedex_paper_rng import train_paper_leader
                train_paper_leader(self, sft_trainer)
            else:
                sft_trainer.train()
        else:
            if hasattr(sft_trainer, "compute_site_gradient_at_broadcast"):
                sft_trainer.compute_site_gradient_at_broadcast()
            else:
                raise RuntimeError(
                    "FedNTK-LoRA trainer does not implement compute_site_gradient_at_broadcast"
                )
        if not self._ntk_paper_objective:
            self._apply_hard_threshold_to_trainer(sft_trainer)
        paper_replay = (getattr(sft_trainer, "_paper_batch_replay", None)
                        if self._ntk_paper_objective and self.round_index == 2 else None)
        sent_data = self._get_sent_data()
        self._paper_leader_replay = paper_replay
        self.clear_sft_trainer()
        self._awaiting_round_result = True
        try:
            self._aggregation(sent_data=sent_data)
        finally:
            self._awaiting_round_result = False
            self._paper_leader_replay = None

    def _load_result_from_server(self, result) -> None:
        if not self._ntk_paper_objective or self.round_index != 2:
            return super()._load_result_from_server(result)
        from src.fedex_paper_caller import complete_paper_received_result
        try:
            super()._load_result_from_server(result)
        except StopExecutingException:
            # Terminal receive loads the point, then raises a normal stop signal.
            # Finish the prescribed local correction before preserving that signal.
            complete_paper_received_result(self, result)
            raise
        else:
            complete_paper_received_result(self, result)

    def _after_training(self) -> None:
        if self._sft_trainer is not None and hasattr(
            self._sft_trainer, "latest_lora_gradients"
        ):
            gradient_number = len(self._sft_trainer.latest_lora_gradients)
            log_warning("FedNTK-LoRA latest_lora_gradients: %s", gradient_number)
        super()._after_training()
