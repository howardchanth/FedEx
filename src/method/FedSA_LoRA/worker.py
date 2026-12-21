from __future__ import annotations
import os
import torch
try:
    from cyy_naive_lib.log import log_debug, log_warning
except ImportError:
    def log_debug(*args, **kwargs): pass
    def log_warning(*args, **kwargs): print(*args, **kwargs)
try:
    from cyy_torch_toolbox import Executor, TensorDict
    try:
        from cyy_preprocessing_pipeline import tensor_clone
    except ImportError:
        from cyy_torch_toolbox import tensor_clone
except ImportError:
    class Executor: pass
    class TensorDict(dict): pass
    def tensor_clone(x): return x
from trl import SFTTrainer
from ...command.lora_state_utils import canonicalize_lora_state, merge_shared_lora_a

from ..method_forward import (
    SFTTrainerWorker,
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


class FedSALoRATrainer(SFTTrainer):
    def __init__(self, *args, **kwargs):
        self.lora_lambda1 = kwargs.pop("lora_lambda1", 0.01)
        self.lora_lambda2 = kwargs.pop("lora_lambda2", 0.01)
        self.lora_regularization_normalize = kwargs.pop(
            "lora_regularization_normalize", True
        )
        self._cached_lora_model_id: int | None = None
        self._cached_lora_a_params: list[torch.nn.Parameter] = []
        self._cached_lora_b_params: list[torch.nn.Parameter] = []
        self.fedsa_safe_scalar_metrics = _to_bool(kwargs.pop(
            "fedsa_safe_scalar_metrics", os.environ.get("FEDSA_SAFE_SCALAR_METRICS", "0")
        ))
        super().__init__(*args, **kwargs)
        if self.fedsa_safe_scalar_metrics:
            from ...fedsa_scalar_metrics import install_scalar_metric_guard
            install_scalar_metric_guard(self.accelerator)
            log_warning(
                "FedSA detached scalar diagnostic safeguard enabled; loss unchanged"
            )

    def _refresh_lora_param_cache(self, model: torch.nn.Module) -> None:
        model_id = id(model)
        if self._cached_lora_model_id == model_id:
            return
        lora_a_params: list[torch.nn.Parameter] = []
        lora_b_params: list[torch.nn.Parameter] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if "lora_A" in name:
                lora_a_params.append(param)
            elif "lora_B" in name:
                lora_b_params.append(param)
        self._cached_lora_model_id = model_id
        self._cached_lora_a_params = lora_a_params
        self._cached_lora_b_params = lora_b_params

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        if return_outputs:
            loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        else:
            loss = super().compute_loss(model, inputs, return_outputs=False, **kwargs)

        reg_loss = torch.tensor(0.0, device=loss.device)
        l1 = self.lora_lambda1
        l2 = self.lora_lambda2

        if l1 > 0 or l2 > 0:
            self._refresh_lora_param_cache(model)
            if l2 > 0:
                lora_a_penalty = torch.tensor(0.0, device=loss.device)
                lora_a_group_count = 0
                for param in self._cached_lora_a_params:
                    # Y is (r, d_in), column-wise norm corresponds to input features.
                    norms = torch.norm(param, p=2, dim=0)
                    lora_a_penalty += norms.sum()
                    lora_a_group_count += norms.numel()
                if self.lora_regularization_normalize and lora_a_group_count > 0:
                    lora_a_penalty = lora_a_penalty / lora_a_group_count
                reg_loss += l2 * lora_a_penalty
            if l1 > 0:
                lora_b_penalty = torch.tensor(0.0, device=loss.device)
                lora_b_group_count = 0
                for param in self._cached_lora_b_params:
                    # B is (d_out, r), row-wise norm corresponds to output features.
                    norms = torch.norm(param, p=2, dim=1)
                    lora_b_penalty += norms.sum()
                    lora_b_group_count += norms.numel()
                if self.lora_regularization_normalize and lora_b_group_count > 0:
                    lora_b_penalty = lora_b_penalty / lora_b_group_count
                reg_loss += l1 * lora_b_penalty

        loss += reg_loss
        return (loss, outputs) if return_outputs else loss


class FedSALoRAWorker(SFTTrainerWorker):
    old_state: None | TensorDict = None
    _lora_lambda1: float = 0.01
    _lora_lambda2: float = 0.01
    _lora_regularization_normalize: bool = True

    def _before_training(self) -> None:
        # Keep group-lasso coefficients as trainer-only settings to avoid
        # polluting model kwargs/state handling.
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
            if not isinstance(kwargs, dict):
                continue
            if "lora_lambda1" in kwargs:
                self._lora_lambda1 = float(kwargs.pop("lora_lambda1"))
            if "lora_lambda2" in kwargs:
                self._lora_lambda2 = float(kwargs.pop("lora_lambda2"))
            for key in (
                "lora_regularization_normalize",
                "lora_normalize_regularization",
            ):
                if key in kwargs:
                    self._lora_regularization_normalize = _to_bool(kwargs.pop(key))
        try:
            algo_kwargs = self.config.algorithm_kwargs
            if isinstance(algo_kwargs, dict):
                if "lora_lambda1" in algo_kwargs:
                    self._lora_lambda1 = float(algo_kwargs["lora_lambda1"])
                if "lora_lambda2" in algo_kwargs:
                    self._lora_lambda2 = float(algo_kwargs["lora_lambda2"])
                for key in (
                    "lora_regularization_normalize",
                    "lora_normalize_regularization",
                ):
                    if key in algo_kwargs:
                        self._lora_regularization_normalize = _to_bool(
                            algo_kwargs[key]
                        )
        except Exception:
            pass
        super()._before_training()

    def get_sft_trainer_cls(self) -> type[SFTTrainer]:
        return FedSALoRATrainer

    def get_sft_trainer_kwargs(self, executor: Executor) -> dict:
        return {
            "lora_lambda1": self._lora_lambda1,
            "lora_lambda2": self._lora_lambda2,
            "lora_regularization_normalize": self._lora_regularization_normalize,
        }

    def _get_parameters(self) -> TensorDict:
        if not self._stopped():
            exported = {
                k: v for k, v in super()._get_parameters().items()
                if "lora_A" in str(k) or "lora_B" in str(k)
            }
            canonical, _ = canonicalize_lora_state(exported)
            self.old_state = tensor_clone(canonical)
            assert self.old_state is not None
            state = {k: v for k, v in self.old_state.items() if "lora_A" in k}
            assert state
            return state
        log_warning("Send full adaptor")
        assert self.old_state is not None
        return self.old_state

    def _after_training(self) -> None:
        self._in_after_training = True
        message = self._get_sent_data()
        message.end_training = True
        log_warning("Send final adaptor")
        self._aggregation(sent_data=message)
        sft_trainer = self.get_sft_trainer(self.trainer)
        sft_trainer.save_model()
        super()._after_training()

    def _load_adaptor(self, adaptor_parameter: TensorDict) -> None:
        if self.old_state is None:
            super()._load_adaptor(adaptor_parameter)
            return

        self.old_state = merge_shared_lora_a(self.old_state, adaptor_parameter)
        log_debug("FedSA canonical shared-A merge complete; local B retained")
        super()._load_adaptor(self.old_state)
