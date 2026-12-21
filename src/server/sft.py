from __future__ import annotations
from typing import Any
from collections.abc import Mapping
from ..command.sft_validation import prepare_sft_validation_dataset

import torch
try:
    import cyy_huggingface_toolbox
except ImportError:
    cyy_huggingface_toolbox = None
HuggingFaceModelEvaluatorForFinetune = getattr(cyy_huggingface_toolbox, "HuggingFaceModelEvaluatorForFinetune", object) if cyy_huggingface_toolbox is not None else object
try:
    from cyy_naive_lib.log import log_debug, log_info, log_warning
except ImportError:
    def log_debug(*args, **kwargs): pass
    def log_info(*args, **kwargs): print(*args, **kwargs)
    def log_warning(*args, **kwargs): print(*args, **kwargs)
from cyy_torch_toolbox import Inferencer, MachineLearningPhase, TensorDict
from peft import PeftModel

from ..algorithm import AggregationByLossAlgorithm
from ..sft import (
    SFTTrainerMinxin,
    get_perf_or_peft_model_state_dict,
    load_perf_model_state_dict,
)
from .common import LLMTextServer

__all__ = ["SFTServer"]


class SFTServer(LLMTextServer, SFTTrainerMinxin):
    cached_validator: None | Inferencer = None

    def _disable_server_metrics(self):
        kwargs = self.config.algorithm_kwargs
        if not isinstance(kwargs, Mapping):
            return False
        value = kwargs.get("disable_server_metrics", False)
        return value is True or str(value).strip().lower() in {"1", "true", "yes", "on"}

    def _before_start(self):
        if self._disable_server_metrics():
            self._compute_stat = False
            self._need_init_performance = False
        super()._before_start()

    def record_performance_statistics(self, message):
        if self._disable_server_metrics():
            log_info("Server-side token metrics disabled; relation metrics use the dedicated evaluator")
            return
        super().record_performance_statistics(message)

    def get_validator(self, for_evaluation: bool = False) -> Inferencer:
        if self.cached_validator is None:
            self.cached_validator = super().get_tester(
                phase=MachineLearningPhase.Validation, for_evaluation=for_evaluation
            )
        return self.cached_validator

    def _get_init_model(self) -> TensorDict:
        if isinstance(self.algorithm, AggregationByLossAlgorithm):
            self.algorithm.loss_fun = self.get_validation_loss
        resume_path = self.config.algorithm_kwargs.get("resume_lora_adapter_path")
        if resume_path:
            from pathlib import Path
            from safetensors.torch import load_file
            from src.command.lora_state_utils import canonicalize_lora_state
            tester = self.get_tester()
            expected, _ = canonicalize_lora_state(get_perf_or_peft_model_state_dict(tester.model_evaluator.model))
            resumed, _ = canonicalize_lora_state(load_file(str(Path(resume_path)/"adapter_model.safetensors")))
            if set(resumed) != set(expected) or any(
                resumed[k].shape != expected[k].shape or not torch.isfinite(resumed[k]).all()
                for k in expected
            ):
                raise ValueError("resume adapter coverage/shape/finite-value mismatch")
            log_warning("Resuming baseline from %s validated LoRA tensors", len(resumed))
            return resumed
        init_global_model_path = self.config.algorithm_kwargs.get(
            "global_model_path", None
        )
        tester = self.get_tester()
        evaluator = tester.model_evaluator
        assert isinstance(evaluator, HuggingFaceModelEvaluatorForFinetune)
        if init_global_model_path is None:
            return get_perf_or_peft_model_state_dict(evaluator.model)

        finetuned_model = PeftModel.from_pretrained(
            model=evaluator.underlying_model, model_id=init_global_model_path
        )
        param = get_perf_or_peft_model_state_dict(finetuned_model)

        self.load_parameter(
            tester=tester,
            parameter=param,
        )
        return self.sft_get_perf_model_state_dict()

    def get_validation_loss(self, worker_data):
        validator = self.get_validator()
        self.load_parameter(validator, worker_data.parameter)
        loss = self._get_metric(validator)["eval_loss"]
        log_info("validation loss is %s", loss)
        return loss

    def load_parameter(self, tester: Inferencer, parameter: TensorDict) -> None:
        sft_trainer = self.get_sft_trainer(tester)
        log_debug("load parameter to device %s", tester.device)
        load_perf_model_state_dict(sft_trainer.model, parameter, device=tester.device)

    def _get_metric(self, tester: Inferencer) -> Any:
        with torch.inference_mode():
            dataset = prepare_sft_validation_dataset(
                self.sft_trainer, self.get_sft_trainer_dataset(executor=tester)
            )
            metrics = self.sft_trainer.evaluate(eval_dataset=dataset)
            log_warning("metric is %s", metrics)
            return metrics

    def _server_exit(self) -> None:
        if self._sft_trainer is None:
            log_info("No resident server trainer; aggregate adapter is saved by the checkpoint path")
            return
        sft_trainer = self.get_sft_trainer()
        sft_trainer.save_model()
