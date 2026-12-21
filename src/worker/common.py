from __future__ import annotations
try:
    import cyy_huggingface_toolbox
except ImportError:
    cyy_huggingface_toolbox = None
HuggingFaceModelEvaluatorForFinetune = getattr(cyy_huggingface_toolbox, "HuggingFaceModelEvaluatorForFinetune", object) if cyy_huggingface_toolbox is not None else object
from cyy_torch_toolbox import (
    ClassificationDatasetCollection,
    TensorDict,
    TextDatasetCollection,
)
from distributed_learning_simulation import AggregationWorker

from ..datapipeline_mixin import DatapipelineMixin

__all__ = ["FinetuneAdaptorWorker", "LLMTextWorker"]


class LLMTextWorker(AggregationWorker, DatapipelineMixin):
    def _before_training(self) -> None:
        self._send_parameter_diff: bool = False
        super()._before_training()
        self.set_prompt(self.dataset_collection, for_evaluation=False)

    @property
    def dataset_collection(self) -> TextDatasetCollection:
        assert isinstance(
            self.trainer.dataset_collection,
            (TextDatasetCollection, ClassificationDatasetCollection),
        )
        return self.trainer.dataset_collection


class FinetuneAdaptorWorker(LLMTextWorker):
    def _before_training(self) -> None:
        super()._before_training()
        self._model_loading_fun = self._load_adaptor

    @property
    def model_evaluator(self) -> HuggingFaceModelEvaluatorForFinetune:
        model_evaluator = self.trainer.model_evaluator
        assert isinstance(model_evaluator, HuggingFaceModelEvaluatorForFinetune)
        return model_evaluator

    def _get_parameters(self) -> TensorDict:
        getter = getattr(self.model_evaluator, "get_perf_model_state_dict", None)
        if callable(getter):
            return getter(self.trainer.model)
        getter = getattr(self.model_evaluator, "get_peft_model_state_dict", None)
        if callable(getter):
            return getter(self.trainer.model)
        return self.trainer.model.state_dict()

    def _load_adaptor(self, adaptor_parameter: TensorDict) -> None:
        self.model_evaluator.load_perf_model_state_dict(
            adaptor_parameter, device=self.trainer.device
        )
