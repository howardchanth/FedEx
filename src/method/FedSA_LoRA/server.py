from collections.abc import Mapping

from cyy_naive_lib.log import log_warning

from ..method_forward import (
    SFTServer,
)


class FedSALoRAServer(SFTServer):
    _logged_metric_skip: bool = False

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._final_adapter_worker_ids: set[int] = set()
        self._receiving_final_adapters = False

    @staticmethod
    def _to_bool(value) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y", "on"}
        return bool(value)

    def _disable_server_metrics(self) -> bool:
        kwargs = self.config.algorithm_kwargs
        if not isinstance(kwargs, Mapping):
            return True
        return self._to_bool(kwargs.get("disable_server_metrics", True))

    def _before_start(self) -> None:
        if self._disable_server_metrics():
            self._compute_stat = False
            self._need_init_performance = False
        super()._before_start()

    def record_performance_statistics(self, message) -> None:
        if self._disable_server_metrics():
            if not self._logged_metric_skip:
                log_warning(
                    "FedSA-LoRA: skip server-side SFT metric evaluation; "
                    "use interim/final NER evaluation artifacts instead"
                )
                self._logged_metric_skip = True
            return
        super().record_performance_statistics(message)

    def _stopped(self) -> bool:
        if (
            self._receiving_final_adapters
            and self._stop
            and len(self._final_adapter_worker_ids) < self.worker_number
        ):
            return False
        return self._stop

    def _process_worker_data(self, worker_id, data) -> None:
        if getattr(data, "end_training", False):
            self._receiving_final_adapters = True
            self._final_adapter_worker_ids.add(worker_id)
        super()._process_worker_data(worker_id=worker_id, data=data)

    def _server_exit(self) -> None:
        log_warning("Store final session")
        if self._disable_server_metrics() and getattr(self, "_sft_trainer", None) is None:
            log_warning(
                "FedSA-LoRA: skip generic SFT server-exit save because the "
                "server has no resident SFT trainer; final aggregated LoRA "
                "state is saved in the session and evaluated during postprocess"
            )
            return
        super()._server_exit()
