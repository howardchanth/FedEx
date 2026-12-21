from collections.abc import Mapping

from cyy_naive_lib.log import log_warning

from ..method_forward import SFTServer


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


class FedNTKLoRAServer(SFTServer):
    _logged_metric_skip: bool = False

    def _disable_server_metrics(self) -> bool:
        kwargs = self.config.algorithm_kwargs
        if not isinstance(kwargs, Mapping):
            return True
        return _to_bool(kwargs.get("ntk_disable_server_metrics", True))

    def _before_start(self) -> None:
        if self._disable_server_metrics():
            self._compute_stat = False
            self._need_init_performance = False
        super()._before_start()

    def record_performance_statistics(self, message) -> None:
        if self._disable_server_metrics():
            if not self._logged_metric_skip:
                log_warning(
                    "FedNTK-LoRA: skip server-side SFT metric evaluation; "
                    "use interim/final NER evaluation artifacts instead"
                )
                self._logged_metric_skip = True
            return
        super().record_performance_statistics(message)

    def _server_exit(self) -> None:
        log_warning("Store final session for FedNTK-LoRA")
        if self._disable_server_metrics() and getattr(self, "_sft_trainer", None) is None:
            log_warning(
                "FedNTK-LoRA: skip generic SFT server-exit save because the "
                "server has no resident SFT trainer; final aggregated LoRA "
                "state is saved in aggregated_model and exported during "
                "postprocess evaluation"
            )
            return
        super()._server_exit()
