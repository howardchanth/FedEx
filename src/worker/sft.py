from __future__ import annotations
import json
import os
import sys
from typing import Any
from pathlib import Path

import torch

lib_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
sys.path.append(lib_path)

try:
    from cyy_naive_lib.log import log_info
except ImportError:
    def log_info(*args, **kwargs): print(*args, **kwargs)
from cyy_torch_toolbox import TensorDict
try:
    from distributed_learning_simulation.message import (
        Message as _DLSMessage,
        get_message_size as _dls_get_message_size,
    )
except Exception:
    _DLSMessage = None
    _dls_get_message_size = None

from ..sft import SFTTrainerMinxin, load_perf_model_state_dict
from ..command.training_failure import publish_training_progress
from .common import LLMTextWorker

__all__ = ["SFTTrainerWorker"]


class SFTTrainerWorker(LLMTextWorker, SFTTrainerMinxin):
    _sample_size: None | int = None
    _upload_bytes_total: int = 0
    _download_bytes_total: int = 0
    _round_upload_bytes: dict[int, int]
    _round_download_bytes: dict[int, int]
    _pending_adaptor_parameter: TensorDict | None = None

    @staticmethod
    def _estimate_tensor_payload_bytes(data: Any, visited: set[int] | None = None) -> int:
        if visited is None:
            visited = set()
        obj_id = id(data)
        if obj_id in visited:
            return 0
        visited.add(obj_id)
        if torch.is_tensor(data):
            return int(data.element_size() * data.numel())
        if isinstance(data, dict):
            return sum(
                SFTTrainerWorker._estimate_tensor_payload_bytes(v, visited)
                for v in data.values()
            )
        if isinstance(data, (list, tuple, set)):
            return sum(
                SFTTrainerWorker._estimate_tensor_payload_bytes(v, visited)
                for v in data
            )
        if hasattr(data, "__dict__"):
            return SFTTrainerWorker._estimate_tensor_payload_bytes(
                vars(data), visited
            )
        return 0

    @classmethod
    def _get_message_payload_bytes(cls, message: Any) -> int:
        if message is None:
            return 0
        if _DLSMessage is not None and _dls_get_message_size is not None:
            if isinstance(message, _DLSMessage):
                try:
                    return int(_dls_get_message_size(message))
                except Exception:
                    pass
        return cls._estimate_tensor_payload_bytes(message)

    def _record_payload_bytes(self, payload_bytes: int, direction: str) -> None:
        if payload_bytes <= 0:
            return
        updated = False
        if direction == "upload":
            self._upload_bytes_total += payload_bytes
            self._round_upload_bytes[self.round_index] = (
                self._round_upload_bytes.get(self.round_index, 0) + payload_bytes
            )
            updated = True
        elif direction == "download":
            self._download_bytes_total += payload_bytes
            self._round_download_bytes[self.round_index] = (
                self._round_download_bytes.get(self.round_index, 0) + payload_bytes
            )
            updated = True
        if not updated:
            return
        # Persist incrementally so interrupted runs still have communication stats.
        try:
            self._dump_communication_cost()
        except Exception:
            pass

    def _dump_communication_cost(self) -> None:
        save_dir = getattr(self, "save_dir", None)
        if save_dir is None:
            return
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        total_bytes = self._upload_bytes_total + self._download_bytes_total
        round_total_bytes: dict[str, int] = {}
        for round_index in sorted(
            set(self._round_upload_bytes) | set(self._round_download_bytes)
        ):
            round_total_bytes[str(round_index)] = (
                self._round_upload_bytes.get(round_index, 0)
                + self._round_download_bytes.get(round_index, 0)
            )
        payload = {
            "worker_id": int(self.worker_id),
            "upload_bytes_total": int(self._upload_bytes_total),
            "download_bytes_total": int(self._download_bytes_total),
            "communication_bytes_total": int(total_bytes),
            "round_upload_bytes": {
                str(k): int(v)
                for k, v in sorted(self._round_upload_bytes.items())
            },
            "round_download_bytes": {
                str(k): int(v)
                for k, v in sorted(self._round_download_bytes.items())
            },
            "round_total_bytes": round_total_bytes,
        }
        target_path = save_dir / "communication_cost.json"
        tmp_path = target_path.with_suffix(f"{target_path.suffix}.tmp.{os.getpid()}")
        with open(tmp_path, "w", encoding="utf8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, target_path)

    def _before_training(self) -> None:
        self._upload_bytes_total = 0
        self._download_bytes_total = 0
        self._round_upload_bytes = {}
        self._round_download_bytes = {}
        self._pending_adaptor_parameter = None
        self._dump_communication_cost()
        device = self.context.get_device()
        self.context.release_device_lock()
        self.trainer.set_device(device)
        self.trainer.mutable_model_config.model_kwargs["device_map"] = {"": device}
        self.trainer.remove_unrelated_datasets()
        self._model_loading_fun = self._load_adaptor
        super()._before_training()

    def _train(self, first_training: bool) -> None:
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
        sft_trainer.train()
        sent_data = self._get_sent_data()
        try:
            self._aggregation(sent_data=sent_data)
        finally:
            # Keep the in-memory trainer model alive until round aggregation
            # finishes, so loading server updates does not trigger expensive
            # model recovery/reconstruction on every round.
            self.clear_sft_trainer()

    def _aggregation(self, sent_data, **kwargs) -> None:
        self._record_payload_bytes(
            self._get_message_payload_bytes(sent_data),
            direction="upload",
        )
        publish_training_progress(stage="waiting_for_aggregation", worker_id=self.worker_id,
                                  round_index=self.round_index)
        super()._aggregation(sent_data=sent_data, **kwargs)

    def _get_parameters(self) -> TensorDict:
        return self.sft_get_perf_model_state_dict()

    def _load_result_from_server(self, result) -> None:
        self._record_payload_bytes(
            self._get_message_payload_bytes(result),
            direction="download",
        )
        publish_training_progress(stage="server_broadcast_received", worker_id=self.worker_id,
                                  round_index=self.round_index)
        super()._load_result_from_server(result=result)

    def pause(self, in_round: bool = False) -> None:
        super().pause(in_round=in_round)
        if not in_round:
            self.clear_sft_trainer()
            log_info("used cuda memory: %s", torch.cuda.memory_allocated())

    def _after_training(self) -> None:
        self._dump_communication_cost()
        super()._after_training()

    def _load_adaptor(self, adaptor_parameter: TensorDict) -> None:
        if self._sft_trainer is None:
            self._pending_adaptor_parameter = {
                k: v.detach().cpu().clone() if torch.is_tensor(v) else v
                for k, v in adaptor_parameter.items()
            }
            return
        load_perf_model_state_dict(
            model=self._sft_trainer.model_wrapped,
            state_dict=adaptor_parameter,
            device=self.trainer.device,
        )

    def get_aggregation_weight(self) -> float:
        if self._sample_size is not None:
            return self._sample_size
        self._sample_size = 0
        assert self._sft_trainer is not None
        for batch in self._sft_trainer.get_train_dataloader():
            self._sample_size += (batch["labels"][..., 1:] != -100).sum().item()
        assert self._sample_size is not None and self._sample_size > 0
        log_info("sample_size is %s", self._sample_size)
        return self._sample_size
