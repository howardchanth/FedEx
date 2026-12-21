from __future__ import annotations

from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
from typing import Any, override

import torch
from distributed_learning_simulation.algorithm import AggregationAlgorithm
from distributed_learning_simulation.message import Message, ParameterMessage

from src.fedntk_pruning import apply_bounded_lora_threshold
from src.command.lora_state_utils import canonical_lora_key, canonicalize_lora_state

try:
    from cyy_naive_lib.log import log_debug, log_warning
except ImportError:
    def log_debug(*args, **kwargs):
        pass

    def log_warning(*args, **kwargs):
        print(*args, **kwargs)


class FedNTKLoRAAlgorithm(AggregationAlgorithm):
    def __init__(self) -> None:
        super().__init__()
        self._worker_lora_gradients: dict[int, dict[str, torch.Tensor]] = {}
        self._worker_ntk_diagnostics: dict[int, dict[str, Any]] = {}
        self._leader_current_lora_parameter: dict[str, torch.Tensor] | None = None
        self._leader_init_lora_parameter: dict[str, torch.Tensor] | None = None
        # Later gradient-only messages omit adapter parameters by design. The
        # last server broadcast is therefore the authoritative reconstruction
        # source for the next surrogate round.
        self._broadcast_lora_parameter: dict[str, torch.Tensor] | None = None
        self._current_phase: str | None = None
        self._last_surrogate_stats: dict[str, Any] = {}

    @staticmethod
    def _is_lora_name(name: str) -> bool:
        return "lora_A" in name or "lora_B" in name

    @staticmethod
    def _canonical_lora_name(name: str) -> str:
        """Match PEFT parameter names to its adapter state-dict names.

        PEFT exposes trainable parameters as ``lora_A.default.weight`` and
        ``lora_B.default.weight`` through ``named_parameters``. Its adapter
        state dict removes the adapter name and uses ``lora_A.weight`` and
        ``lora_B.weight``. FedNTK receives gradients from the former and
        parameters from the latter, so both representations must be
        canonicalized before aggregation.
        """
        return canonical_lora_key(name)

    @staticmethod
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

    def _algorithm_kwargs(self) -> dict[str, Any]:
        kwargs = self.config.algorithm_kwargs
        if isinstance(kwargs, Mapping):
            return dict(kwargs)
        return {}

    def _get_leader_worker_id(self) -> int:
        kwargs = self._algorithm_kwargs()
        configured_id = int(kwargs.get("ntk_leader_worker_id", 0))
        leader_site_name = kwargs.get("ntk_leader_site_name", None)
        if leader_site_name is None:
            return configured_id
        return self._resolve_leader_worker_id_by_site(
            configured_id=configured_id, leader_site_name=str(leader_site_name)
        )

    def _resolve_leader_worker_id_by_site(
        self, configured_id: int, leader_site_name: str
    ) -> int:
        site_name = leader_site_name.strip().lower()
        if not site_name:
            return configured_id
        try:
            dataset_kwargs = self.config.dc_config.dataset_kwargs
            if not isinstance(dataset_kwargs, Mapping):
                return configured_id
            train_files = dataset_kwargs.get("train_files", None)
            if not isinstance(train_files, (list, tuple)):
                return configured_id
            for idx, file_name in enumerate(train_files):
                stem = Path(str(file_name)).stem.lower()
                if site_name in stem:
                    return idx
        except Exception:
            return configured_id
        return configured_id

    def _surrogate_enabled(self) -> bool:
        kwargs = self._algorithm_kwargs()
        return self._to_bool(kwargs.get("ntk_use_surrogate", True))

    def _surrogate_eta(self) -> float:
        kwargs = self._algorithm_kwargs()
        return float(kwargs.get("ntk_surrogate_eta", 0.18))

    def _gradient_source(self) -> str:
        kwargs = self._algorithm_kwargs()
        mode = (
            str(kwargs.get("ntk_gradient_source", "leader_weighted"))
            .lower()
            .strip()
        )
        if mode not in {"all", "leader_only", "leader_weighted"}:
            mode = "leader_weighted"
        return mode

    def _leader_gradient_weight(self) -> float:
        kwargs = self._algorithm_kwargs()
        return float(kwargs.get("ntk_leader_gradient_weight", 3.0))

    def _site_weighting(self) -> str:
        kwargs = self._algorithm_kwargs()
        mode = str(kwargs.get("ntk_site_weighting", "uniform")).lower().strip()
        if mode not in {"sample", "uniform", "sqrt"}:
            mode = "uniform"
        return mode

    def _min_leader_gradient_ratio(self) -> float:
        kwargs = self._algorithm_kwargs()
        value = float(kwargs.get("ntk_min_leader_gradient_ratio", 0.60))
        return min(max(value, 0.0), 0.95)

    def _leader_gradient_mix(self) -> float:
        kwargs = self._algorithm_kwargs()
        value = kwargs.get(
            "ntk_leader_gradient_mix",
            kwargs.get("ntk_surrogate_leader_mix", 0.45),
        )
        return min(max(float(value), 0.0), 1.0)

    def _server_grad_max_norm(self) -> float:
        kwargs = self._algorithm_kwargs()
        if "ntk_server_grad_max_norm" in kwargs:
            return float(kwargs["ntk_server_grad_max_norm"])
        if "ntk_sent_grad_max_norm" in kwargs:
            return float(kwargs["ntk_sent_grad_max_norm"])
        return 50.0

    def _gradient_transport_dtype(self) -> torch.dtype:
        try:
            configured = str(
                self._algorithm_kwargs().get(
                    "ntk_gradient_transport_dtype", "float32"
                )
            ).lower().strip()
        except Exception:
            configured = "float32"
        if configured in {"float64", "fp64", "double"}:
            return torch.float64
        return torch.float32

    def _gradient_transport_dtype_name(self) -> str:
        return (
            "float64"
            if self._gradient_transport_dtype() is torch.float64
            else "float32"
        )

    def _lambda_a(self) -> float:
        return float(self._algorithm_kwargs().get("ntk_lambda_a", 0.0))

    def _lambda_b(self) -> float:
        return float(self._algorithm_kwargs().get("ntk_lambda_b", 0.0))

    def _hard_threshold(self) -> float:
        kwargs = self._algorithm_kwargs()
        if "ntk_hard_threshold" in kwargs:
            return float(kwargs.get("ntk_hard_threshold", 0.0))
        if "sparsity_threshold" in kwargs:
            return float(kwargs.get("sparsity_threshold", 0.0))
        return 0.0

    def _hard_threshold_a(self) -> float:
        kwargs = self._algorithm_kwargs()
        if "ntk_hard_threshold_a" in kwargs:
            return float(kwargs.get("ntk_hard_threshold_a", 0.0))
        return self._hard_threshold()

    def _hard_threshold_b(self) -> float:
        kwargs = self._algorithm_kwargs()
        if "ntk_hard_threshold_b" in kwargs:
            return float(kwargs.get("ntk_hard_threshold_b", 0.0))
        return self._hard_threshold()

    def _max_layer_sparsity(self) -> float:
        return float(self._algorithm_kwargs().get("ntk_max_layer_sparsity", 0.70))

    def _max_lora_b_sparsity(self) -> float:
        return float(self._algorithm_kwargs().get("ntk_max_lora_b_sparsity", 0.20))

    def _min_layer_nonzero(self) -> int:
        return int(self._algorithm_kwargs().get("ntk_min_layer_nonzero", 2048))

    def _threshold_leader_init(self) -> bool:
        kwargs = self._algorithm_kwargs()
        return self._to_bool(kwargs.get("ntk_threshold_leader_init", False))

    def _extract_lora_gradients(self, gradients: Any) -> dict[str, torch.Tensor]:
        if not isinstance(gradients, Mapping):
            return {}
        result: dict[str, torch.Tensor] = {}
        for name, tensor in gradients.items():
            if not isinstance(name, str) or not self._is_lora_name(name):
                continue
            if not torch.is_tensor(tensor):
                continue
            canonical_name = self._canonical_lora_name(name)
            result[canonical_name] = (
                tensor.detach()
                .to(device="cpu", dtype=self._gradient_transport_dtype())
                .clone()
            )
        return result

    def _extract_lora_parameter(self, parameter: Any) -> dict[str, torch.Tensor]:
        if not isinstance(parameter, Mapping):
            return {}
        canonical, _ = canonicalize_lora_state({
            name: tensor for name, tensor in parameter.items()
            if isinstance(name, str) and self._is_lora_name(name) and torch.is_tensor(tensor)
        })
        return {name: tensor.to(device="cpu", dtype=torch.float64).clone()
                for name, tensor in canonical.items()}

    @staticmethod
    def _lora_support_stats(
        parameter: Mapping[str, torch.Tensor] | None,
    ) -> dict[str, dict[str, Any]]:
        """Record LoRA support without changing the aggregation rule.

        A prior terminal artifact contained an all-zero LoRA-B adapter even
        though worker-side adapters were nonzero. These small scalar records
        distinguish a zero broadcast parameter from a zero surrogate result
        and from an export-only problem. The tensors themselves are not
        persisted or transmitted.
        """
        stats: dict[str, dict[str, Any]] = {
            "lora_A": {
                "layer_count": 0,
                "total_entries": 0,
                "nonzero_entries": 0,
                "l2_norm": 0.0,
            },
            "lora_B": {
                "layer_count": 0,
                "total_entries": 0,
                "nonzero_entries": 0,
                "l2_norm": 0.0,
            },
        }
        if not isinstance(parameter, Mapping):
            return stats

        for name, tensor in parameter.items():
            if not isinstance(name, str) or not torch.is_tensor(tensor):
                continue
            factor = "lora_A" if "lora_A" in name else "lora_B" if "lora_B" in name else None
            if factor is None:
                continue
            value = torch.nan_to_num(
                tensor.detach().to(device="cpu", dtype=torch.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            entry_count = int(value.numel())
            factor_stats = stats[factor]
            factor_stats["layer_count"] += 1
            factor_stats["total_entries"] += entry_count
            factor_stats["nonzero_entries"] += int(torch.count_nonzero(value).item())
            factor_stats["l2_norm"] += float(value.pow(2).sum().item())

        for factor_stats in stats.values():
            total_entries = int(factor_stats["total_entries"])
            nonzero_entries = int(factor_stats["nonzero_entries"])
            factor_stats["l2_norm"] = float(factor_stats["l2_norm"] ** 0.5)
            factor_stats["sparsity"] = (
                1.0 - nonzero_entries / total_entries if total_entries else None
            )
            factor_stats["all_zero"] = bool(
                total_entries > 0 and nonzero_entries == 0
            )
        return stats

    @override
    def process_worker_data(self, worker_id: int, worker_data: Message | None) -> bool:
        if not super().process_worker_data(worker_id=worker_id, worker_data=worker_data):
            return False
        if isinstance(worker_data, ParameterMessage):
            phase = worker_data.other_data.get("ntk_phase", None)
            if isinstance(phase, str):
                if self._current_phase is None:
                    self._current_phase = phase
                elif self._current_phase != phase:
                    log_warning(
                        "FedNTK-LoRA: mixed phases in one aggregation window: %s vs %s",
                        self._current_phase,
                        phase,
                    )
            gradients = self._extract_lora_gradients(
                worker_data.other_data.get("lora_gradients", None)
            )
            if gradients:
                self._worker_lora_gradients[worker_id] = gradients
            diagnostics = {
                key: worker_data.other_data[key]
                for key in (
                    "ntk_reference_layer_count",
                    "ntk_reference_match_count",
                    "ntk_reference_match_ratio",
                    "ntk_gradient_layer_count",
                    "ntk_gradient_norm",
                    "ntk_gradient_transport_dtype",
                    "ntk_standard_loss_mode",
                    "ntk_parameter_transport",
                    "ntk_gradient_only_surrogate",
                )
                if key in worker_data.other_data
            }
            if diagnostics:
                self._worker_ntk_diagnostics[worker_id] = diagnostics
            if worker_id == self._get_leader_worker_id():
                leader_lora_parameter = self._extract_lora_parameter(worker_data.parameter)
                if leader_lora_parameter:
                    self._leader_current_lora_parameter = leader_lora_parameter
                    if phase == "leader_init":
                        self._leader_init_lora_parameter = {
                            name: tensor.clone()
                            for name, tensor in leader_lora_parameter.items()
                        }
        return True

    def _aggregate_lora_gradients(self) -> dict[str, torch.Tensor]:
        source = self._gradient_source()
        leader_id = self._get_leader_worker_id()
        if source == "leader_only":
            leader_gradients = self._worker_lora_gradients.get(leader_id, None)
            if not leader_gradients:
                log_warning("FedNTK-LoRA: missing leader gradients for leader_only mode")
                return {}
            return self._clip_gradient_dict(
                {name: grad.clone() for name, grad in leader_gradients.items()}
            )

        leader_weight_multiplier = (
            max(self._leader_gradient_weight(), 0.0)
            if source == "leader_weighted"
            else 1.0
        )
        site_weighting = self._site_weighting()
        worker_weights: dict[int, float] = {}
        for worker_id in self._worker_lora_gradients:
            worker_data = self._all_worker_data.get(worker_id, None)
            if not isinstance(worker_data, ParameterMessage):
                continue
            aggregation_weight = float(worker_data.aggregation_weight or 0.0)
            if aggregation_weight <= 0:
                continue
            if site_weighting == "uniform":
                weight = 1.0
            elif site_weighting == "sqrt":
                weight = math.sqrt(aggregation_weight)
            else:
                weight = aggregation_weight
            if worker_id == leader_id:
                weight *= leader_weight_multiplier
            if weight > 0:
                worker_weights[worker_id] = weight

        min_leader_ratio = self._min_leader_gradient_ratio()
        leader_weight = worker_weights.get(leader_id, 0.0)
        nonleader_weight = sum(
            weight for worker_id, weight in worker_weights.items()
            if worker_id != leader_id
        )
        if min_leader_ratio > 0 and leader_weight > 0 and nonleader_weight > 0:
            required_leader_weight = (
                min_leader_ratio * nonleader_weight / (1.0 - min_leader_ratio)
            )
            if leader_weight < required_leader_weight:
                worker_weights[leader_id] = required_leader_weight

        total_weight = sum(worker_weights.values())
        if total_weight <= 0:
            return {}
        leader_ratio = worker_weights.get(leader_id, 0.0) / total_weight
        log_warning(
            "FedNTK-LoRA: aggregate LoRA gradients source=%s site_weighting=%s "
            "leader_ratio=%.4f workers=%s",
            source,
            site_weighting,
            leader_ratio,
            {
                worker_id: round(weight / total_weight, 6)
                for worker_id, weight in sorted(worker_weights.items())
            },
        )

        aggregated: dict[str, torch.Tensor] = {}
        for worker_id, gradients in self._worker_lora_gradients.items():
            weight = worker_weights.get(worker_id, 0.0)
            if weight <= 0:
                continue
            ratio = weight / total_weight
            for name, grad in gradients.items():
                weighted_grad = grad * ratio
                if name not in aggregated:
                    aggregated[name] = weighted_grad.clone()
                else:
                    aggregated[name] += weighted_grad
        return self._clip_gradient_dict(aggregated)

    def _leader_gradients(self) -> dict[str, torch.Tensor]:
        leader_id = self._get_leader_worker_id()
        gradients = self._worker_lora_gradients.get(leader_id, None)
        if not gradients:
            return {}
        return {
            name: grad.to(device="cpu", dtype=self._gradient_transport_dtype()).clone()
            for name, grad in gradients.items()
        }

    def _clip_gradient_dict(
        self, gradients: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if not gradients:
            return gradients
        max_norm = self._server_grad_max_norm()
        if max_norm <= 0:
            return gradients

        squared_norm = 0.0
        sanitized: dict[str, torch.Tensor] = {}
        for name, grad in gradients.items():
            dtype = (
                grad.dtype
                if grad.dtype in {torch.float32, torch.float64}
                else self._gradient_transport_dtype()
            )
            sanitized_grad = torch.nan_to_num(
                grad.to(device="cpu", dtype=dtype),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            sanitized[name] = sanitized_grad
            squared_norm += float(sanitized_grad.pow(2).sum().item())
        total_norm = squared_norm ** 0.5
        if total_norm <= max_norm or total_norm == 0.0:
            return sanitized

        scale = max_norm / (total_norm + 1e-12)
        log_warning(
            "FedNTK-LoRA: clip aggregated surrogate gradients from norm %.6f to %.6f",
            total_norm,
            max_norm,
        )
        return {name: grad * scale for name, grad in sanitized.items()}

    def _base_parameter(self) -> dict[str, torch.Tensor]:
        broadcast_parameter = getattr(self, "_broadcast_lora_parameter", None)
        if isinstance(broadcast_parameter, Mapping) and broadcast_parameter:
            return {
                name: value.clone()
                for name, value in broadcast_parameter.items()
            }
        if self._leader_current_lora_parameter:
            return {
                name: value.clone()
                for name, value in self._leader_current_lora_parameter.items()
            }
        if isinstance(self._old_parameter, Mapping):
            old_lora_parameter = self._extract_lora_parameter(self._old_parameter)
            if old_lora_parameter:
                return old_lora_parameter
        leader_worker_data = self._all_worker_data.get(self._get_leader_worker_id(), None)
        if isinstance(leader_worker_data, ParameterMessage):
            leader_parameter = self._extract_lora_parameter(leader_worker_data.parameter)
            if leader_parameter:
                return leader_parameter
        for worker_data in self._all_worker_data.values():
            if isinstance(worker_data, ParameterMessage):
                parameter = self._extract_lora_parameter(worker_data.parameter)
                if parameter:
                    return parameter
        return {}

    def _apply_surrogate_update(
        self,
        parameter: dict[str, torch.Tensor],
        aggregated_gradients: dict[str, torch.Tensor] | None = None,
    ) -> bool:
        self._last_surrogate_stats = {
            "ntk_updated_parameter_count": 0,
            "ntk_skipped_parameter_count": 0,
            "ntk_surrogate_gradient_count": 0,
            "ntk_surrogate_update_complete": False,
        }
        if not self._surrogate_enabled():
            return False
        if self._current_phase == "leader_init":
            return False

        eta = self._surrogate_eta()
        if eta <= 0:
            return False

        gradient_source = self._gradient_source()
        leader_mix = self._leader_gradient_mix()
        requires_leader_gradients = gradient_source != "all" or leader_mix > 0
        leader_gradients = (
            self._leader_gradients() if requires_leader_gradients else {}
        )
        if requires_leader_gradients and not leader_gradients:
            log_warning("FedNTK-LoRA: missing leader gradients for surrogate update")
            return False
        if aggregated_gradients is None:
            aggregated_gradients = self._aggregate_lora_gradients()
        if not aggregated_gradients:
            log_warning("FedNTK-LoRA: no gradients received for surrogate update")
            return False

        lambda_a = self._lambda_a()
        lambda_b = self._lambda_b()
        skipped_names = 0
        updated_names = 0

        for name, grad in aggregated_gradients.items():
            if name not in parameter:
                skipped_names += 1
                continue
            aggregate_grad = grad.to(device="cpu", dtype=torch.float64)
            leader_grad = leader_gradients.get(
                name, torch.zeros_like(aggregate_grad, device="cpu", dtype=torch.float64)
            )
            if leader_mix > 0:
                surrogate_grad = (
                    (1.0 - leader_mix) * aggregate_grad
                    + leader_mix * leader_grad
                )
            else:
                surrogate_grad = aggregate_grad
            current = parameter[name].to(device="cpu", dtype=torch.float64)
            updated = current - eta * surrogate_grad
            if "lora_A" in name and lambda_a > 0:
                updated = updated / (1.0 + eta * lambda_a)
            elif "lora_B" in name and lambda_b > 0:
                updated = updated / (1.0 + eta * lambda_b)
            parameter[name] = updated
            updated_names += 1
        self._last_surrogate_stats = {
            "ntk_updated_parameter_count": updated_names,
            "ntk_skipped_parameter_count": skipped_names,
            "ntk_surrogate_gradient_count": len(aggregated_gradients),
            "ntk_surrogate_update_complete": (
                updated_names > 0 and skipped_names == 0
            ),
        }
        if skipped_names:
            log_warning(
                "FedNTK-LoRA: skipped %s surrogate gradients with no matching "
                "parameter key (updated=%s)",
                skipped_names,
                updated_names,
            )
        return bool(self._last_surrogate_stats["ntk_surrogate_update_complete"])

    def _apply_hard_threshold_pruning(
        self, parameter: dict[str, torch.Tensor]
    ) -> dict[str, Any]:
        base_threshold = self._hard_threshold()
        threshold_a = self._hard_threshold_a()
        threshold_b = self._hard_threshold_b()
        if self._current_phase == "leader_init" and not self._threshold_leader_init():
            threshold_a = 0.0
            threshold_b = 0.0
        for name, value in list(parameter.items()):
            if self._is_lora_name(name):
                parameter[name] = value.to(device="cpu", dtype=torch.float64)
        pruning_stats = apply_bounded_lora_threshold(
            parameter,
            base_threshold=base_threshold,
            threshold_a=threshold_a,
            threshold_b=threshold_b,
            max_layer_sparsity=self._max_layer_sparsity(),
            max_lora_b_sparsity=self._max_lora_b_sparsity(),
            min_layer_nonzero=self._min_layer_nonzero(),
        )
        if int(pruning_stats.get("pruned_nonzero", 0)) > 0:
            log_warning(
                "FedNTK-LoRA: bounded hard-threshold pruned %s LoRA entries "
                "(threshold_a=%.6g, threshold_b=%.6g, capped_layers=%s)",
                int(pruning_stats.get("pruned_nonzero", 0)),
                float(pruning_stats.get("threshold_a", threshold_a)),
                float(pruning_stats.get("threshold_b", threshold_b)),
                int(pruning_stats.get("capped_layers", 0)),
            )
        return pruning_stats

    def _record_ntk_diagnostics(self, other_data: Mapping[str, Any]) -> None:
        """Persist scalar NTK coverage records for the terminal quality gate."""
        path_value = os.environ.get("NTK_DIAGNOSTICS_PATH", "").strip()
        if not path_value:
            return
        path = Path(path_value).expanduser()
        payload = {
            "phase": other_data.get("ntk_phase"),
            "ntk_surrogate_applied": bool(
                other_data.get("ntk_surrogate_applied", False)
            ),
            "ntk_surrogate_update_complete": bool(
                other_data.get("ntk_surrogate_update_complete", False)
            ),
            "ntk_updated_parameter_count": int(
                other_data.get("ntk_updated_parameter_count", 0)
            ),
            "ntk_skipped_parameter_count": int(
                other_data.get("ntk_skipped_parameter_count", 0)
            ),
            "ntk_worker_diagnostics": other_data.get(
                "ntk_worker_diagnostics", {}
            ),
            "ntk_base_parameter_support": other_data.get(
                "ntk_base_parameter_support", {}
            ),
            "ntk_aggregated_gradient_support": other_data.get(
                "ntk_aggregated_gradient_support", {}
            ),
            "ntk_return_parameter_support": other_data.get(
                "ntk_return_parameter_support", {}
            ),
            "ntk_parameter_transport_mode": other_data.get(
                "ntk_parameter_transport_mode"
            ),
            "ntk_parameter_transport_workers": other_data.get(
                "ntk_parameter_transport_workers", {}
            ),
            "ntk_parameter_transport_complete": bool(
                other_data.get("ntk_parameter_transport_complete", False)
            ),
            "ntk_parameter_upload_worker_count": int(
                other_data.get("ntk_parameter_upload_worker_count", 0)
            ),
            "ntk_gradient_only_worker_count": int(
                other_data.get("ntk_gradient_only_worker_count", 0)
            ),
        }
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf8") as diagnostics_file:
                json.dump(payload, diagnostics_file, sort_keys=True)
                diagnostics_file.write("\n")
        except OSError as exc:
            log_warning("FedNTK-LoRA: could not write diagnostics: %s", exc)

    @override
    def aggregate_worker_data(self) -> ParameterMessage:
        if self._to_bool(self._algorithm_kwargs().get("ntk_paper_objective", False)):
            from src.fedex_paper_exchange import aggregate_paper_exchange
            return aggregate_paper_exchange(self)
        if not self._all_worker_data:
            raise RuntimeError("FedNTK-LoRA: no worker data to aggregate")
        template_worker_data = next(iter(self._all_worker_data.values()))
        if not isinstance(template_worker_data, Message):
            raise RuntimeError("FedNTK-LoRA: invalid worker message type")

        parameter = self._base_parameter()
        if not parameter:
            raise RuntimeError("FedNTK-LoRA: missing base LoRA parameter")
        base_parameter_support = self._lora_support_stats(parameter)

        applied = False
        aggregated_gradient_support: dict[str, dict[str, Any]] = {}
        transport_workers = {
            str(worker_id): str(
                diagnostics.get("ntk_parameter_transport", "unknown")
            )
            for worker_id, diagnostics in self._worker_ntk_diagnostics.items()
        }
        transport_values = set(transport_workers.values())
        if len(transport_values) == 1:
            transport_mode = next(iter(transport_values))
        elif transport_values:
            transport_mode = "mixed"
        else:
            transport_mode = "unknown"
        expected_worker_ids = set(self._all_worker_data)
        if self._current_phase == "leader_init":
            expected_transport = {
                str(worker_id): (
                    "leader_init_full"
                    if worker_id == self._get_leader_worker_id()
                    else "leader_init_empty"
                )
                for worker_id in expected_worker_ids
            }
        else:
            expected_transport = {
                str(worker_id): "gradient_only"
                for worker_id in expected_worker_ids
            }
        parameter_transport_complete = bool(
            expected_transport and transport_workers == expected_transport
        )
        if self._current_phase != "leader_init":
            aggregated_gradients = self._aggregate_lora_gradients()
            aggregated_gradient_support = self._lora_support_stats(
                aggregated_gradients
            )
            if os.environ.get("FEDEX_CAPTURE_UPDATE_REPLAY", "0") == "1":
                from src.command.fedex_update_replay import capture_replay
                diagnostics_path = os.environ.get("NTK_DIAGNOSTICS_PATH", "")
                if not diagnostics_path:
                    raise ValueError("replay capture requires NTK_DIAGNOSTICS_PATH")
                capture_replay(
                    Path(diagnostics_path).parent / "update_replay.pt",
                    parameter, aggregated_gradients, self._algorithm_kwargs(),
                    self._worker_ntk_diagnostics,
                )
            applied = self._apply_surrogate_update(
                parameter, aggregated_gradients=aggregated_gradients
            )
        pruning_stats = self._apply_hard_threshold_pruning(parameter)
        return_parameter_support = self._lora_support_stats(parameter)

        # Preserve the adapter that the server is about to broadcast. Later
        # gradient-only worker messages have empty parameter fields, so the
        # next round must reconstruct from this cache rather than from a
        # worker upload or a stale fallback.
        self._broadcast_lora_parameter = {
            name: value.detach().clone()
            for name, value in parameter.items()
            if torch.is_tensor(value)
        }

        other_data: dict[str, Any] = {
            "ntk_surrogate_applied": applied,
            "ntk_surrogate_update_complete": bool(
                self._last_surrogate_stats.get(
                    "ntk_surrogate_update_complete", False
                )
            ),
            "ntk_updated_parameter_count": int(
                self._last_surrogate_stats.get("ntk_updated_parameter_count", 0)
            ),
            "ntk_skipped_parameter_count": int(
                self._last_surrogate_stats.get("ntk_skipped_parameter_count", 0)
            ),
            "ntk_surrogate_gradient_count": int(
                self._last_surrogate_stats.get("ntk_surrogate_gradient_count", 0)
            ),
            "ntk_worker_diagnostics": self._worker_ntk_diagnostics,
            "ntk_base_parameter_support": base_parameter_support,
            "ntk_aggregated_gradient_support": aggregated_gradient_support,
            "ntk_return_parameter_support": return_parameter_support,
            "ntk_parameter_transport_mode": transport_mode,
            "ntk_parameter_transport_workers": transport_workers,
            "ntk_parameter_upload_worker_count": sum(
                mode in {"full_lora", "leader_init_full"}
                for mode in transport_workers.values()
            ),
            "ntk_gradient_only_worker_count": sum(
                mode == "gradient_only" for mode in transport_workers.values()
            ),
            "ntk_parameter_transport_complete": parameter_transport_complete,
            "ntk_gradient_transport_dtype": self._gradient_transport_dtype_name(),
            "ntk_gradient_source": self._gradient_source(),
            "ntk_site_weighting": self._site_weighting(),
            "ntk_min_leader_gradient_ratio": self._min_leader_gradient_ratio(),
            "ntk_leader_gradient_mix": self._leader_gradient_mix(),
            "ntk_has_leader_init_reference": bool(self._leader_init_lora_parameter),
            "ntk_has_leader_init_anchor": bool(self._leader_init_lora_parameter),
            "ntk_phase": self._current_phase,
            "ntk_leader_worker_id": self._get_leader_worker_id(),
            "ntk_hard_threshold_enabled": bool(pruning_stats["enabled"]),
            "ntk_hard_threshold": pruning_stats["threshold"],
            "ntk_hard_threshold_a": pruning_stats["threshold_a"],
            "ntk_hard_threshold_b": pruning_stats["threshold_b"],
            "ntk_threshold_leader_init": self._threshold_leader_init(),
            "ntk_max_layer_sparsity": pruning_stats["max_layer_sparsity"],
            "ntk_max_lora_b_sparsity": pruning_stats["max_lora_b_sparsity"],
            "ntk_min_layer_nonzero": pruning_stats["min_layer_nonzero"],
            "ntk_hard_threshold_total_entries": pruning_stats["total_entries"],
            "ntk_hard_threshold_pruned_nonzero": pruning_stats["pruned_nonzero"],
            "ntk_hard_threshold_lora_a_pruned_nonzero": pruning_stats[
                "lora_a_pruned_nonzero"
            ],
            "ntk_hard_threshold_lora_b_pruned_nonzero": pruning_stats[
                "lora_b_pruned_nonzero"
            ],
            "ntk_hard_threshold_capped_layers": pruning_stats["capped_layers"],
        }
        if applied:
            other_data["ntk_surrogate_eta"] = self._surrogate_eta()
            log_debug("FedNTK-LoRA surrogate update applied")
        self._record_ntk_diagnostics(other_data)
        return ParameterMessage(
            parameter=parameter,
            end_training=template_worker_data.end_training,
            in_round=template_worker_data.in_round,
            other_data=other_data,
        )

    @override
    def clear_worker_data(self) -> None:
        self._worker_lora_gradients.clear()
        self._worker_ntk_diagnostics.clear()
        self._last_surrogate_stats = {}
        self._leader_current_lora_parameter = None
        self._current_phase = None
        super().clear_worker_data()
