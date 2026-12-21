import copy
import importlib
import json
import os
from typing import Iterable


def _patch_torch_accelerator_compat() -> None:
    try:
        import torch
    except Exception:
        return
    if hasattr(torch, "accelerator"):
        return

    class _TorchAcceleratorCompat:
        def __getattr__(self, name):
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and hasattr(cuda, name):
                return getattr(cuda, name)
            raise AttributeError(name)

        @staticmethod
        def is_available() -> bool:
            cuda = getattr(torch, "cuda", None)
            return bool(cuda is not None and cuda.is_available())

        @staticmethod
        def device_count() -> int:
            cuda = getattr(torch, "cuda", None)
            if cuda is None:
                return 0
            try:
                return int(cuda.device_count())
            except Exception:
                return 0

        @staticmethod
        def current_accelerator():
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")

    torch.accelerator = _TorchAcceleratorCompat()


_patch_torch_accelerator_compat()

from cyy_torch_toolbox import Inferencer
from distributed_learning_simulation import Session, get_server


def _fallback_load_local_files(paths: Iterable[str]) -> list:
    data: list = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                f.seek(0)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    data.append(json.loads(line))
                continue
            if isinstance(payload, list):
                data.extend(payload)
            else:
                data.append(payload)
    return data


def _resolve_load_local_files():
    try:
        from cyy_torch_toolbox import load_local_files as _load_local_files  # type: ignore

        return _load_local_files
    except Exception:
        pass

    for module_name in (
        "cyy_torch_toolbox.dataset",
        "cyy_torch_toolbox.data",
        "cyy_torch_toolbox.datasets",
        "cyy_torch_toolbox.dataset_collection",
    ):
        try:
            mod = importlib.import_module(module_name)
        except Exception:
            continue
        candidate = getattr(mod, "load_local_files", None)
        if candidate is not None:
            return candidate
    return _fallback_load_local_files


load_local_files = _resolve_load_local_files()


def get_tester(
    session: Session, data_file: str, for_language_modeling: bool = False
) -> tuple[Inferencer, set]:
    assert os.path.isfile(data_file), data_file
    config = copy.deepcopy(session.config)
    if for_language_modeling:
        if "train_files" in config.dc_config.dataset_kwargs:
            config.dc_config.dataset_kwargs["train_files"] = [data_file]
        if "test_files" in config.dc_config.dataset_kwargs:
            config.dc_config.dataset_kwargs["test_files"] = [data_file]
    else:
        if "train_files" in config.dc_config.dataset_kwargs:
            for f in config.dc_config.dataset_kwargs["train_files"]:
                assert os.path.isfile(f), f
        if "test_files" in config.dc_config.dataset_kwargs:
            for f in config.dc_config.dataset_kwargs["test_files"]:
                assert os.path.isfile(f), f
    print(config.dc_config.dataset_kwargs)
    print(config.model_config.model_kwargs)
    print(config.trainer_config.hook_config)
    if for_language_modeling:
        disable_vllm = os.environ.get("EVAL_DISABLE_VLLM", "0").lower() in {
            "1",
            "true",
            "yes",
        }
        if disable_vllm:
            eval_batch = int(os.environ.get("EVAL_TRANSFORMERS_BATCH_SIZE", "4"))
        else:
            eval_batch = int(os.environ.get("EVAL_LM_BATCH_SIZE", "1024"))
        eval_batch = max(1, eval_batch)
        config.hyper_parameter_config.batch_size = eval_batch

    server = get_server(config=config)
    if for_language_modeling:
        tester = server.get_tester(for_evaluation=True)
    else:
        tester: Inferencer = server.get_tester()

    tester.model_evaluator.tokenizer.padding_side = "left"
    old_labels = set(
        copy.deepcopy(tester.dataset_collection.get_labels(use_cache=False))
    )
    if not for_language_modeling:
        print("labels is ", len(old_labels))
        tester.mutable_dataset_collection.transform_all_datasets(
            transformer=lambda _: load_local_files([data_file]),
        )
        if hasattr(tester.model_evaluator.model, "labels"):
            tester.model_evaluator.model.labels = old_labels

    return tester, old_labels
