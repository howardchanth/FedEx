import os
import sys
import contextlib
import random
from pathlib import Path

from src.command.relation_contract import (
    relation_target_from_record,
    render_entity_marked_context,
    validate_relation_prompt_template,
)

# Keep the scheduler-assigned device identifiers before worker/server
# subprocess setup narrows CUDA_VISIBLE_DEVICES to one MIG UUID.
_FLLLM_LSF_CUDA_VISIBLE_DEVICE_TOKENS = tuple(
    token.strip()
    for token in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if token.strip()
)

# ``simulator.py`` is launched as ``__main__`` by the training wrapper. Dataset
# collections cross process-pool boundaries, so their pickle path must resolve
# to an importable module name in spawned workers.
_SIMULATOR_PICKLE_MODULE = __name__
if __name__ == "__main__":
    _SIMULATOR_PICKLE_MODULE = "simulator"
    sys.modules[_SIMULATOR_PICKLE_MODULE] = sys.modules[__name__]


def _patch_queue_listener_eoferror() -> None:
    try:
        import logging.handlers as logging_handlers
    except Exception:
        return
    original_dequeue = getattr(logging_handlers.QueueListener, "dequeue", None)
    if original_dequeue is None or getattr(original_dequeue, "_eof_safe_patch", False):
        return

    def safe_dequeue(self, block: bool):
        try:
            return original_dequeue(self, block)
        except (EOFError, OSError):
            return self._sentinel

    safe_dequeue._eof_safe_patch = True
    logging_handlers.QueueListener.dequeue = safe_dequeue


_patch_queue_listener_eoferror()

# Robustly handle missing symbols in cyy_naive_lib.log and missing torch.accelerator that cause distributed_learning_simulation to fail
try:
    import torch
    if not hasattr(torch, "accelerator"):
        class _CPUStream:
            def wait_stream(self, _stream) -> None:
                return None

            def synchronize(self) -> None:
                return None

        class MockAccelerator:
            def __getattr__(self, name):
                if hasattr(torch.cuda, name):
                    cuda_attr = getattr(torch.cuda, name)
                    if torch.cuda.is_available():
                        return cuda_attr
                    if callable(cuda_attr):
                        if name in {"device", "stream"}:
                            return lambda *args, **kwargs: contextlib.nullcontext()
                        if name in {"current_stream", "default_stream", "Stream"}:
                            return lambda *args, **kwargs: _CPUStream()
                        if name in {"is_available"}:
                            return lambda *args, **kwargs: False
                        if name in {
                            "memory_allocated",
                            "memory_reserved",
                            "max_memory_allocated",
                            "max_memory_reserved",
                        }:
                            return lambda *args, **kwargs: 0
                        return lambda *args, **kwargs: None
                    return cuda_attr
                raise AttributeError(name)

            @staticmethod
            def is_available():
                return torch.cuda.is_available()

            @staticmethod
            def device_count():
                return torch.cuda.device_count()

            @staticmethod
            def synchronize(device=None):
                if torch.cuda.is_available():
                    if device is None:
                        torch.cuda.synchronize()
                    else:
                        torch.cuda.synchronize(device)

            @staticmethod
            def current_device():
                if torch.cuda.is_available():
                    return torch.cuda.current_device()
                return -1

            @staticmethod
            def current_device_name():
                if torch.cuda.is_available():
                    return "cuda"
                return "cpu"

            @staticmethod
            def current_accelerator():
                if torch.cuda.is_available():
                    return torch.device("cuda")
                return torch.device("cpu")

            @staticmethod
            def current_stream(device=None):
                if torch.cuda.is_available():
                    return torch.cuda.current_stream(device=device)
                return _CPUStream()

            @staticmethod
            def default_stream(device=None):
                if torch.cuda.is_available():
                    return torch.cuda.default_stream(device=device)
                return _CPUStream()

            @staticmethod
            def Stream(*args, **kwargs):
                if torch.cuda.is_available():
                    return torch.cuda.Stream(*args, **kwargs)
                return _CPUStream()

            @staticmethod
            def set_stream(stream):
                if torch.cuda.is_available() and stream is not None:
                    torch.cuda.set_stream(stream)

            @staticmethod
            def stream(stream):
                if torch.cuda.is_available() and stream is not None:
                    return torch.cuda.stream(stream)
                return contextlib.nullcontext()

        torch.accelerator = MockAccelerator()

    # Avoid FD exhaustion when multiprocessing transfers many torch storages.
    # "file_system" uses a path-based sharing backend and is more resilient
    # under low per-process open-file limits than the default "file_descriptor".
    try:
        import torch.multiprocessing as torch_multiprocessing

        requested_strategy = os.getenv("TORCH_SHARING_STRATEGY", "file_system").strip()
        available_strategies: tuple[str, ...] = ()
        try:
            available = torch_multiprocessing.get_all_sharing_strategies()
            if available is not None:
                available_strategies = tuple(available)
        except Exception:
            available_strategies = ()

        strategy_to_use = None
        if requested_strategy and requested_strategy in available_strategies:
            strategy_to_use = requested_strategy
        elif "file_system" in available_strategies:
            strategy_to_use = "file_system"

        if strategy_to_use is not None:
            torch_multiprocessing.set_sharing_strategy(strategy_to_use)
            os.environ["TORCH_SHARING_STRATEGY"] = strategy_to_use
            print(f"[simulator] torch sharing strategy={strategy_to_use}")
    except Exception:
        pass
except ImportError:
    pass

try:
    import cyy_naive_lib.log
    if not hasattr(cyy_naive_lib.log, "set_multiprocessing_ctx"):
        def set_multiprocessing_ctx(*args, **kwargs):
            pass
        cyy_naive_lib.log.set_multiprocessing_ctx = set_multiprocessing_ctx
except ImportError:
    # If cyy_naive_lib is completely missing, we might still need to mock it 
    # if distributed_learning_simulation is imported later and fails.
    # But for now, let's assume it exists or isn't needed if not found.
    pass

# Provide a dummy get_free_symbols if missing to satisfy vLLM/trl patching
try:
    import torch._inductor.ir
    if not hasattr(torch._inductor.ir, "get_free_symbols"):
        def get_free_symbols(expr):
            return getattr(expr, "free_symbols", set())
        torch._inductor.ir.get_free_symbols = get_free_symbols
    if not hasattr(torch._inductor.ir, "gm_original_output_strides"):
        def gm_original_output_strides(*args, **kwargs):
            return ()
        torch._inductor.ir.gm_original_output_strides = gm_original_output_strides
    if not hasattr(torch._inductor.ir, "get_symbolic_inputs"):
        def get_symbolic_inputs(expr):
            # Keep TRL/vLLM compatibility on torch builds that do not expose
            # this helper. Return a conservative empty tuple by default.
            symbolic_inputs = getattr(expr, "symbolic_inputs", None)
            if symbolic_inputs is not None:
                return symbolic_inputs
            return ()
        torch._inductor.ir.get_symbolic_inputs = get_symbolic_inputs
except Exception:
    pass

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TQDM_DISABLE"] = "1"
os.environ["LEAST_REQUIRED_DEVICE_MEMORY_IN_GB"] = os.getenv("LEAST_REQUIRED_DEVICE_MEMORY_IN_GB", "0")


def _patch_mig_cuda_visible_devices_parser() -> None:
    # cyy_torch_toolbox expects CUDA_VISIBLE_DEVICES entries to be integers.
    # On MIG-enabled clusters this can be UUID-style strings like:
    # MIG-GPU-.../13/0, which triggers ValueError during parsing.
    try:
        import cyy_torch_toolbox.device as ctt_device
        import cyy_torch_toolbox.device.cuda as ctt_cuda
    except Exception:
        return

    # get_device_memory_info imports this function lazily from device.cuda;
    # the package itself has no get_cuda_memory_info attribute until one is
    # added manually. Patch the actual module binding used by that import.
    original_get_cuda_memory_info = getattr(ctt_cuda, "get_cuda_memory_info", None)
    if original_get_cuda_memory_info is None:
        return

    def is_nvml_invalid_argument(error: Exception) -> bool:
        try:
            import pynvml
        except Exception:
            return False
        error_type = getattr(pynvml, "NVMLError_InvalidArgument", None)
        return isinstance(error_type, type) and isinstance(error, error_type)

    def torch_cuda_memory_info(*args, **kwargs):
        """Enumerate scheduler-assigned MIG UUIDs even when CUDA shows one MIG."""
        import torch
        from cyy_torch_toolbox.device.base import MemoryInfo

        device_idx = kwargs.get("device_idx", args[0] if args else None)
        visible_tokens = _FLLLM_LSF_CUDA_VISIBLE_DEVICE_TOKENS
        if visible_tokens and all(token.startswith("MIG-") for token in visible_tokens):
            import pynvml

            indices = (
                range(len(visible_tokens))
                if device_idx is None
                else (int(device_idx),)
            )
            memory_info = {}
            pynvml.nvmlInit()
            try:
                for index in indices:
                    if index < 0 or index >= len(visible_tokens):
                        continue
                    handle = pynvml.nvmlDeviceGetHandleByUUID(
                        visible_tokens[index].encode("utf-8")
                    )
                    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    memory_info[torch.device(f"cuda:{index}")] = MemoryInfo(
                        used=int(info.used),
                        free=int(info.free),
                        total=int(info.total),
                    )
            finally:
                pynvml.nvmlShutdown()
            if not memory_info:
                raise RuntimeError("NVML returned no scheduler-assigned MIG devices")
            log_info(
                "Using NVML UUID lookup for %s scheduler-assigned MIG device(s)",
                len(memory_info),
            )
            return memory_info

        # For non-MIG devices CUDA's visible-device API safely enumerates the
        # process-visible ordinals.
        device_count = torch.cuda.device_count()
        if device_count <= 0:
            raise RuntimeError("No CUDA-visible devices are available for memory discovery")
        indices = range(device_count) if device_idx is None else (int(device_idx),)
        memory_info = {}
        for index in indices:
            if index < 0 or index >= device_count:
                continue
            free_bytes, total_bytes = torch.cuda.mem_get_info(index)
            free_bytes = int(free_bytes)
            total_bytes = int(total_bytes)
            memory_info[torch.device(f"cuda:{index}")] = MemoryInfo(
                used=max(total_bytes - free_bytes, 0),
                free=free_bytes,
                total=total_bytes,
            )
        if not memory_info:
            raise RuntimeError("CUDA memory discovery returned no visible devices")
        log_info(
            "Using torch.cuda.mem_get_info for %s visible MIG/CUDA device(s)",
            len(memory_info),
        )
        return memory_info

    def safe_get_cuda_memory_info(*args, **kwargs):
        try:
            return original_get_cuda_memory_info(*args, **kwargs)
        except Exception as e:
            if is_nvml_invalid_argument(e):
                return torch_cuda_memory_info(*args, **kwargs)
            if not isinstance(e, ValueError):
                raise
            cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES", "")
            device_tokens = [d.strip() for d in cuda_visible_devices.split(",") if d.strip()]
            if (
                "invalid literal for int()" not in str(e)
                or not device_tokens
                or all(token.isdigit() for token in device_tokens)
            ):
                raise
            # MIG UUIDs are meaningful to CUDA but not to the toolbox's
            # integer-only NVML parser. CUDA already exposes the assigned
            # visible devices as ordinals, so query those directly instead of
            # rewriting CUDA_VISIBLE_DEVICES and accidentally addressing
            # unrelated physical GPU indices through NVML.
            return torch_cuda_memory_info(*args, **kwargs)

    ctt_device.get_cuda_memory_info = safe_get_cuda_memory_info
    ctt_cuda.get_cuda_memory_info = safe_get_cuda_memory_info


_patch_mig_cuda_visible_devices_parser()

try:
    import cyy_huggingface_toolbox
except ImportError:
    cyy_huggingface_toolbox = None
except Exception:
    cyy_huggingface_toolbox = None

# Prefer HF-specific dataset collections when available; fall back to toolbox generics
HuggingFaceTextDatasetCollection = None
HuggingFaceClassificationDatasetCollection = None
if cyy_huggingface_toolbox is not None:
    HuggingFaceTextDatasetCollection = getattr(cyy_huggingface_toolbox, "HuggingFaceTextDatasetCollection", None)
    HuggingFaceClassificationDatasetCollection = getattr(cyy_huggingface_toolbox, "HuggingFaceClassificationDatasetCollection", None)

if HuggingFaceTextDatasetCollection is None:
    try:
        import cyy_torch_toolbox
        HuggingFaceTextDatasetCollection = getattr(cyy_torch_toolbox, "TextDatasetCollection", None)
        HuggingFaceClassificationDatasetCollection = getattr(cyy_torch_toolbox, "ClassificationDatasetCollection", None)
    except Exception:
        pass
# Support both new and old cyy_torch_toolbox dataset registration APIs
DatasetCollectionRepository = None
_register_dataset_collection = None
try:
    import cyy_torch_toolbox.dataset

    DatasetCollectionRepository = getattr(
        cyy_torch_toolbox.dataset, "DatasetCollectionRepository", None
    )
    _register_dataset_collection = getattr(
        cyy_torch_toolbox.dataset, "register_dataset_collection", None
    )
except Exception:
    pass

# Define custom dataset methods at module scope so the class is picklable in multiprocessing.
def _call_parent_method(obj, method_name, *args, **kwargs):
    for cls in type(obj).mro()[1:]:
        method = cls.__dict__.get(method_name, None)
        if method is not None:
            return method(obj, *args, **kwargs)
    raise AttributeError(method_name)


def _yale_get_text_label(self, record):
    # Relation records carry both the entity-only ``html`` field and the
    # relation-aware ``output`` target.  Prefer the latter when the
    # authoritative relation list is present; ordinary NER records retain
    # their historical ``html`` target.
    is_relation_record, relation_target = relation_target_from_record(record)
    if is_relation_record:
        return relation_target
    if isinstance(record, dict):
        for key in ("html", "output"):
            if key in record:
                return record[key]
    try:
        return _call_parent_method(self, "_get_text_label", record)
    except Exception:
        return ""


def _yale_get_text_input(self, record):
    if not isinstance(record, dict):
        return str(record)
    if "relations" in record:
        return render_entity_marked_context(record["tokens"], record["entities"])
    # Use 'input' field if available (RE/Mix); otherwise fallback to NER tokens
    if "input" in record:
        return record["input"]

    if "tokens" in record and "space_join_tokens" not in record:
        record["space_join_tokens"] = " ".join(record["tokens"])

    if "space_join_tokens" in record:
        return record["space_join_tokens"]

    try:
        return _call_parent_method(self, "_get_text_input", record)
    except Exception:
        return ""


def _compact_relation_context(record):
    if not isinstance(record, dict) or "relations" not in record:
        return record
    record["input"] = render_entity_marked_context(
        record["tokens"], record["entities"]
    )
    has_relation_target, relation_target = relation_target_from_record(record)
    if has_relation_target:
        # TextDatasetCollection.format_prompt formats fields directly from the
        # record mapping; it does not call _get_text_label. Keep the inline
        # training target identical to the structured relation completion
        # consumed by SFTTrainer.
        record["output"] = relation_target
    return record


def _yale_set_prompt(self, prompt):
    if "<relations>" in prompt.lower() and "relation" in prompt.lower():
        for_evaluation = "{output}" not in prompt
        validate_relation_prompt_template(
            prompt, for_evaluation=for_evaluation
        )
        from cyy_preprocessing_pipeline import Transform

        self.append_text_transform(
            Transform(
                name="compact_relation_context",
                fun=_compact_relation_context,
            )
        )
    return _call_parent_method(self, "set_prompt", prompt)


def _create_yale_dataset_collection_cls(base_cls):
    if base_cls is None:
        return None
    cls = type(
        "YaleDatasetCollection",
        (base_cls,),
        {
            "__module__": _SIMULATOR_PICKLE_MODULE,
            "__qualname__": "YaleDatasetCollection",
            "_get_text_label": _yale_get_text_label,
            "_get_text_input": _yale_get_text_input,
            "set_prompt": _yale_set_prompt,
        },
    )
    globals()["YaleDatasetCollection"] = cls
    return cls


def _dataset_type_is_ready(dc) -> bool:
    try:
        dataset_type = dc.dataset_type
        return dataset_type is not None
    except Exception:
        return False


def _iter_dataset_type_candidates():
    # Prefer values already used by model factories in the current environment.
    try:
        import cyy_torch_toolbox.model as ctt_model

        gmf = getattr(ctt_model, "global_model_factory", None)
        key_containers = []
        if gmf is not None:
            if hasattr(gmf, "keys"):
                try:
                    key_containers.append(list(gmf.keys()))
                except Exception:
                    pass
            for attr in ("_factory", "factory", "_data", "data", "_map", "map"):
                container = getattr(gmf, attr, None)
                if isinstance(container, dict):
                    key_containers.append(list(container.keys()))
        for keys in key_containers:
            for key in keys:
                yield key
    except Exception:
        pass

    # Then try enum-like types from likely modules.
    for mod_name in (
        "cyy_torch_toolbox",
        "cyy_torch_toolbox.dataset",
        "cyy_torch_toolbox.dataset.collection",
        "cyy_torch_toolbox.model",
    ):
        try:
            mod = __import__(mod_name, fromlist=["*"])
        except Exception:
            continue
        for attr_name in dir(mod):
            attr = getattr(mod, attr_name, None)
            members = getattr(attr, "__members__", None)
            if members:
                for member in members.values():
                    yield member

    # Last-resort scalar guesses.
    for candidate in ("text", "Text", "classification", "Classification"):
        yield candidate


def _ensure_dataset_type(dc) -> None:
    if dc is None or _dataset_type_is_ready(dc):
        return

    attr_candidates = [name for name in dir(dc) if "dataset_type" in name]
    attr_candidates.extend(
        [
            "_DatasetCollection__dataset_type",
            "_Collection__dataset_type",
            "__dataset_type",
        ]
    )
    # Preserve order while deduplicating.
    dedup_attrs = []
    seen_attrs = set()
    for name in attr_candidates:
        if name in seen_attrs:
            continue
        seen_attrs.add(name)
        dedup_attrs.append(name)
    attr_candidates = dedup_attrs

    for candidate in _iter_dataset_type_candidates():
        setter = getattr(dc, "set_dataset_type", None)
        if callable(setter):
            try:
                setter(candidate)
            except Exception:
                pass
            if _dataset_type_is_ready(dc):
                return

        for attr_name in attr_candidates:
            try:
                setattr(dc, attr_name, candidate)
            except Exception:
                continue
            if _dataset_type_is_ready(dc):
                return


def _augment_loaded_datasets_with_phase_keys(loaded_datasets: dict) -> dict:
    if not isinstance(loaded_datasets, dict):
        return loaded_datasets

    augmented = dict(loaded_datasets)
    alias_map = {
        "train": ("training",),
        "test": ("testing", "evaluation"),
        "validation": ("valid", "val"),
    }
    for split_name, aliases in alias_map.items():
        if split_name in loaded_datasets:
            for alias in aliases:
                augmented.setdefault(alias, loaded_datasets[split_name])

    try:
        from cyy_torch_toolbox import MachineLearningPhase as _MLP

        phase_key_candidates = {
            "train": ("Training", "Train"),
            "test": ("Test", "Testing"),
            "validation": ("Validation", "Valid"),
        }
        for split_name, phase_names in phase_key_candidates.items():
            if split_name not in loaded_datasets:
                continue
            for phase_name in phase_names:
                phase_key = getattr(_MLP, phase_name, None)
                if phase_key is not None:
                    augmented.setdefault(phase_key, loaded_datasets[split_name])
    except Exception:
        pass

    return augmented


def _get_yale_dataset_collection_cls():
    base_cls = HuggingFaceTextDatasetCollection
    if base_cls is None:
        try:
            from cyy_torch_toolbox import TextDatasetCollection

            base_cls = TextDatasetCollection
        except ImportError:
            return None
    return _create_yale_dataset_collection_cls(base_cls)

YaleDatasetCollectionCls = _get_yale_dataset_collection_cls()

# Direct monkey-patch for the dataset creation factory to bypass registry issues
try:
    import cyy_torch_toolbox.dataset
    if hasattr(cyy_torch_toolbox.dataset, "create_dataset_collection"):
        _original_create_dc = cyy_torch_toolbox.dataset.create_dataset_collection
        
        def _patched_create_dc(name, *args, **kwargs):
            standard_loader_names = (
                "hugging_face_text",
                "text",
                "json",
                "hugging_face_dataset",
                "hugging_face_classification",
            )
            dataset_kwarg_keys = (
                "dataset_name",
                "name",
                "data_files",
                "train_files",
                "test_files",
                "validation_files",
                "train_data_dir",
                "test_data_dir",
                "validation_data_dir",
                "no_validation",
                "prompt_file",
                "evaluation_prompt_file",
                "input_max_len",
                "dataset_type",
            )

            def _resolve_data_path(path: str) -> str:
                raw_path = str(path)
                if not raw_path:
                    return raw_path
                if os.path.isabs(raw_path):
                    return raw_path
                path_candidates = (
                    raw_path,
                    os.path.join(os.getcwd(), raw_path),
                    os.path.join(os.path.dirname(__file__), raw_path),
                )
                for candidate in path_candidates:
                    if os.path.exists(candidate):
                        return os.path.abspath(candidate)
                return os.path.abspath(path_candidates[-1])

            def _compose_data_file_path(base_dir, file_entry) -> str:
                raw_file = str(file_entry)
                if not raw_file:
                    return raw_file
                if os.path.isabs(raw_file):
                    return _resolve_data_path(raw_file)

                normalized = raw_file.replace("\\", "/").lstrip("./")
                rooted_prefixes = ("data/NER_data/", "sim_data/NER_data/")
                if normalized.startswith(rooted_prefixes):
                    return _resolve_data_path(raw_file)

                # Some dataset backends expand a relative train/test file
                # against ``train_data_dir`` before this compatibility layer
                # sees it.  If that expanded relative path already exists
                # below the runtime directory, use it as-is rather than
                # prefixing the same data root a second time.
                cwd_candidate = os.path.join(os.getcwd(), normalized)
                if os.path.exists(cwd_candidate):
                    return os.path.abspath(cwd_candidate)

                normalized_base = str(base_dir or "").replace("\\", "/")
                if normalized_base and normalized_base != ".":
                    base_abs = _resolve_data_path(normalized_base)
                    base_norm = base_abs.replace("\\", "/").rstrip("/")
                    if normalized.startswith(base_norm + "/"):
                        return _resolve_data_path(raw_file)
                    return _resolve_data_path(os.path.join(base_abs, raw_file))

                return _resolve_data_path(raw_file)

            def _normalize_file_list(files):
                if files is None:
                    return []
                if isinstance(files, (list, tuple, set)):
                    return [str(item) for item in files]
                if hasattr(files, "__iter__") and not isinstance(files, (str, bytes, dict)):
                    return [str(item) for item in files]
                return [str(files)]

            def _extract_dataset_kwargs_from_flat_kwargs(flat_kwargs):
                if flat_kwargs is None:
                    return None
                extracted = {}
                for key in dataset_kwarg_keys:
                    if key in flat_kwargs:
                        extracted[key] = flat_kwargs.pop(key)
                return extracted or None

            def _normalize_dataset_kwargs(raw_dkw, flat_kwargs):
                normalized_dkw = None
                if raw_dkw is not None and hasattr(raw_dkw, "copy"):
                    normalized_dkw = raw_dkw.copy()
                elif raw_dkw is not None and hasattr(raw_dkw, "get"):
                    normalized_dkw = raw_dkw

                flat_dkw = _extract_dataset_kwargs_from_flat_kwargs(flat_kwargs)
                if flat_dkw:
                    if normalized_dkw is None:
                        normalized_dkw = flat_dkw
                    else:
                        for key, value in flat_dkw.items():
                            if key not in normalized_dkw:
                                normalized_dkw[key] = value
                return normalized_dkw

            def _build_data_files_from_split_files(dkw: dict) -> None:
                if dkw is None or not hasattr(dkw, "get") or dkw.get("data_files"):
                    return
                data_files = {}
                if "train_files" in dkw:
                    train_dir = dkw.get("train_data_dir", "")
                    data_files["train"] = [
                        _compose_data_file_path(train_dir, f)
                        for f in _normalize_file_list(dkw["train_files"])
                    ]
                if "test_files" in dkw:
                    test_dir = dkw.get("test_data_dir", dkw.get("train_data_dir", ""))
                    data_files["test"] = [
                        _compose_data_file_path(test_dir, f)
                        for f in _normalize_file_list(dkw["test_files"])
                    ]
                if "validation_files" in dkw:
                    val_dir = dkw.get(
                        "validation_data_dir", dkw.get("train_data_dir", "")
                    )
                    data_files["validation"] = [
                        _compose_data_file_path(val_dir, f)
                        for f in _normalize_file_list(dkw["validation_files"])
                    ]
                if data_files:
                    dkw["data_files"] = data_files

            def _create_manual_json_dc(
                requested_name, dkw, fallback_log_info
            ):
                if dkw is None or not hasattr(dkw, "get"):
                    return None

                _build_data_files_from_split_files(dkw)
                data_files = dkw.get("data_files")
                if not data_files:
                    return None

                try:
                    import datasets as hf_datasets
                except Exception as import_error:
                    fallback_log_info(
                        "Manual fallback unavailable: cannot import datasets (%s)",
                        import_error,
                    )
                    return None

                loaded_datasets = {}
                for split_name, files in data_files.items():
                    normalized_files = [
                        _resolve_data_path(path) for path in _normalize_file_list(files)
                    ]
                    if not normalized_files:
                        continue
                    try:
                        split_bundle = hf_datasets.load_dataset(
                            "json", data_files={str(split_name): normalized_files}
                        )
                        if split_name in split_bundle:
                            loaded_datasets[split_name] = split_bundle[split_name]
                        elif "train" in split_bundle:
                            loaded_datasets[split_name] = split_bundle["train"]
                        else:
                            first_key = next(iter(split_bundle.keys()))
                            loaded_datasets[split_name] = split_bundle[first_key]
                    except Exception as split_error:
                        fallback_log_info(
                            "Manual loading failed for split '%s' (%s)",
                            split_name,
                            split_error,
                        )

                if not loaded_datasets:
                    return None

                loaded_datasets = _augment_loaded_datasets_with_phase_keys(
                    loaded_datasets
                )

                text_like_requested = (
                    isinstance(requested_name, str)
                    and "classification" not in requested_name
                )
                cls_candidates = []
                if text_like_requested and YaleDatasetCollectionCls is not None:
                    cls_candidates.append(YaleDatasetCollectionCls)
                if text_like_requested:
                    cls_candidates.append(HuggingFaceTextDatasetCollection)
                    cls_candidates.append(HuggingFaceClassificationDatasetCollection)
                else:
                    cls_candidates.append(HuggingFaceClassificationDatasetCollection)
                    cls_candidates.append(HuggingFaceTextDatasetCollection)
                    if YaleDatasetCollectionCls is not None:
                        cls_candidates.append(YaleDatasetCollectionCls)

                deduped_cls_candidates = []
                seen_cls = set()
                for cls in cls_candidates:
                    if cls is None or cls in seen_cls:
                        continue
                    seen_cls.add(cls)
                    deduped_cls_candidates.append(cls)

                for cls in deduped_cls_candidates:
                    try:
                        dc = cls(loaded_datasets, dataset_kwargs=dkw)
                    except TypeError:
                        try:
                            dc = cls(loaded_datasets)
                        except Exception as cls_error:
                            fallback_log_info(
                                "Manual fallback class '%s' failed (%s)",
                                getattr(cls, "__name__", str(cls)),
                                cls_error,
                            )
                            continue
                    except Exception as cls_error:
                        fallback_log_info(
                            "Manual fallback class '%s' failed (%s)",
                            getattr(cls, "__name__", str(cls)),
                            cls_error,
                        )
                        continue

                    _ensure_dataset_type(dc)
                    fallback_log_info(
                        "Recovered dataset loader via manual JSON fallback using '%s'",
                        getattr(cls, "__name__", str(cls)),
                    )
                    return dc

                return None

            def _create_dc_with_standard_fallback(dataset_name, call_args, call_kwargs):
                try:
                    return _original_create_dc(dataset_name, *call_args, **call_kwargs)
                except NotImplementedError as original_error:
                    if not (
                        isinstance(dataset_name, str)
                        and dataset_name in standard_loader_names
                    ):
                        raise

                    try:
                        from cyy_naive_lib.log import log_info as _fallback_log_info
                    except Exception:
                        def _fallback_log_info(*_args, **_kwargs):
                            return None

                    _fallback_log_info(
                        "Dataset loader '%s' is unavailable (%s); trying fallback loaders",
                        dataset_name,
                        original_error,
                    )

                    normalized_kwargs = call_kwargs.copy()
                    normalized_args = call_args
                    dkw = normalized_kwargs.pop("dataset_kwargs", None)
                    if (
                        dkw is None
                        and normalized_args
                        and hasattr(normalized_args[0], "get")
                    ):
                        dkw = normalized_args[0]
                        normalized_args = normalized_args[1:]
                    dkw = _normalize_dataset_kwargs(dkw, normalized_kwargs)
                    if dkw is not None and hasattr(dkw, "copy"):
                        dkw = dkw.copy()
                        _build_data_files_from_split_files(dkw)

                    # The public NER files are JSON records and are already
                    # handled by the manual Yale-compatible loader below.
                    # On this server the generic toolbox loaders are not
                    # registered, so trying each one first only repeats
                    # cache probes on the shared filesystem. Keep an escape
                    # hatch for compatibility/debugging, but use the proven
                    # direct path by default.
                    public_json_fast_path = str(
                        os.environ.get("FLLLM_PUBLIC_JSON_FAST_PATH", "1")
                    ).strip().lower() in {"1", "true", "yes", "on"}
                    data_profile = str(
                        os.environ.get("DATA_PROFILE", "")
                    ).strip().upper()
                    if (
                        public_json_fast_path
                        and data_profile == "PUBLIC"
                        and isinstance(dataset_name, str)
                        and dataset_name in standard_loader_names
                        and dkw is not None
                        and hasattr(dkw, "get")
                        and dkw.get("data_files")
                    ):
                        fast_dc = _create_manual_json_dc(
                            requested_name=dataset_name,
                            dkw=dkw,
                            fallback_log_info=_fallback_log_info,
                        )
                        if fast_dc is not None:
                            _fallback_log_info(
                                "Recovered public dataset via direct JSON fast path"
                            )
                            return fast_dc

                    normalized_kwargs.pop("dataset_name", None)
                    normalized_kwargs.pop("name", None)
                    fallback_order = tuple(
                        fallback_name
                        for fallback_name in (
                            "json",
                            "text",
                            "hugging_face_text",
                            "hugging_face_dataset",
                            "hugging_face_classification",
                        )
                        if fallback_name != dataset_name
                    )

                    last_error = original_error
                    for fallback_name in fallback_order:
                        attempt_kwargs = normalized_kwargs.copy()
                        attempt_args = normalized_args
                        try:
                            if dkw is not None and hasattr(dkw, "copy"):
                                attempt_dkw = dkw.copy()
                                attempt_dkw["dataset_name"] = fallback_name
                                attempt_kwargs["dataset_kwargs"] = attempt_dkw
                                try:
                                    dc = _original_create_dc(
                                        fallback_name,
                                        *attempt_args,
                                        **attempt_kwargs,
                                    )
                                except TypeError:
                                    attempt_kwargs.pop("dataset_kwargs", None)
                                    dc = _original_create_dc(
                                        fallback_name,
                                        attempt_dkw,
                                        *attempt_args,
                                        **attempt_kwargs,
                                    )
                            else:
                                dc = _original_create_dc(
                                    fallback_name,
                                    *attempt_args,
                                    **attempt_kwargs,
                                )
                            if dc is not None:
                                _fallback_log_info(
                                    "Recovered dataset loader via '%s' fallback",
                                    fallback_name,
                                )
                                return dc
                        except Exception as fallback_error:
                            last_error = fallback_error
                    manual_dc = _create_manual_json_dc(
                        requested_name=dataset_name,
                        dkw=dkw,
                        fallback_log_info=_fallback_log_info,
                    )
                    if manual_dc is not None:
                        return manual_dc

                    diagnostics = []
                    if dkw is None:
                        diagnostics.append(
                            "no dataset kwargs were detected (neither `dataset_kwargs` nor flat `train_files`/`test_files` keys)"
                        )
                    else:
                        data_files = dkw.get("data_files", {})
                        if not data_files:
                            diagnostics.append(
                                "dataset kwargs did not contain usable `data_files`/`train_files`/`test_files`"
                            )
                        else:
                            missing_paths = []
                            for split_files in data_files.values():
                                for path in _normalize_file_list(split_files):
                                    if not os.path.exists(path):
                                        missing_paths.append(path)
                            if missing_paths:
                                diagnostics.append(
                                    "missing dataset files: " + ", ".join(missing_paths[:8])
                                )
                    try:
                        import datasets  # noqa: F401
                    except Exception as datasets_import_error:
                        diagnostics.append(
                            f"python package `datasets` is unavailable ({datasets_import_error})"
                        )

                    if diagnostics:
                        raise RuntimeError(
                            "Failed to recover dataset loader for "
                            f"'{dataset_name}'. Diagnostics: {'; '.join(diagnostics)}"
                        ) from last_error
                    raise original_error from last_error

            check_kwargs = kwargs.copy()
            check_dkw = check_kwargs.get("dataset_kwargs", None)
            if check_dkw is None and args and hasattr(args[0], "get"):
                check_dkw = args[0]

            def _iter_file_values(value):
                if isinstance(value, (list, tuple, set)):
                    for item in value:
                        yield str(item)
                    return
                if value is not None:
                    yield str(value)

            def _looks_like_private_profile(dkw: dict) -> bool:
                if dkw is None or not hasattr(dkw, "get"):
                    return False
                private_markers = ("MIMIC3", "MTSamples", "UTP", "i2b2")
                for key in ("train_files", "test_files", "validation_files"):
                    for filename in _iter_file_values(dkw.get(key)):
                        if any(marker in filename for marker in private_markers):
                            return True
                return False

            data_profile = str(os.environ.get("DATA_PROFILE", "")).strip().upper()
            is_private_profile = data_profile == "PRIVATE"

            is_yale_name = isinstance(name, str) and name.startswith("hugging_face_yale_")
            is_yale_like_standard_name = (
                isinstance(name, str)
                and name
                in standard_loader_names
                and check_dkw is not None
                and hasattr(check_dkw, "get")
                and "train_files" in check_dkw
                and "test_files" in check_dkw
                and (is_private_profile or _looks_like_private_profile(check_dkw))
            )

            if is_yale_name or is_yale_like_standard_name:
                if YaleDatasetCollectionCls is not None:
                    try:
                        from cyy_naive_lib.log import log_info
                    except ImportError:
                        def log_info(*args, **kwargs): print(*args, **kwargs)
                    log_info(
                        "Bypassing dataset '%s' with simulated YaleDatasetCollection",
                        name,
                    )
                    
                    # Consolidate arguments
                    new_kwargs = kwargs.copy()
                    dkw = new_kwargs.pop("dataset_kwargs", None)
                    
                    if dkw is None and args and hasattr(args[0], "get"):
                        dkw = args[0]
                        args = args[1:]
                    
                    if dkw is None:
                        dkw = {}
                    else:
                        dkw = dkw.copy() # Avoid modifying original
                    
                    # Ensure data_files are populated from train_files/test_files if missing
                    _build_data_files_from_split_files(dkw)

                    # Remove dataset_name/name from new_kwargs as we pass base_name positionally
                    new_kwargs.pop("dataset_name", None)
                    new_kwargs.pop("name", None)
                    
                    # Try to create the collection using standard names
                    dc = None
                    last_exception = None
                    # Try 'json' first, then 'hugging_face_text', then 'text', etc.
                    for base_name in ("json", "hugging_face_text", "text", "hugging_face_dataset", "hugging_face_classification"):
                        try:
                            # Set local dataset_name for this attempt
                            dkw["dataset_name"] = base_name
                            
                            # Standard keyword call
                            try:
                                dc = _original_create_dc(base_name, dataset_kwargs=dkw, **new_kwargs)
                                if dc is not None:
                                    break
                            except Exception as e:
                                last_exception = e
                            
                            # Fallback positional call (some versions need dkw positionally)
                            try:
                                dc = _original_create_dc(base_name, dkw, **new_kwargs)
                                if dc is not None:
                                    break
                            except Exception as e:
                                last_exception = e
                                
                        except Exception as e:
                            last_exception = e
                            continue
                    
                    if dc is not None:
                        # Upgrade the instance to our custom class to inject our custom _get_text_label and _get_text_input
                        dc.__class__ = YaleDatasetCollectionCls
                        _ensure_dataset_type(dc)
                        return dc
                    
                    if last_exception is not None:
                        log_info("Last exception during factory call for Yale dataset: %s", last_exception)
                    
                    # Fallback: Try to find a DatasetConfiguration class to load it
                    try:
                        DatasetConfigCls = None
                        # Try more common locations for DatasetConfiguration
                        for loc in ["cyy_torch_toolbox", "cyy_torch_toolbox.dataset", "cyy_torch_toolbox.config", "cyy_torch_toolbox.dataset_collection"]:
                            try:
                                mod = __import__(loc, fromlist=["DatasetConfiguration"])
                                DatasetConfigCls = getattr(mod, "DatasetConfiguration", None)
                                if DatasetConfigCls: break
                            except ImportError: continue
                        
                        if DatasetConfigCls is not None:
                            conf = DatasetConfigCls(dataset_name="json", dataset_kwargs=dkw)
                            dc = conf.create_dataset_collection()
                            if dc is not None:
                                dc.__class__ = YaleDatasetCollectionCls
                                _ensure_dataset_type(dc)
                                return dc
                    except Exception as e:
                        log_info("Fallback DatasetConfiguration failed: %s", e)

                    # Last resort: Manual loading using hf datasets directly
                    try:
                        log_info("Attempting manual dataset loading as last resort")
                        import datasets as hf_datasets
                        loaded_datasets = {}
                        if "data_files" in dkw:
                            for split, files in dkw["data_files"].items():
                                log_info("Loading split %s from %s", split, files)
                                loaded_datasets[split] = hf_datasets.load_dataset("json", data_files=files)["train"]
                        
                        if loaded_datasets:
                            loaded_datasets = _augment_loaded_datasets_with_phase_keys(
                                loaded_datasets
                            )
                            # Instantiate the collection directly if we have base class and loaded data
                            dc = YaleDatasetCollectionCls(loaded_datasets, dataset_kwargs=dkw)
                            _ensure_dataset_type(dc)
                            log_info("Successfully created YaleDatasetCollection manually")
                            return dc
                    except Exception as manual_e:
                        log_info("Manual loading also failed: %s", manual_e)

                    if is_yale_name:
                        raise RuntimeError(
                            f"Failed to create a dataset collection for Yale dataset '{name}' using simulated data. "
                            f"All standard loaders (hugging_face_text, json, etc.) failed. Last error: {last_exception}. "
                            "Please check if 'cyy_huggingface_toolbox' is correctly installed and data paths are correct."
                        )
                    log_info(
                        "Yale compatibility override failed for '%s'; falling back to original dataset loader",
                        name,
                    )
                    return _create_dc_with_standard_fallback(name, args, kwargs)
            
            return _create_dc_with_standard_fallback(name, args, kwargs)
        
        cyy_torch_toolbox.dataset.create_dataset_collection = _patched_create_dc
except Exception:
    pass

try:
    from cyy_naive_lib.log import log_info, redirect_stdout_to_logger
except ImportError:
    def log_info(*args, **kwargs):
        print(*args, **kwargs)

    class redirect_stdout_to_logger:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass
else:
    # If imported successfully, ensure it handles logger_names gracefully
    _original_redirect = redirect_stdout_to_logger

    def safe_redirect_stdout_to_logger(*args, **kwargs):
        try:
            return _original_redirect(*args, **kwargs)
        except TypeError:
            # Fallback for older versions that don't support logger_names
            return _original_redirect()

    redirect_stdout_to_logger = safe_redirect_stdout_to_logger

try:
    import gevent
except ImportError:
    print("CRITICAL ERROR: 'gevent' is not installed. This is a required dependency.")
    print("Please run: pip install gevent")
    sys.exit(1)

try:
    from distributed_learning_simulation import (
        load_config,
        train,
    )
except ImportError as e:
    print(f"CRITICAL ERROR: Could not import 'distributed_learning_simulation': {e}")
    print("Please ensure you have run 'bash shellscripts/install_dependencies.sh' successfully.")
    sys.exit(1)

try:
    from distributed_learning_simulation.config import (
        DistributedTrainingConfig,
    )
except Exception:
    DistributedTrainingConfig = None


def _read_positive_int_env(name: str) -> int | None:
    raw_value = os.environ.get(name, "").strip()
    if not raw_value:
        return None
    try:
        value = int(raw_value)
    except ValueError:
        log_info("Ignoring non-integer %s=%s", name, raw_value)
        return None
    return value if value > 0 else None


def _read_bool_env(name: str, default: bool = False) -> bool:
    """Read a conventional boolean environment variable safely."""

    raw_value = os.environ.get(name, "")
    if not raw_value.strip():
        return default
    return raw_value.strip().lower() in {"1", "true", "yes", "y", "on"}


_FLLLM_ORIGINAL_PROCESS_POOL_INIT = None


def _process_pool_init_with_env(self, **kwargs) -> None:
    """Keep the framework pool class picklable while overriding its capacity.

    Serialized mode leaves one process for the server and schedules worker
    processes one at a time. It is opt-in because it trades concurrency for
    a lower peak memory footprint on a single-GPU job.
    """

    requested = _read_positive_int_env("FLLLM_PROCESS_POOL_MAX_WORKERS")
    if _read_bool_env("FLLLM_SERIALIZE_WORKER_EXECUTION"):
        # Keep one process available for the server while the process pool
        # drains all worker tasks in order. An explicit value larger than two
        # is capped in this memory-safe mode.
        requested = min(requested or 2, 2)
        kwargs["max_workers"] = requested
        log_info(
            "Serialized worker execution enabled: process_pool_max_workers=%s",
            requested,
        )
    elif requested is not None:
        kwargs.setdefault("max_workers", requested)
    original = _FLLLM_ORIGINAL_PROCESS_POOL_INIT
    if original is None:
        raise RuntimeError("process pool constructor was not initialized")
    original(self, **kwargs)


def _patch_process_pool_capacity() -> None:
    """Keep the server and all configured worker groups launchable on LSF.

    LSF limits the advertised CPU count, and ProcessPoolExecutor uses that
    count as its default process limit.  A federated run needs one process for
    the server in addition to the worker groups.  Without this override, a
    three-site run submitted with two CPUs can queue its last worker forever
    while the server waits for it.
    """

    try:
        import distributed_learning_simulation.context as dls_context
    except Exception:
        return

    if getattr(dls_context, "_flllm_process_pool_patch", False):
        return

    original_pool = getattr(dls_context, "ProcessPoolWithCoroutine", None)
    if original_pool is None:
        return
    original_init = getattr(original_pool, "__init__", None)
    if not callable(original_init):
        return

    global _FLLLM_ORIGINAL_PROCESS_POOL_INIT
    _FLLLM_ORIGINAL_PROCESS_POOL_INIT = original_init
    original_pool.__init__ = _process_pool_init_with_env
    dls_context._flllm_process_pool_patch = True


_FLLLM_ORIGINAL_ALLOCATE_DEVICE = None
_FLLLM_ORIGINAL_LIMIT_DEVICE = None


def _allocate_device_with_worker_override(
    worker_number: int,
    count_server: bool,
    least_memory_GB: int | None = None,
) -> dict:
    """Call the framework allocator and apply the worker grouping override.

    This function must remain module-level.  ``DistributedTrainingConfig`` is
    used while the framework builds process arguments, and replacing its bound
    method with a nested closure makes the closure part of a multiprocessing
    payload.  A module-level adapter keeps the configuration object and all
    worker callables picklable under the spawn start method.
    """

    original = _FLLLM_ORIGINAL_ALLOCATE_DEVICE
    if original is None:
        from distributed_learning_simulation.context import allocate_device as original

    kwargs = {
        "worker_number": worker_number,
        "count_server": count_server,
    }
    if least_memory_GB is not None:
        kwargs["least_memory_GB"] = least_memory_GB
    allocation = original(**kwargs)

    requested = _read_positive_int_env("FLLLM_WORKER_NUMBER_PER_PROCESS")
    if requested is None or worker_number <= 0 or not isinstance(allocation, dict):
        return allocation

    requested = min(requested, worker_number)
    result = dict(allocation)
    result["worker_number_per_process"] = requested
    log_info(
        "Worker process grouping: workers=%s, workers_per_process=%s, "
        "process_pool_max_workers=%s",
        worker_number,
        requested,
        os.environ.get("FLLLM_PROCESS_POOL_MAX_WORKERS", "auto"),
    )
    return result


def _configure_worker_process_grouping(config) -> None:
    """Optionally force one worker per process for constrained GPU jobs."""

    requested = _read_positive_int_env("FLLLM_WORKER_NUMBER_PER_PROCESS")
    if requested is None:
        return
    worker_number = int(getattr(config, "worker_number", 0) or 0)
    if worker_number <= 0:
        return
    try:
        import distributed_learning_simulation.config as dls_config
    except Exception:
        return

    if getattr(dls_config, "_flllm_worker_grouping_patch", False):
        return
    original_allocate_device = getattr(dls_config, "_allocate_device", None)
    if not callable(original_allocate_device):
        return

    global _FLLLM_ORIGINAL_ALLOCATE_DEVICE
    _FLLLM_ORIGINAL_ALLOCATE_DEVICE = original_allocate_device
    dls_config._allocate_device = _allocate_device_with_worker_override
    dls_config._flllm_worker_grouping_patch = True
    # Keep the value visible in the configuration metadata as well.  The
    # installed framework reads the returned allocation, while this field is
    # useful to downstream diagnostics and is a plain integer, not a callable.
    config.worker_number_per_process = min(requested, worker_number)
    log_info(
        "Configured worker process grouping override: workers=%s, "
        "workers_per_process=%s",
        worker_number,
        config.worker_number_per_process,
    )


def _limit_device_with_assigned_mig_uuid(device, is_server: bool) -> None:
    """Give each spawned process its own LSF-assigned MIG UUID.

    CUDA currently exposes only one MIG compute instance per process. LSF can
    assign several MIG UUIDs to the parent job, so each child must receive the
    specific allocated UUID selected by its logical cuda:N device index.
    """

    original = _FLLLM_ORIGINAL_LIMIT_DEVICE
    tokens = _FLLLM_LSF_CUDA_VISIBLE_DEVICE_TOKENS
    if getattr(device, "type", None) == "cuda" and tokens:
        index = getattr(device, "index", None)
        index = 0 if index is None else int(index)
        if 0 <= index < len(tokens) and tokens[index].startswith("MIG-"):
            os.environ["CUDA_VISIBLE_DEVICES"] = tokens[index]
            role = "server" if is_server else "worker"
            log_info(
                "Bound %s process to scheduler-assigned MIG device ordinal %s",
                role,
                index,
            )
            return
        if any(token.startswith("MIG-") for token in tokens):
            raise RuntimeError(
                f"MIG device index {index} is outside the {len(tokens)} "
                "scheduler-assigned device(s)"
            )
    if original is None:
        raise RuntimeError("distributed task device limiter was not initialized")
    original(device, is_server=is_server)


def _patch_mig_worker_device_binding() -> None:
    """Translate logical worker devices back to LSF-assigned MIG UUIDs."""

    if not any(
        token.startswith("MIG-")
        for token in _FLLLM_LSF_CUDA_VISIBLE_DEVICE_TOKENS
    ):
        return
    try:
        import distributed_learning_simulation.task as dls_task
    except Exception:
        return
    if getattr(dls_task, "_flllm_mig_uuid_binding_patch", False):
        return
    original = getattr(dls_task, "limit_device", None)
    if not callable(original):
        return
    global _FLLLM_ORIGINAL_LIMIT_DEVICE
    _FLLLM_ORIGINAL_LIMIT_DEVICE = original
    dls_task.limit_device = _limit_device_with_assigned_mig_uuid
    dls_task._flllm_mig_uuid_binding_patch = True
    log_info(
        "Enabled per-process binding for %s LSF-assigned MIG devices",
        len(_FLLLM_LSF_CUDA_VISIBLE_DEVICE_TOKENS),
    )


def _normalize_env_path(raw_path: str) -> Path:
    normalized = Path(raw_path).expanduser()
    if not normalized.is_absolute():
        normalized = Path.cwd() / normalized
    return normalized


def _resolve_checkpoint_run_layout() -> tuple[Path | None, Path | None, Path | None]:
    run_dir: Path | None = None
    session_dir: Path | None = None
    log_file: Path | None = None

    run_dir_env = os.getenv("RUN_DIR", "").strip()
    checkpoint_root_env = os.getenv("CHECKPOINT_ROOT", "").strip()
    run_name_env = os.getenv("RUN_NAME", "").strip()
    if run_dir_env:
        run_dir = _normalize_env_path(run_dir_env)
    elif checkpoint_root_env and run_name_env:
        run_dir = _normalize_env_path(checkpoint_root_env) / run_name_env

    session_dir_env = os.getenv("SESSION_DIR", "").strip()
    if session_dir_env:
        session_dir = _normalize_env_path(session_dir_env)
    elif run_dir is not None:
        session_dir = run_dir / "session"

    run_log_file_env = os.getenv("RUN_LOG_FILE", "").strip()
    if run_log_file_env:
        log_file = _normalize_env_path(run_log_file_env)
    elif run_dir is not None:
        log_file = run_dir / "logs" / "distributed_learning.log"

    return run_dir, session_dir, log_file


def _patch_checkpoint_layout_for_distributed_training() -> None:
    if DistributedTrainingConfig is None:
        return
    if getattr(
        DistributedTrainingConfig, "_checkpoint_layout_patch_installed", False
    ):
        return

    original_reset_session = getattr(DistributedTrainingConfig, "reset_session", None)
    if not callable(original_reset_session):
        return

    def _patched_reset_session(self) -> None:
        original_reset_session(self)
        run_dir, session_dir, log_file = _resolve_checkpoint_run_layout()
        if run_dir is None and session_dir is None and log_file is None:
            return
        if session_dir is not None:
            session_dir.mkdir(parents=True, exist_ok=True)
            self.save_dir = session_dir
        if log_file is not None:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            self.log_file = log_file

    DistributedTrainingConfig.reset_session = _patched_reset_session
    setattr(
        DistributedTrainingConfig, "_checkpoint_layout_patch_installed", True
    )
    log_info("Patched distributed session output layout to use checkpoint run directories")


_patch_checkpoint_layout_for_distributed_training()


def _patch_practitioner_dataset_samplers() -> None:
    yale_names = (
        "hugging_face_yale_ner",
        "hugging_face_yale_re",
        "hugging_face_yale_mix",
    )
    fallback_candidates = (
        "hugging_face_text",
        "text",
        "json",
        "hugging_face_dataset",
        "hugging_face_classification",
    )
    try:
        import distributed_learning_simulation.practitioner as dls_practitioner
    except Exception:
        return

    alias_targets = yale_names + fallback_candidates

    def _get_fallback_name(sampler: dict) -> str | None:
        fallback_name = next(
            (name for name in fallback_candidates if name in sampler), None
        )
        if fallback_name is None and sampler:
            fallback_name = next(iter(sampler.keys()))
        return fallback_name

    def _inject_aliases(instance) -> None:
        sampler = getattr(instance, "_dataset_sampler", None)
        if not isinstance(sampler, dict):
            return
        fallback_name = _get_fallback_name(sampler)
        if fallback_name is None:
            return
        for alias_name in alias_targets:
            if alias_name not in sampler:
                sampler[alias_name] = sampler[fallback_name]

    patched = False
    for attr_name in dir(dls_practitioner):
        cls = getattr(dls_practitioner, attr_name, None)
        if not isinstance(cls, type):
            continue
        if getattr(cls, "_yale_sampler_alias_patched", False):
            continue
        create_dataset_collection = getattr(cls, "create_dataset_collection", None)
        if not callable(create_dataset_collection):
            continue

        original_create_dataset_collection = create_dataset_collection

        def _make_patched_create_dataset_collection(fun):
            def _patched_create_dataset_collection(self, *args, **kwargs):
                _inject_aliases(self)
                try:
                    return fun(self, *args, **kwargs)
                except KeyError as e:
                    missing_key = e.args[0] if e.args else None
                    sampler = getattr(self, "_dataset_sampler", None)
                    if isinstance(sampler, dict):
                        fallback_name = _get_fallback_name(sampler)
                        if (
                            isinstance(missing_key, str)
                            and missing_key not in sampler
                            and fallback_name is not None
                        ):
                            sampler[missing_key] = sampler[fallback_name]
                            log_info(
                                "Aliased missing dataset sampler '%s' -> '%s'",
                                missing_key,
                                fallback_name,
                            )
                            return fun(self, *args, **kwargs)
                    if missing_key in yale_names:
                        _inject_aliases(self)
                        return fun(self, *args, **kwargs)
                    raise

            return _patched_create_dataset_collection

        setattr(
            cls,
            "create_dataset_collection",
            _make_patched_create_dataset_collection(original_create_dataset_collection),
        )

        original_init = getattr(cls, "__init__", None)
        if callable(original_init):
            def _make_patched_init(fun):
                def _patched_init(self, *args, **kwargs):
                    fun(self, *args, **kwargs)
                    _inject_aliases(self)

                return _patched_init

            setattr(cls, "__init__", _make_patched_init(original_init))

        setattr(cls, "_yale_sampler_alias_patched", True)
        patched = True

    if patched:
        log_info("Patched practitioner dataset samplers with fallback aliases")


_patch_practitioner_dataset_samplers()

# Register Yale-specific dataset names to the standard handlers

def _move_model_kwargs_to_algorithm_kwargs(config, keys: tuple[str, ...], tag: str) -> None:
    model_config = getattr(config, "model_config", None)
    model_kwargs = getattr(model_config, "model_kwargs", None)
    if not isinstance(model_kwargs, dict):
        return

    moved = {}
    for key in keys:
        if key in model_kwargs:
            moved[key] = model_kwargs.pop(key)

    if not moved:
        return

    algorithm_kwargs = getattr(config, "algorithm_kwargs", None)
    if not isinstance(algorithm_kwargs, dict):
        algorithm_kwargs = {}
        try:
            setattr(config, "algorithm_kwargs", algorithm_kwargs)
        except Exception:
            pass

    for key, value in moved.items():
        if key not in algorithm_kwargs:
            algorithm_kwargs[key] = value

    log_info(
        "Moved %s kwargs from model_kwargs to algorithm_kwargs: %s",
        tag,
        list(moved.keys()),
    )


def _sanitize_group_lasso_kwargs(config) -> None:
    _move_model_kwargs_to_algorithm_kwargs(
        config=config,
        keys=("lora_lambda1", "lora_lambda2"),
        tag="group-lasso",
    )


def _sanitize_ntk_lora_kwargs(config) -> None:
    from src.fedex_paper_launch import normalize_paper_kwargs
    model_kwargs = getattr(getattr(config, "model_config", None), "model_kwargs", None)
    if isinstance(model_kwargs, dict):
        if not isinstance(getattr(config, "algorithm_kwargs", None), dict):
            config.algorithm_kwargs = {}
        normalize_paper_kwargs(config.algorithm_kwargs, model_kwargs)
    _move_model_kwargs_to_algorithm_kwargs(
        config=config,
        keys=("ntk_lambda_a", "ntk_lambda_b", "ntk_linearization_eps"),
        tag="FedNTK-LoRA",
    )


def _normalize_public_ner_data_paths(project_path: str) -> None:
    data_profile = str(os.environ.get("DATA_PROFILE", "PUBLIC")).strip().upper()
    if data_profile != "PUBLIC":
        return

    configured_root = os.environ.get("NER_DATA_ROOT", "").strip()
    if configured_root:
        preferred_root = os.path.abspath(os.path.expanduser(configured_root))
        if not os.path.isdir(preferred_root):
            raise FileNotFoundError(
                f"NER_DATA_ROOT does not exist for PUBLIC data: {preferred_root}"
            )
    else:
        preferred_root = os.path.join(project_path, "data", "NER_data")
    legacy_root = os.path.join(project_path, "sim_data", "NER_data")

    if not os.path.isdir(preferred_root):
        return

    # Preserve the historical alias only for the repository's built-in public
    # corpus. An explicit benchmark root (for example a clinical benchmark) must never be
    # aliased to or silently replaced by the repository default.
    if not configured_root and not os.path.exists(legacy_root):
        os.makedirs(os.path.dirname(legacy_root), exist_ok=True)
        try:
            os.symlink(preferred_root, legacy_root, target_is_directory=True)
            log_info("Created NER data alias %s -> %s", legacy_root, preferred_root)
        except Exception as e:
            log_info(
                "Could not create NER data alias %s -> %s: %s",
                legacy_root,
                preferred_root,
                e,
            )

    # Ensure CLI overrides point to the selected PUBLIC data root when they
    # still contain one of the built-in default paths.
    default_roots = {
        os.path.abspath(os.path.join(project_path, "data", "NER_data")),
        os.path.abspath(os.path.join(project_path, "sim_data", "NER_data")),
    }
    dir_prefixes = (
        "++dataset_kwargs.train_data_dir=",
        "++dataset_kwargs.test_data_dir=",
        "++dataset_kwargs.validation_data_dir=",
    )
    for prefix in dir_prefixes:
        found = False
        for idx, arg in enumerate(sys.argv):
            if isinstance(arg, str) and arg.startswith(prefix):
                found = True
                current_value = arg[len(prefix):].replace("\\", "/")
                resolved_current = (
                    os.path.abspath(current_value)
                    if os.path.isabs(current_value)
                    else os.path.abspath(os.path.join(project_path, current_value))
                )
                if resolved_current in default_roots:
                    sys.argv[idx] = f"{prefix}{preferred_root}"
                break
        if not found:
            sys.argv.append(f"{prefix}{preferred_root}")

    if not configured_root:
        os.environ.setdefault("NER_DATA_ROOT", preferred_root)


def _configure_experiment_seed() -> None:
    raw_seed = os.environ.get("EXPERIMENT_SEED", "").strip()
    if not raw_seed:
        return
    try:
        seed = int(raw_seed)
    except ValueError:
        log_info("EXPERIMENT_SEED is not an integer; leaving library defaults unchanged")
        return
    if seed < 0:
        return
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    log_info("Configured experiment seed: %s", seed)


def _try_register(name: str, cls) -> None:
    if cls is None:
        return
    # New API: use DatasetCollectionRepository.register
    if DatasetCollectionRepository is not None and hasattr(DatasetCollectionRepository, "register"):
        try:
            DatasetCollectionRepository.register(name, cls)
            return
        except Exception:
            pass
    # Old API: function register_dataset_collection(name, cls)
    if _register_dataset_collection is not None:
        try:
            _register_dataset_collection(name, cls)
            return
        except Exception:
            pass

for name in ["hugging_face_yale_ner", "hugging_face_yale_re", "hugging_face_yale_mix"]:
    # Register our custom Yale dataset collection class
    if YaleDatasetCollectionCls is not None:
        _try_register(name, YaleDatasetCollectionCls)
    else:
        # Fallback to standard handlers if custom one cannot be created
        _try_register(name, HuggingFaceTextDatasetCollection)
        _try_register(name, HuggingFaceClassificationDatasetCollection)

project_path = os.path.join(os.path.dirname(__file__))
sys.path.insert(0, project_path)
import src.method  # noqa: F401

if __name__ == "__main__":
    config_path = os.path.join(project_path, "conf")
    with redirect_stdout_to_logger(logger_names=["transformers"]):
        _normalize_public_ner_data_paths(project_path=project_path)
        _configure_experiment_seed()
        _patch_process_pool_capacity()
        config = load_config(config_path=config_path, import_libs=False)
        _configure_worker_process_grouping(config)
        _patch_mig_worker_device_binding()
        _sanitize_group_lasso_kwargs(config)
        _sanitize_ntk_lora_kwargs(config)
        log_info("Use train files %s", config.dc_config.dataset_kwargs["train_files"])
        log_info("Use test files %s", config.dc_config.dataset_kwargs["test_files"])
        if "validation_files" in config.dc_config.dataset_kwargs:
            log_info(
                "Use validation files %s",
                config.dc_config.dataset_kwargs["validation_files"],
            )
        try:
            train(config=config, single_task=True)
        except Exception as error:
            from src.command.training_failure import publish_training_failure
            publish_training_failure(error)
            raise
