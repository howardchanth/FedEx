from __future__ import annotations

import inspect
import os
import sys
import time
from collections.abc import Generator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, src_path)


def _normalize_cuda_visible_devices_for_mig() -> None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw or "MIG-" not in raw:
        return
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(
        str(idx) for idx in range(len(tokens))
    )


_normalize_cuda_visible_devices_for_mig()


def _prepend_pythonpath(path: str) -> None:
    existing = os.environ.get("PYTHONPATH", "")
    parts = [p for p in existing.split(os.pathsep) if p]
    if path not in parts:
        parts.insert(0, path)
        os.environ["PYTHONPATH"] = os.pathsep.join(parts)


_prepend_pythonpath(src_path)

from cyy_torch_toolbox import Inferencer
from relation_chat import format_relation_chat_prompt
from relation_constraints import RelationPrefixConstraint

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
from distributed_learning_simulation import Session

try:
    from vllm import LLM, SamplingParams
except Exception:
    LLM = Any  # type: ignore[assignment]
    SamplingParams = None  # type: ignore[assignment]

import src.method  # noqa: F401
from relation_generation_budget import (  # noqa: E402
    configure_left_padding,
    normalize_requested_input_tokens,
    resolve_generation_budget,
    trim_after_relation_block_close,
)


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except Exception:
        return default
    return parsed


def _dataset_profile_suffix() -> str:
    """Return the optional evaluation profile suffix for the active dataset."""
    dataset_name = os.environ.get("EVAL_DATASET_NAME", "").strip().upper()
    if "MEDMENTIONS" in dataset_name:
        return "MEDMENTIONS"
    return ""


def _dataset_env_int(name: str, default: int) -> int:
    """Read a dataset-specific integer override, then the global setting."""
    suffix = _dataset_profile_suffix()
    if suffix:
        override = os.environ.get(f"{name}_{suffix}")
        if override is not None and override.strip():
            try:
                return int(override)
            except ValueError:
                print(
                    f"[vllm_generator] invalid {name}_{suffix}={override!r}; "
                    f"using {name}",
                    flush=True,
                )
    return _env_int(name, default)


def _resolve_cpu_dtype(torch: Any) -> tuple[Any, str]:
    """Choose a low-memory dtype for an explicitly CPU-bound evaluation."""
    requested = os.environ.get("EVAL_CPU_DTYPE", "float32").strip().lower()
    if requested in {"bfloat16", "bf16"}:
        return torch.bfloat16, "bfloat16"
    if requested in {"float16", "fp16"}:
        return torch.float16, "float16"
    if requested not in {"", "float32", "fp32"}:
        print(
            "[vllm_generator] unknown EVAL_CPU_DTYPE="
            f"{requested!r}; using float32",
            flush=True,
        )
    return torch.float32, "float32"


def _configure_cpu_threads(torch: Any) -> int:
    """Limit evaluator threads so a side-car CPU model stays within the job."""
    requested = _env_int("EVAL_CPU_THREADS", 0)
    if requested <= 0:
        return 0
    requested = max(1, requested)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(requested)
    try:
        torch.set_num_threads(requested)
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(max(1, min(requested, 4)))
    except Exception:
        pass
    return requested


def _eval_use_kv_cache() -> bool:
    """Keep the Transformer KV cache enabled during inference by default."""
    return _env_flag("EVAL_USE_KV_CACHE", default=True)


def _bounded_max_new_tokens(default: int) -> int:
    requested = max(1, _dataset_env_int("EVAL_MAX_NEW_TOKENS", default))
    hard_cap = max(
        1, _dataset_env_int("EVAL_MAX_NEW_TOKENS_HARD_CAP", 1024)
    )
    return min(requested, hard_cap)


def _awq_hint() -> str:
    model = os.environ.get("EVAL_AWQ_HINT_MODEL", "").strip()
    if not model:
        model = "Qwen/Qwen2.5-1.5B-Instruct-AWQ"
    return (
        "If GPU memory is tight, set "
        f"EVAL_MODEL_NAME_OVERRIDE={model} for evaluation."
    )


def _is_cuda_memory_error(error: Exception) -> bool:
    text = str(error).lower()
    return (
        "out of memory" in text
        or "cuda error" in text
        or "cublas" in text
        or "no cuda gpus are available" in text
        or "cuda is not available" in text
    )


@dataclass
class _SimpleTextOutput:
    text: str
    input_token_count: int | None = None
    input_token_count_before_truncation: int | None = None
    generated_token_count: int | None = None
    max_new_tokens: int | None = None
    finish_reason: str | None = None
    relation_block_closed: bool | None = None


@dataclass
class _SimpleRequestOutput:
    outputs: list[_SimpleTextOutput]


class _StopOnRelationBlock:
    """Stop each batched sequence immediately after its closing relation tag."""

    def __init__(self, tokenizer: Any, prompt_width: int, batch_size: int) -> None:
        self.tokenizer = tokenizer
        self.prompt_width = int(prompt_width)
        self.finished = [False] * int(batch_size)
        self.generated_lengths: list[int | None] = [None] * int(batch_size)

    def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
        import torch

        del scores, kwargs
        for row_index in range(min(len(self.finished), int(input_ids.shape[0]))):
            if self.finished[row_index]:
                continue
            generated_ids = input_ids[row_index, self.prompt_width :]
            tail_text = self.tokenizer.decode(
                generated_ids[-32:].tolist(), skip_special_tokens=False
            )
            _, closed = trim_after_relation_block_close(tail_text)
            if closed:
                self.finished[row_index] = True
                self.generated_lengths[row_index] = int(generated_ids.shape[0])
        return torch.tensor(
            self.finished, dtype=torch.bool, device=input_ids.device
        )


def get_generation_metadata(request_output: Any) -> dict[str, Any]:
    """Return backend-neutral generation and truncation metadata."""
    outputs = getattr(request_output, "outputs", None) or []
    if not outputs:
        return {}
    output = outputs[0]
    metadata: dict[str, Any] = {}
    for key in (
        "input_token_count",
        "input_token_count_before_truncation",
        "generated_token_count",
        "max_new_tokens",
        "finish_reason",
        "relation_block_closed",
    ):
        value = getattr(output, key, None)
        if value is not None:
            metadata[key] = value

    prompt_token_ids = getattr(request_output, "prompt_token_ids", None)
    if "input_token_count" not in metadata and prompt_token_ids is not None:
        try:
            metadata["input_token_count"] = len(prompt_token_ids)
        except TypeError:
            pass
    token_ids = getattr(output, "token_ids", None)
    if "generated_token_count" not in metadata and token_ids is not None:
        try:
            metadata["generated_token_count"] = len(token_ids)
        except TypeError:
            pass

    max_new_tokens = metadata.get("max_new_tokens")
    if max_new_tokens is None:
        max_new_tokens = _bounded_max_new_tokens(default=128)
        metadata["max_new_tokens"] = max_new_tokens
    finish_reason = metadata.get("finish_reason")
    if finish_reason is not None:
        metadata["hit_max_new_tokens"] = finish_reason == "length"
    elif metadata.get("generated_token_count") is not None:
        metadata["hit_max_new_tokens"] = (
            int(metadata["generated_token_count"]) >= int(max_new_tokens)
        )
    return metadata


class _TransformersEngine:
    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        prior_padding_side = configure_left_padding(self.tokenizer)
        print(
            "[vllm_generator] decoder_only_padding "
            f"previous={prior_padding_side or 'unset'} effective=left",
            flush=True,
        )

    def _device(self):
        try:
            return next(self.model.parameters()).device
        except Exception:
            return getattr(self.model, "device", "cpu")

    def generate(
        self, prompts: Sequence[str], sampling_params: Any
    ) -> list[_SimpleRequestOutput]:
        import torch

        default_max_new_tokens = int(getattr(sampling_params, "max_tokens", 128) or 128)
        requested_new_tokens = _bounded_max_new_tokens(
            default=default_max_new_tokens
        )
        requested_input_tokens = normalize_requested_input_tokens(
            _dataset_env_int("EVAL_INPUT_MAX_TOKENS", 768)
        )
        context_budget = resolve_generation_budget(
            self.model,
            self.tokenizer,
            requested_input_tokens=requested_input_tokens,
            requested_new_tokens=requested_new_tokens,
            context_limit_override=_env_int("EVAL_MAX_MODEL_CONTEXT_TOKENS", 0),
        )
        max_new_tokens = int(context_budget["max_new_tokens"])
        input_max_tokens = int(context_budget["input_max_tokens"])
        print(
            "[vllm_generator] relation_generation_budget "
            f"context={context_budget['model_context_tokens']} "
            f"input={input_max_tokens} output={max_new_tokens} "
            f"requested_input={context_budget['requested_input_tokens']} "
            f"requested_output={context_budget['requested_new_tokens']} "
            f"source={context_budget['context_source']}",
            flush=True,
        )
        requested_generate_batch_size = max(
            1,
            _dataset_env_int("EVAL_TRANSFORMERS_GENERATE_BATCH_SIZE", 4),
        )
        adaptive_batch = _env_flag(
            "EVAL_TRANSFORMERS_ADAPTIVE_BATCH", default=True
        )
        empty_cache_every = max(0, _env_int("EVAL_EMPTY_CACHE_EVERY", 0))
        use_kv_cache = _eval_use_kv_cache()
        temperature = float(getattr(sampling_params, "temperature", 0.0) or 0.0)
        do_sample = temperature > 0
        if temperature <= 0:
            temperature = 1.0

        results: list[_SimpleRequestOutput] = []
        prompts_list = list(prompts)
        if _env_flag("RELATION_CHAT_TEMPLATE", default=False):
            prompts_list = [format_relation_chat_prompt(prompt, self.tokenizer) for prompt in prompts_list]
            print(f"[relation-chat] native_template=1 prompt_count={len(prompts_list)}", flush=True)
        total_chunks = max(
            1,
            (
                len(prompts_list) + requested_generate_batch_size - 1
            )
            // requested_generate_batch_size,
        )
        chunk_log_every = max(1, _env_int("EVAL_GENERATE_CHUNK_LOG_EVERY", 8))
        generation_start = time.time()
        chunk_idx = 0
        start = 0
        while start < len(prompts_list):
            chunk_idx += 1
            chunk_size = min(
                requested_generate_batch_size, len(prompts_list) - start
            )
            while True:
                chunk_prompts = prompts_list[start : start + chunk_size]
                if chunk_idx == 1 or chunk_idx % chunk_log_every == 0:
                    print(
                        "[vllm_generator] transformers_chunk_start "
                        f"chunk={chunk_idx}/{total_chunks} prompts={len(chunk_prompts)} "
                        f"elapsed={time.time() - generation_start:.1f}s",
                        flush=True,
                    )
                raw_input_token_counts: list[int] | None = None
                if _env_flag("EVAL_RECORD_GENERATION_DIAGNOSTICS", True):
                    raw_inputs = self.tokenizer(
                        chunk_prompts,
                        padding=False,
                        truncation=False,
                        add_special_tokens=True,
                    )
                    raw_input_token_counts = [
                        len(input_ids)
                        for input_ids in raw_inputs.get("input_ids", [])
                    ]
                model_inputs = self.tokenizer(
                    chunk_prompts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=input_max_tokens,
                )
                device = self._device()
                model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

                generation_kwargs = dict(
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    num_return_sequences=1,
                    pad_token_id=self.tokenizer.eos_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    use_cache=use_kv_cache,
                )
                if _env_flag("EVAL_RELATION_CONSTRAINED_DECODING", default=False):
                    # Derive IDs from exactly the model-visible, truncated input;
                    # never read labels or include IDs hidden beyond the context.
                    visible_contexts = self.tokenizer.batch_decode(
                        model_inputs["input_ids"], skip_special_tokens=True
                    )
                    constraint = RelationPrefixConstraint(
                        self.tokenizer, visible_contexts,
                        int(model_inputs["input_ids"].shape[1]), max_new_tokens,
                    )
                    generation_kwargs["prefix_allowed_tokens_fn"] = constraint
                    generation_kwargs["num_beams"] = 1
                    print(
                        "[relation-constraint] mode=typed_unique_xml "
                        f"prompts={len(visible_contexts)} "
                        f"candidate_pairs={sum(constraint.counts)}",
                        flush=True,
                    )
                relation_stop: _StopOnRelationBlock | None = None
                if _env_flag("EVAL_STOP_AT_RELATION_BLOCK", default=False):
                    from transformers import StoppingCriteriaList

                    relation_stop = _StopOnRelationBlock(
                        self.tokenizer,
                        int(model_inputs["input_ids"].shape[1]),
                        len(chunk_prompts),
                    )
                    generation_kwargs["stopping_criteria"] = StoppingCriteriaList(
                        [relation_stop]
                    )
                if do_sample:
                    generation_kwargs["temperature"] = temperature
                else:
                    _sanitize_greedy_generation_config(self.model)

                try:
                    with torch.inference_mode():
                        generated = self.model.generate(
                            **model_inputs, **generation_kwargs
                        )
                except Exception as error:
                    next_batch_size = max(1, chunk_size // 2)
                    if (
                        adaptive_batch
                        and next_batch_size < chunk_size
                        and _is_cuda_memory_error(error)
                    ):
                        print(
                            "[vllm_generator] reducing_transformers_batch "
                            f"from={chunk_size} to={next_batch_size} "
                            f"reason={type(error).__name__}",
                            flush=True,
                        )
                        if torch.cuda.is_available():
                            try:
                                torch.cuda.empty_cache()
                            except Exception:
                                pass
                        chunk_size = next_batch_size
                        continue
                    raise
                break

            # Decoder-only generation returns the left-padded prompt followed by
            # newly generated tokens. The padded width is shared by the batch;
            # slicing by each unpadded length would leak prompt tokens for every
            # sample shorter than the longest prompt in the chunk.
            input_width = int(model_inputs["input_ids"].shape[1])

            for idx in range(len(chunk_prompts)):
                generated_ids = generated[idx][input_width:]
                if (
                    relation_stop is not None
                    and relation_stop.generated_lengths[idx] is not None
                ):
                    generated_ids = generated_ids[
                        : relation_stop.generated_lengths[idx]
                    ]
                text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                text, relation_block_closed = trim_after_relation_block_close(text)
                generated_token_count = int(generated_ids.shape[0])
                eos_token_id = self.tokenizer.eos_token_id
                ended_with_eos = bool(
                    generated_token_count > 0
                    and eos_token_id is not None
                    and int(generated_ids[-1].item()) == int(eos_token_id)
                )
                finish_reason = (
                    "stop"
                    if ended_with_eos or relation_block_closed
                    else (
                        "length"
                        if generated_token_count >= max_new_tokens
                        else "unknown"
                    )
                )
                input_token_count = int(
                    model_inputs["attention_mask"][idx].sum().item()
                )
                results.append(
                    _SimpleRequestOutput(
                        outputs=[
                            _SimpleTextOutput(
                                text=text,
                                input_token_count=input_token_count,
                                input_token_count_before_truncation=(
                                    None
                                    if raw_input_token_counts is None
                                    else raw_input_token_counts[idx]
                                ),
                                generated_token_count=generated_token_count,
                                max_new_tokens=max_new_tokens,
                                finish_reason=finish_reason,
                                relation_block_closed=relation_block_closed,
                            )
                        ]
                    )
                )

            if (
                torch.cuda.is_available()
                and empty_cache_every > 0
                and (chunk_idx % empty_cache_every == 0 or chunk_idx == total_chunks)
            ):
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
            if (
                chunk_idx == 1
                or chunk_idx % chunk_log_every == 0
                or chunk_idx == total_chunks
            ):
                print(
                    "[vllm_generator] transformers_chunk_done "
                    f"chunk={chunk_idx}/{total_chunks} generated={len(results)}/{len(prompts_list)} "
                    f"elapsed={time.time() - generation_start:.1f}s",
                    flush=True,
                )
            start += chunk_size
        return results


def _is_missing_adapter_error(error: Exception) -> bool:
    text = str(error)
    return (
        "adapter_config.json" in text
        or "Repo id must be in the form 'repo_name' or 'namespace/repo_name'" in text
    )


def _adapter_exists(finetuned_model_dir: str | None) -> bool:
    if not finetuned_model_dir:
        return False
    return os.path.isfile(os.path.join(finetuned_model_dir, "adapter_config.json"))


def _sanitize_greedy_generation_config(model: Any) -> None:
    generation_config = getattr(model, "generation_config", None)
    if generation_config is None:
        return
    for attr, value in (
        ("do_sample", False),
        ("temperature", 1.0),
        ("top_p", 1.0),
        ("top_k", 50),
    ):
        if hasattr(generation_config, attr):
            try:
                setattr(generation_config, attr, value)
            except Exception:
                pass


def _build_transformers_engine(
    model_name: str,
    finetuned_model_dir: str | None,
    *,
    load_in_4bit_override: bool | None = None,
) -> _TransformersEngine:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    engine_start = time.time()
    print(
        "[vllm_generator] transformers_engine_init_start "
        f"model={model_name} adapter={finetuned_model_dir or 'none'} "
        f"HF_HOME={os.environ.get('HF_HOME', '')} TRANSFORMERS_CACHE={os.environ.get('TRANSFORMERS_CACHE', '')}",
        flush=True,
    )

    tokenizer_start = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    print(
        "[vllm_generator] tokenizer_ready "
        f"elapsed={time.time() - tokenizer_start:.1f}s total={time.time() - engine_start:.1f}s",
        flush=True,
    )

    force_device = os.environ.get("EVAL_TRANSFORMERS_DEVICE", "").strip().lower()
    require_gpu = _env_flag("EVAL_REQUIRE_GPU", default=True)
    if require_gpu and force_device == "cpu":
        raise RuntimeError(
            "EVAL_REQUIRE_GPU=1 but EVAL_TRANSFORMERS_DEVICE=cpu. "
            f"{_awq_hint()}"
        )
    use_cuda = torch.cuda.is_available() and force_device in {"cuda", "gpu"}
    if not force_device:
        use_cuda = torch.cuda.is_available()

    if require_gpu and not use_cuda:
        raise RuntimeError(
            "Evaluation requires CUDA GPU but no usable CUDA device is available. "
            f"{_awq_hint()}"
        )

    cpu_dtype_name = "n/a"
    cpu_threads = 0
    if use_cuda:
        if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
            torch_dtype = torch.bfloat16
        else:
            torch_dtype = torch.float16
        device_map = "auto"
    else:
        torch_dtype, cpu_dtype_name = _resolve_cpu_dtype(torch)
        cpu_threads = _configure_cpu_threads(torch)
        device_map = None

    from_pretrained_kwargs: dict[str, Any] = {
        "pretrained_model_name_or_path": model_name,
        "device_map": device_map,
        "trust_remote_code": True,
        "low_cpu_mem_usage": True,
    }
    requested_4bit = (
        _env_flag("EVAL_TRANSFORMERS_LOAD_IN_4BIT", True)
        if load_in_4bit_override is None
        else bool(load_in_4bit_override)
    )
    load_in_4bit = use_cuda and requested_4bit
    if load_in_4bit:
        try:
            from transformers import BitsAndBytesConfig

            from_pretrained_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
        except Exception:
            from_pretrained_kwargs["load_in_4bit"] = True
    try:
        if "dtype" in inspect.signature(AutoModelForCausalLM.from_pretrained).parameters:
            from_pretrained_kwargs["dtype"] = torch_dtype
        else:
            from_pretrained_kwargs["torch_dtype"] = torch_dtype
    except Exception:
        from_pretrained_kwargs["torch_dtype"] = torch_dtype
    # Paper execution is qualified with eager attention. Do not silently
    # select the installed loader's SDPA default during clinical inference.
    paper_run = os.environ.get("EVAL_PAPER_RUN_DIR", "").strip()
    if paper_run:
        from_pretrained_kwargs["attn_implementation"] = "eager"

    model_load_start = time.time()
    model = AutoModelForCausalLM.from_pretrained(**from_pretrained_kwargs)
    print(
        "[vllm_generator] model_ready "
        f"device_map={device_map} dtype={from_pretrained_kwargs.get('dtype', from_pretrained_kwargs.get('torch_dtype'))} "
        f"attention={getattr(model.config, '_attn_implementation', None)} "
        f"load_in_4bit={load_in_4bit} "
        f"cpu_dtype={cpu_dtype_name} cpu_threads={cpu_threads} "
        f"elapsed={time.time() - model_load_start:.1f}s total={time.time() - engine_start:.1f}s",
        flush=True,
    )

    if _adapter_exists(finetuned_model_dir):
        adapter_start = time.time()
        try:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, finetuned_model_dir)
            print(
                "[vllm_generator] adapter_loaded "
                f"path={finetuned_model_dir} elapsed={time.time() - adapter_start:.1f}s",
                flush=True,
            )
        except Exception as adapter_error:
            if _env_flag("EVAL_REQUIRE_ADAPTER", default=False):
                raise RuntimeError(
                    "The required LoRA adapter could not be loaded by the "
                    "transformers backend; refusing to score the base model."
                ) from adapter_error
            print(
                "Warning: failed to load PEFT adapter "
                f"{finetuned_model_dir} in transformers fallback: {adapter_error}"
            )

    if not use_cuda:
        try:
            model.to("cpu")
        except Exception:
            pass
    use_kv_cache = _eval_use_kv_cache()
    for generation_config in (
        getattr(model, "config", None),
        getattr(model, "generation_config", None),
    ):
        if generation_config is None:
            continue
        try:
            generation_config.use_cache = use_kv_cache
        except Exception:
            pass
    _sanitize_greedy_generation_config(model)
    model.eval()
    if paper_run and getattr(model.config, "_attn_implementation", None) != "eager":
        raise RuntimeError(
            "Paper evaluation loader did not retain qualified eager attention."
        )
    print(
        "[vllm_generator] transformers_engine_init_done "
        f"use_kv_cache={use_kv_cache} total_elapsed={time.time() - engine_start:.1f}s",
        flush=True,
    )
    return _TransformersEngine(model=model, tokenizer=tokenizer)


def _build_vllm_engine(model_name: str, finetuned_model_dir: str | None):
    try:
        from cyy_huggingface_toolbox.inference import (
            get_llm_engine as get_llm_engine_back,
        )
    except Exception as exc:
        if _env_flag("EVAL_DISABLE_VLLM", default=False):
            raise RuntimeError(
                "vLLM backend helper import failed while EVAL_DISABLE_VLLM=1; "
                "evaluation should use transformers backend only."
            ) from exc
        raise RuntimeError(
            "Failed to import vLLM backend helper. "
            "Ensure DISABLE_VLLM_IMPORT=0 when using vLLM. "
            f"{_awq_hint()}"
        ) from exc

    return get_llm_engine_back(
        pretrained_model_name_or_path=model_name,
        finetuned_model_dir=finetuned_model_dir,
        max_model_len=2048,
    )


def get_llm_engine(session: Session, finetuned_model_dir: str | None = None):
    model_name = session.config.model_config.model_name.removeprefix(
        "hugging_face_causal_lm_"
    )
    print(
        "[vllm_generator] get_llm_engine "
        f"base_model={model_name} adapter={finetuned_model_dir or 'none'}",
        flush=True,
    )
    require_adapter = _env_flag("EVAL_REQUIRE_ADAPTER", default=False)
    if require_adapter and not _adapter_exists(finetuned_model_dir):
        raise RuntimeError(
            "EVAL_REQUIRE_ADAPTER=1, but no valid adapter_config.json was resolved; "
            "refusing base-model evaluation."
        )
    model_name_override = os.environ.get("EVAL_MODEL_NAME_OVERRIDE", "").strip()
    if model_name_override:
        print(
            "Info: using EVAL_MODEL_NAME_OVERRIDE for evaluation model:",
            model_name_override,
        )
        model_name = model_name_override

    disable_vllm = _env_flag("EVAL_DISABLE_VLLM", default=False)
    if disable_vllm:
        print("Info: EVAL_DISABLE_VLLM=1, using transformers backend for evaluation.")
        return _build_transformers_engine(
            model_name=model_name, finetuned_model_dir=finetuned_model_dir
        )

    effective_finetuned_model_dir = finetuned_model_dir
    vllm_start = time.time()
    try:
        return _build_vllm_engine(
            model_name=model_name, finetuned_model_dir=effective_finetuned_model_dir
        )
    except Exception as first_error:
        print(
            "[vllm_generator] vllm_init_failed "
            f"elapsed={time.time() - vllm_start:.1f}s error={first_error}",
            flush=True,
        )
        if effective_finetuned_model_dir and _is_missing_adapter_error(first_error):
            if require_adapter:
                raise RuntimeError(
                    "The required PEFT adapter could not be loaded; refusing to "
                    "retry evaluation with the base model."
                ) from first_error
            print(
                "Warning: PEFT adapter missing or invalid under "
                f"{effective_finetuned_model_dir}; retrying with base model."
            )
            effective_finetuned_model_dir = None
            try:
                retry_start = time.time()
                return _build_vllm_engine(
                    model_name=model_name, finetuned_model_dir=None
                )
            except Exception as retry_error:
                print(
                    "[vllm_generator] vllm_base_retry_failed "
                    f"elapsed={time.time() - retry_start:.1f}s error={retry_error}",
                    flush=True,
                )
                hint = f" {_awq_hint()}" if _is_cuda_memory_error(retry_error) else ""
                print(
                    "Warning: vLLM base-model retry failed; "
                    f"falling back to transformers backend: {retry_error}{hint}"
                )
        else:
            hint = f" {_awq_hint()}" if _is_cuda_memory_error(first_error) else ""
            print(
                "Warning: vLLM engine initialization failed; "
                f"falling back to transformers backend: {first_error}{hint}"
            )

    fallback_load_in_4bit = _env_flag(
        "EVAL_TRANSFORMERS_FALLBACK_LOAD_IN_4BIT",
        _env_flag("EVAL_TRANSFORMERS_LOAD_IN_4BIT", True),
    )
    print(
        "[vllm_generator] transformers_fallback_config "
        f"load_in_4bit={int(fallback_load_in_4bit)} "
        f"device={os.environ.get('EVAL_TRANSFORMERS_DEVICE', 'auto')} "
        f"generate_batch_size={_dataset_env_int('EVAL_TRANSFORMERS_GENERATE_BATCH_SIZE', 4)}",
        flush=True,
    )
    return _build_transformers_engine(
        model_name=model_name,
        finetuned_model_dir=effective_finetuned_model_dir,
        load_in_4bit_override=fallback_load_in_4bit,
    )


def get_vllm_output(
    tester: Inferencer, engine: Any
) -> Generator[tuple[dict, Any]]:
    max_new_tokens = _bounded_max_new_tokens(default=128)
    if SamplingParams is not None:
        sampling_params = SamplingParams(
            n=1, max_tokens=max_new_tokens, temperature=0, min_tokens=1
        )
    else:
        sampling_params = SimpleNamespace(
            n=1, max_tokens=max_new_tokens, temperature=0, min_tokens=1
        )

    batch_log_every = max(1, _env_int("EVAL_BATCH_LOG_EVERY", 8))
    overall_start = time.time()
    batch_idx = 0
    yielded_outputs = 0
    for batch in tester.dataloader:
        batch_idx += 1
        batch_size = batch["batch_size"]
        if batch_idx == 1 or batch_idx % batch_log_every == 0:
            print(
                "[vllm_generator] batch_start "
                f"idx={batch_idx} batch_size={batch_size} yielded={yielded_outputs} "
                f"elapsed={time.time() - overall_start:.1f}s",
                flush=True,
            )
        batch_list: list[dict] = [{} for _ in range(batch_size)]
        for k, v in batch.items():
            if isinstance(v, list):
                for idx, a in enumerate(v):
                    batch_list[idx][k] = a

        batch_start = time.time()
        generated_list = engine.generate(batch["inputs"], sampling_params)
        for pair in zip(batch_list, generated_list, strict=False):
            yielded_outputs += 1
            yield pair
        if batch_idx == 1 or batch_idx % batch_log_every == 0:
            print(
                "[vllm_generator] batch_done "
                f"idx={batch_idx} yielded={yielded_outputs} batch_elapsed={time.time() - batch_start:.1f}s "
                f"elapsed={time.time() - overall_start:.1f}s",
                flush=True,
            )
