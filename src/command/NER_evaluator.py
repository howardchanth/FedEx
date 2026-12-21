from __future__ import annotations
import argparse
import copy
import functools
import logging
import os
import sys
import json
import shutil
import uuid
import time
from pathlib import Path

import numpy as np


def _normalize_cuda_visible_devices_for_mig() -> None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw or "MIG-" not in raw:
        return
    tokens = [token.strip() for token in raw.split(",") if token.strip()]
    if not tokens:
        return
    normalized = ",".join(str(idx) for idx in range(len(tokens)))
    os.environ["CUDA_VISIBLE_DEVICES"] = normalized
    print(
        f"[NER_evaluator] normalized MIG CUDA_VISIBLE_DEVICES to {normalized}",
        file=sys.stderr,
    )


_normalize_cuda_visible_devices_for_mig()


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


def _patch_torch_inductor_compat() -> None:
    try:
        import torch._inductor.ir as inductor_ir
    except Exception:
        return
    if not hasattr(inductor_ir, "get_free_symbols"):
        def get_free_symbols(expr):
            return getattr(expr, "free_symbols", set())
        inductor_ir.get_free_symbols = get_free_symbols
    if not hasattr(inductor_ir, "get_symbolic_inputs"):
        def get_symbolic_inputs(expr):
            symbolic_inputs = getattr(expr, "symbolic_inputs", None)
            if symbolic_inputs is not None:
                return symbolic_inputs
            return ()
        inductor_ir.get_symbolic_inputs = get_symbolic_inputs
    if not hasattr(inductor_ir, "gm_original_output_strides"):
        def gm_original_output_strides(*args, **kwargs):
            return ()
        inductor_ir.gm_original_output_strides = gm_original_output_strides


_patch_torch_inductor_compat()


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

os.environ["NO_TOKENIZER_TRANSFORMS"] = "1"
try:
    import cyy_huggingface_toolbox  # noqa: F401
except ImportError:
    pass
from cyy_naive_lib import save_json
from cyy_naive_lib.log import log_warning, set_level
from cyy_preprocessing_pipeline.parsing import approximately_match_tokens
from cyy_torch_toolbox import MachineLearningPhase
from distributed_learning_simulation import Session
from NER_evaluation.html_form import html2bio
from NER_evaluation.metric import get_metrics
from NER_evaluation.token_classification import process_batch
from util import get_tester

project_path = os.path.join(os.path.dirname(__file__), "..", "..")
sys.path.insert(0, project_path)
import src.method  # noqa: F401


def get_finetune_dir(
    zero_shot: bool, session: Session, worker_index: int | None = None
) -> str | None:
    if zero_shot:
        return None

    def _resolve_adapter_dir(path: Path) -> Path | None:
        if not path.exists() or not path.is_dir():
            return None
        if (path / "adapter_config.json").is_file():
            return path
        for adapter_config in sorted(path.glob("**/adapter_config.json")):
            if adapter_config.is_file():
                return adapter_config.parent
        return None

    candidates: list[Path] = []
    adapter_override = os.environ.get("EVAL_LORA_ADAPTER_DIR", "").strip()
    if adapter_override:
        candidates.append(Path(adapter_override).expanduser())
    if worker_index is not None:
        assert worker_index < session.config.worker_number
        candidates.append(Path(session.worker_dir(worker_index=worker_index)) / "SFTTrainer")
    candidates.append(Path(session.server_dir) / "SFTTrainer")

    session_root = Path(session.server_dir).parent
    if worker_index is None:
        candidates.extend(sorted(session_root.glob("worker_*/SFTTrainer")))
    candidates.extend(
        [
            Path(session.server_dir) / "aggregated_model",
            Path(session.server_dir),
            session_root / "server",
            session_root,
        ]
    )

    seen: set[str] = set()
    searched: list[str] = []
    for candidate in candidates:
        key = str(candidate.resolve()) if candidate.exists() else str(candidate)
        if key in seen:
            continue
        seen.add(key)
        searched.append(key)
        adapter_dir = _resolve_adapter_dir(candidate)
        if adapter_dir is not None:
            return str(adapter_dir)

    log_warning(
        "No valid LoRA adapter found (missing adapter_config.json). "
        "Using base model for evaluation until adapter checkpoint exists. searched=%s",
        ", ".join(searched[:8]),
    )
    return None


def _prepare_session_dir_for_evaluation(
    session_dir: Path, output_dir: str | None = None
) -> Path:
    round_record_path = session_dir / "server" / "round_record.json"
    if round_record_path.is_file():
        return session_dir

    config_path = session_dir / "server" / "config.pkl"
    if not config_path.is_file():
        return session_dir

    shadow_root_override = os.environ.get("EVAL_SHADOW_SESSION_ROOT", "").strip()
    if shadow_root_override:
        shadow_root = Path(shadow_root_override).expanduser().resolve()
    else:
        shadow_root = session_dir.parent / ".session_eval_shadow"
    shadow_dir = shadow_root / f"shadow_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    (shadow_dir / "server").mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, shadow_dir / "server" / "config.pkl")
    with open(shadow_dir / "server" / "round_record.json", "w", encoding="utf8") as f:
        json.dump(
            {"0": {"interim_placeholder": True, "note": "synthetic for evaluator bootstrap"}},
            f,
        )

    for name in ("SFTTrainer",):
        source = session_dir / "server" / name
        if source.exists():
            target = shadow_dir / "server" / name
            try:
                os.symlink(source, target, target_is_directory=source.is_dir())
            except Exception:
                if source.is_dir():
                    shutil.copytree(source, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(source, target)

    for optional_name in ("aggregated_model",):
        source = session_dir / "server" / optional_name
        if source.exists():
            target = shadow_dir / "server" / optional_name
            try:
                os.symlink(source, target, target_is_directory=source.is_dir())
            except Exception:
                if source.is_dir():
                    shutil.copytree(source, target, dirs_exist_ok=True)
                else:
                    shutil.copy2(source, target)

    for worker_dir in sorted(session_dir.glob("worker_*")):
        if not worker_dir.is_dir():
            continue
        target = shadow_dir / worker_dir.name
        try:
            os.symlink(worker_dir, target, target_is_directory=True)
        except Exception:
            shutil.copytree(worker_dir, target, dirs_exist_ok=True)

    log_warning(
        "round_record.json missing under %s; using temporary shadow session dir %s "
        "(placeholder round metadata only; no synthetic test_accuracy injected)",
        session_dir,
        shadow_dir,
    )
    return shadow_dir


def _env_int(name: str, default: int) -> int:
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value)
    except Exception:
        return default
    return parsed


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


if __name__ == "__main__":
    set_level(logging.INFO)
    logger = logging.getLogger("NER_evaluator")
    parser = argparse.ArgumentParser(
        prog="Analyze NER result",
    )
    parser.add_argument("--session_dir", help="session dir", type=str, required=True)
    parser.add_argument(
        "--pretrained_model_dir", help="session dir", type=str, default=None
    )
    parser.add_argument("--test_file", help="test file", type=str, default=None)
    parser.add_argument(
        "--debug_file", help="contain debug info", type=str, default=None
    )
    parser.add_argument(
        "--skipped_tags", help="tags to skip evaluation", type=str, default=None
    )
    parser.add_argument(
        "--zero_shot", help="use pretrained model", type=bool, default=False
    )
    parser.add_argument(
        "--parse_gt_html", help="parsing gt html into tags", type=bool, default=False
    )
    parser.add_argument(
        "--worker_index", help="evaluate worker", type=int, default=None
    )
    parser.add_argument(
        "--sample_size", help="randomly sample from test_file", type=int, default=None
    )
    parser.add_argument(
        "--sample_times", help="times to sample from test_file", type=int, default=None
    )
    parser.add_argument(
        "--output_dir", help="dir to save results", type=str, default=None
    )
    parser.add_argument(
        "--sample_output_dir", help="dir to save sample results", type=str, default=None
    )
    args = parser.parse_args()

    assert not (args.zero_shot and args.worker_index is not None)
    eval_boot_start = time.time()
    session_dir = Path(args.session_dir).expanduser().resolve()
    assert session_dir.is_dir(), str(session_dir)
    canonical_tags: set[str] = set()
    skipped_tags: set[str] = set()
    if args.skipped_tags is not None:
        skipped_tags = set(args.skipped_tags.split(" "))

    prepared_session_dir = _prepare_session_dir_for_evaluation(
        session_dir=session_dir, output_dir=args.output_dir
    )
    logger.info(
        "profile stage=prepare_session_dir elapsed=%.1fs session_dir=%s",
        time.time() - eval_boot_start,
        prepared_session_dir,
    )
    session_load_start = time.time()
    session = Session(session_dir=prepared_session_dir)
    logger.info(
        "profile stage=session_load elapsed=%.1fs total=%.1fs",
        time.time() - session_load_start,
        time.time() - eval_boot_start,
    )
    use_llm = session.config.model_config.model_name.startswith(
        "hugging_face_causal_lm_"
    )
    if args.pretrained_model_dir is not None:
        assert use_llm, session.config.model_config.model_name
        assert os.path.exists(args.pretrained_model_dir), args.pretrained_model_dir
        log_warning(
            "The fine-tuned LLM is %s, the specified LLM is %s, ensure that they are the same",
            session.config.model_config.model_name.removeprefix(
                "hugging_face_causal_lm_"
            ),
            args.pretrained_model_dir,
        )
        pretrained_model_dir = os.path.abspath(args.pretrained_model_dir)
        session.config.model_config.model_name = (
            f"hugging_face_causal_lm_{args.pretrained_model_dir}"
        )
    if args.sample_times is not None:
        assert args.sample_size is not None

    tester_build_start = time.time()
    tester, labels = get_tester(
        session=session, data_file=args.test_file, for_language_modeling=use_llm
    )
    logger.info(
        "profile stage=tester_ready elapsed=%.1fs total=%.1fs",
        time.time() - tester_build_start,
        time.time() - eval_boot_start,
    )
    labels = copy.deepcopy(labels)
    canonical_tags = copy.deepcopy(labels)
    labels = sorted(labels)
    canonical_tags.remove("O")
    canonical_tags = {
        tag.removeprefix("I-").removeprefix("B-") for tag in canonical_tags
    }
    if skipped_tags:
        canonical_tags = canonical_tags - skipped_tags
    assert canonical_tags
    full_test_len = len(
        tester.dataset_collection.get_dataset_util(phase=MachineLearningPhase.Test)
    )
    logger.info("canonical_tags=%s skipped_tags=%s", sorted(canonical_tags), skipped_tags)
    sample_times = 1 if args.sample_times is None else args.sample_times
    if sample_times <= 0:
        raise ValueError(f"sample_times must be > 0, got {sample_times}")
    sample_seed = _env_int("EVAL_SAMPLE_SEED", -1)
    if sample_seed < 0:
        sample_seed = None
    logger.info(
        "evaluation_start test_file=%s samples=%d use_llm=%s output_dir=%s sample_size=%s sample_times=%s sample_seed=%s",
        args.test_file,
        full_test_len,
        use_llm,
        args.output_dir,
        args.sample_size,
        args.sample_times,
        sample_seed,
    )
    progress_every_samples = max(1, _env_int("EVAL_PROGRESS_EVERY_SAMPLES", 8))
    vllm_engine = None
    finetuned_model_dir: str | None = None
    dataset_name = Path(args.test_file).stem
    for sample_idx in range(sample_times):
        prediction: list[list[str]] = []
        ground_tags: list[list[str]] = []
        sample_start = time.time()
        generation_diagnostics = {
            "outputs": 0,
            "input_truncated_outputs": 0,
            "output_limit_outputs": 0,
            "input_token_total": 0,
            "input_token_total_before_truncation": 0,
            "generated_token_total": 0,
            "generated_token_max": 0,
        }
        if args.sample_size is not None:
            requested_sample_size = int(args.sample_size)
            if requested_sample_size <= 0:
                raise ValueError(
                    f"sample_size must be > 0, got {requested_sample_size}"
                )
            test_len = len(
                tester.dataset_collection.get_dataset_util(phase=MachineLearningPhase.Test)
            )
            if test_len <= 0:
                raise RuntimeError("No test samples available for evaluation.")
            effective_sample_size = min(requested_sample_size, test_len)
            if effective_sample_size < requested_sample_size:
                log_warning(
                    "sample_size=%d exceeds dataset size=%d; clamping to full dataset.",
                    requested_sample_size,
                    test_len,
                )
            if effective_sample_size < test_len:
                rng_seed = None if sample_seed is None else sample_seed + sample_idx
                rng = np.random.default_rng(rng_seed)
                indices = rng.choice(
                    list(range(test_len)), size=effective_sample_size, replace=False
                ).tolist()
                tester.mutable_dataset_collection.set_subset(
                    phase=MachineLearningPhase.Test, indices=set(indices)
                )
            else:
                tester.mutable_dataset_collection.set_subset(
                    phase=MachineLearningPhase.Test, indices=set(range(test_len))
                )
            logger.info(
                "sample_idx=%d using sample_size=%d/%d sample_seed=%s",
                sample_idx,
                effective_sample_size,
                test_len,
                None if sample_seed is None else sample_seed + sample_idx,
            )

        previous_dataset_name = os.environ.get("EVAL_DATASET_NAME")
        os.environ["EVAL_DATASET_NAME"] = dataset_name

        if use_llm:
            from vllm_generator import (
                get_generation_metadata,
                get_llm_engine,
                get_vllm_output,
            )

            if finetuned_model_dir is None:
                finetuned_model_dir = get_finetune_dir(
                    zero_shot=args.zero_shot,
                    session=session,
                    worker_index=args.worker_index,
                )

            if vllm_engine is None:
                engine_init_start = time.time()
                logger.info(
                    "sample_idx=%d llm_engine_init_start model_override=%s adapter_dir=%s",
                    sample_idx,
                    os.environ.get("EVAL_MODEL_NAME_OVERRIDE", "").strip() or "none",
                    finetuned_model_dir or "none",
                )
                vllm_engine = get_llm_engine(
                    session=session, finetuned_model_dir=finetuned_model_dir
                )
                logger.info(
                    "sample_idx=%d llm_engine_init_done elapsed=%.1fs",
                    sample_idx,
                    time.time() - engine_init_start,
                )

            backend_name = (
                "transformers"
                if os.environ.get("EVAL_DISABLE_VLLM", "").strip().lower()
                in {"1", "true", "yes", "on"}
                else "vllm"
            )
            llm_start = time.time()
            expected_outputs = len(
                tester.dataset_collection.get_dataset_util(
                    phase=MachineLearningPhase.Test
                )
            )
            logger.info(
                "sample_idx=%d generation_start backend=%s expected_outputs=%d progress_every=%d",
                sample_idx,
                backend_name,
                expected_outputs,
                progress_every_samples,
            )
            generated_count = 0
            first_output_elapsed: float | None = None
            for idx, (sample, generated_text) in enumerate(
                get_vllm_output(tester=tester, engine=vllm_engine)
            ):
                generated_count += 1
                metadata = get_generation_metadata(generated_text)
                generation_diagnostics["outputs"] += 1
                input_token_count = metadata.get("input_token_count")
                input_token_count_before_truncation = metadata.get(
                    "input_token_count_before_truncation"
                )
                generated_token_count = metadata.get("generated_token_count")
                if input_token_count is not None:
                    generation_diagnostics["input_token_total"] += int(
                        input_token_count
                    )
                if input_token_count_before_truncation is not None:
                    generation_diagnostics[
                        "input_token_total_before_truncation"
                    ] += int(input_token_count_before_truncation)
                    if int(input_token_count_before_truncation) > int(
                        input_token_count or 0
                    ):
                        generation_diagnostics["input_truncated_outputs"] += 1
                if generated_token_count is not None:
                    generated_token_count = int(generated_token_count)
                    generation_diagnostics["generated_token_total"] += (
                        generated_token_count
                    )
                    generation_diagnostics["generated_token_max"] = max(
                        generation_diagnostics["generated_token_max"],
                        generated_token_count,
                    )
                if metadata.get("hit_max_new_tokens"):
                    generation_diagnostics["output_limit_outputs"] += 1
                if first_output_elapsed is None:
                    first_output_elapsed = time.time() - llm_start
                    logger.info(
                        "sample_idx=%d first_output_ready elapsed=%.1fs",
                        sample_idx,
                        first_output_elapsed,
                    )
                if (
                    generated_count == 1
                    or generated_count % progress_every_samples == 0
                    or generated_count == expected_outputs
                ):
                    logger.info(
                        "sample_idx=%d generation_progress processed=%d/%d elapsed=%.1fs",
                        sample_idx,
                        generated_count,
                        expected_outputs,
                        time.time() - llm_start,
                    )
                out_text = generated_text.outputs[0].text
                tags = sample["tags"]
                assert tags
                tokens = sample["tokens"]
                if args.parse_gt_html:
                    assert "html" in sample
                    parsed_gt_tokens = html2bio(
                        html=sample["html"], canonical_tags=canonical_tags
                    )
                    tags = []
                    tokens = []
                    for t in parsed_gt_tokens:
                        if isinstance(t, str):
                            tokens.append(t)
                            tags.append("O")
                        else:
                            tokens += t[0]
                            tags += t[1]

                predicated_tokens = html2bio(
                    html=out_text, canonical_tags=canonical_tags
                )
                tmp_predicated_tags = approximately_match_tokens(
                    tokens, predicated_tokens
                )
                predicated_tags = [
                    t if t is not None else "O" for t in tmp_predicated_tags
                ]
                assert len(predicated_tags) == len(tags)
                prediction.append(predicated_tags)
                ground_tags.append(tags)

                if args.sample_output_dir is not None:
                    assert args.sample_times in (None, 1)
                    metrics = get_metrics(
                        ground_tags=[tags],
                        prediction=[predicated_tags],
                        canonical_tags=canonical_tags,
                    )
                    lenient_f1 = metrics["lenient"]["unified_class"]["f1-score"]
                    strict_f1 = metrics["strict"]["unified_class"]["f1-score"]

                    os.makedirs(args.sample_output_dir, exist_ok=True)
                    with open(
                        os.path.join(
                            args.sample_output_dir,
                            f"{idx}_{lenient_f1}_{strict_f1}.txt",
                        ),
                        "w",
                        encoding="utf8",
                    ) as debug_f:
                        debug_f.write("input <<<<<<<<<<<<<<\n")
                        joined_tokens = " ".join(tokens)
                        if "inputs" in sample:
                            joined_tokens = sample["inputs"]
                        debug_f.write(f"{joined_tokens}\n")
                        debug_f.write("ground_out html ==============\n")
                        if "html" in sample:
                            debug_f.write(f"{sample['html']}\n")
                        else:
                            debug_f.write(f"{sample['output']}\n")
                        debug_f.write("predicated_out >>>>>>>>>>>>>>\n")
                        debug_f.write(f"{out_text}\n")
                        # debug_f.write("ground_out ==============\n")
                        # assert tags
                        # joined_tags = " ".join(tags)
                        # debug_f.write(f"{joined_tags}\n")
                        # debug_f.write("parsed_predicated_out >>>>>>>>>>>>>>\n")
                        # predicated_out_text: list[str] = []
                        # for t in predicated_tokens:
                        #     if isinstance(t, str):
                        #         predicated_out_text.append(t)
                        #     else:
                        #         predicated_out_text += t[0]
                        # out_text = " ".join(predicated_out_text)
            logger.info(
                "sample_idx=%d generation_done outputs=%d elapsed=%.1fs",
                sample_idx,
                generated_count,
                time.time() - llm_start,
            )
        else:
            if not args.zero_shot:
                assert args.worker_index is None
                tester.model_util.load_parameters(session.get_last_model_parameters())
            tester.process_sample_output(
                functools.partial(
                    process_batch, ground_tags, prediction, skipped_tags, labels
                )
            )
        if previous_dataset_name is None:
            os.environ.pop("EVAL_DATASET_NAME", None)
        else:
            os.environ["EVAL_DATASET_NAME"] = previous_dataset_name
        metrics = get_metrics(
            ground_tags=ground_tags,
            prediction=prediction,
            canonical_tags=canonical_tags,
        )
        metrics.setdefault("extra", {})[
            "generation_diagnostics"
        ] = generation_diagnostics
        metrics["extra"]["generation_quality"] = {
            "status": (
                "truncated"
                if generation_diagnostics["input_truncated_outputs"]
                or generation_diagnostics["output_limit_outputs"]
                else "complete"
            ),
            "input_truncation_rate": (
                generation_diagnostics["input_truncated_outputs"]
                / generation_diagnostics["outputs"]
                if generation_diagnostics["outputs"]
                else 0.0
            ),
            "output_limit_rate": (
                generation_diagnostics["output_limit_outputs"]
                / generation_diagnostics["outputs"]
                if generation_diagnostics["outputs"]
                else 0.0
            ),
        }
        if args.output_dir:
            assert os.path.isdir(args.output_dir), args.output_dir
            save_json(
                metrics, os.path.join(args.output_dir, f"metrics_{sample_idx}.json")
            )
        strict_f1 = metrics.get("strict", {}).get("unified_class", {}).get("f1-score")
        lenient_f1 = metrics.get("lenient", {}).get("unified_class", {}).get("f1-score")
        accuracy = metrics.get("extra", {}).get("accuracy")
        logger.info(
            "sample_idx=%d metrics strict_f1=%s lenient_f1=%s accuracy=%s "
            "input_truncated=%d output_limit=%d elapsed=%.1fs",
            sample_idx,
            strict_f1,
            lenient_f1,
            accuracy,
            generation_diagnostics["input_truncated_outputs"],
            generation_diagnostics["output_limit_outputs"],
            time.time() - sample_start,
        )
        if _env_bool("EVAL_FAIL_ON_OUTPUT_TRUNCATION") and generation_diagnostics[
            "output_limit_outputs"
        ]:
            raise RuntimeError(
                "Evaluation output reached max_new_tokens for "
                f"{generation_diagnostics['output_limit_outputs']} output(s)."
            )
        if _env_bool("EVAL_FAIL_ON_INPUT_TRUNCATION") and generation_diagnostics[
            "input_truncated_outputs"
        ]:
            raise RuntimeError(
                "Evaluation input was truncated for "
                f"{generation_diagnostics['input_truncated_outputs']} output(s)."
            )
