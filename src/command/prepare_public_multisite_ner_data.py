#!/usr/bin/env python3
from __future__ import annotations

import argparse
import io
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from datasets import Dataset, DatasetDict, get_dataset_config_names, load_dataset
from huggingface_hub import HfApi, hf_hub_download


DEFAULT_SITE1_NAME = "MEDMENTIONS_SITE"
DEFAULT_SITE2_NAME = "BC5CDR_SITE"
DEFAULT_SITE3_NAME = "JNLPBA_SITE"
DEFAULT_HOLDOUT_NAME = "MEDMENTIONS_HOLDOUT"

DEFAULT_SITE1_DATASET = "geraldamasi/medmentions-ner"
DEFAULT_SITE2_DATASET = "tner/bc5cdr"
DEFAULT_SITE3_DATASET = "commanderstrife/jnlpba"

NCBI_DISEASE_DATASET_KEYS = {"ncbi/ncbi_disease", "ncbi_disease"}
NCBI_DISEASE_CONLL_URLS = {
    "train": "https://github.com/spyysalo/ncbi-disease/raw/master/conll/train.tsv",
    "validation": "https://github.com/spyysalo/ncbi-disease/raw/master/conll/devel.tsv",
    "test": "https://github.com/spyysalo/ncbi-disease/raw/master/conll/test.tsv",
}

JNLPBA_DATASET_KEYS = {"commanderstrife/jnlpba", "jnlpba"}
JNLPBA_ARCHIVE_URLS = {
    "train": (
        "https://www.nactem.ac.uk/GENIA/current/Shared-tasks/JNLPBA/"
        "Train/Genia4ERtraining.tar.gz"
    ),
    "test": (
        "https://www.nactem.ac.uk/GENIA/current/Shared-tasks/JNLPBA/"
        "Evaluation/Genia4ERtest.tar.gz"
    ),
}

SCRIPTLESS_DATASET_ALIASES: dict[str, list[str]] = {
    # Official repo still relies on a dataset script in many environments.
    # These mirrors are auto-converted and scriptless.
    "ncbi/ncbi_disease": [
        "chintagunta85/ncbi_disease",
        "jablonkagroup/ncbi_disease",
    ],
    "ncbi_disease": [
        "chintagunta85/ncbi_disease",
        "jablonkagroup/ncbi_disease",
    ],
}

TARGET_CLASSES = ("problem", "treatment", "test", "drug")

LABEL_MAPPING_PROFILES = (
    "legacy_broad",
    "explicit_four_class",
    "clinical_grouped",
)

# Some public dataset mirrors expose integer tags without the ClassLabel
# metadata needed to decode them.  Keep these source mappings local and
# explicit so that a missing feature schema cannot silently turn every entity
# into a problem.
KNOWN_DATASET_LABEL_NAMES: dict[str, list[str]] = {
    "tner/bc5cdr": [
        "O",
        "B-Chemical",
        "B-Disease",
        "I-Disease",
        "I-Chemical",
    ],
    "commanderstrife/jnlpba": [
        "O",
        "B-GENE",
        "I-GENE",
        "B-CHEMICAL",
        "I-CHEMICAL",
        "B-DISEASE",
        "I-DISEASE",
        "B-DNA",
        "I-DNA",
        "B-RNA",
        "I-RNA",
        "B-CELL_LINE",
        "I-CELL_LINE",
        "B-CELL_TYPE",
        "I-CELL_TYPE",
        "B-PROTEIN",
        "I-PROTEIN",
        "B-SPECIES",
        "I-SPECIES",
    ],
}

EXPECTED_SOURCE_HINTS = {
    DEFAULT_SITE1_NAME: ("medmentions",),
    DEFAULT_SITE2_NAME: ("bc5cdr",),
    DEFAULT_SITE3_NAME: ("jnlpba",),
}

# This profile is intentionally conservative.  It is available for an
# explicit sensitivity analysis; the legacy profile remains the default so
# existing results are not changed implicitly.
EXPLICIT_FOUR_CLASS_MAP = {
    "disease": "problem",
    "disease or syndrome": "problem",
    "finding": "problem",
    "injury or poisoning": "problem",
    "mental or behavioral dysfunction": "problem",
    "neoplastic process": "problem",
    "pathologic function": "problem",
    "symptom": "problem",
    "chemical": "drug",
    "clinical drug": "drug",
    "pharmacologic substance": "drug",
    "biologically active substance": "drug",
    "diagnostic procedure": "test",
    "laboratory procedure": "test",
    "test": "test",
    "health care activity": "treatment",
    "surgical procedure": "treatment",
    "therapeutic or preventive procedure": "treatment",
    "therapy": "treatment",
    "treatment": "treatment",
}

# MedMentions contains many UMLS semantic types that are useful for ontology
# analysis but are not clinical problem, drug, test, or treatment entities.
# The grouped profile keeps the documented clinical types and leaves the
# remainder as O instead of silently assigning them to problem.  JNLPBA is
# handled separately below because its five source entity families are the
# site ontology rather than UMLS semantic types.
CLINICAL_GROUPED_PROBLEM_TYPES = {
    "acquired abnormality",
    "anatomical abnormality",
    "cell or molecular dysfunction",
    "congenital abnormality",
    "disease or syndrome",
    "finding",
    "injury or poisoning",
    "mental or behavioral dysfunction",
    "neoplastic process",
    "pathologic function",
    "sign or symptom",
}
CLINICAL_GROUPED_DRUG_TYPES = {
    "amino acid peptide or protein",
    "enzyme",
    "hormone",
    "immunologic factor",
    "lipid",
    "nucleic acid nucleoside or nucleotide",
    "receptor",
    "steroid",
    "vitamin",
}

_LABEL_NAMES_CACHE: dict[str, list[str] | None] = {}

PROBLEM_KEYWORDS = (
    "disease",
    "syndrome",
    "pathologic",
    "pathology",
    "symptom",
    "sign",
    "neoplastic",
    "injury",
    "poisoning",
    "abnormality",
    "dysfunction",
    "finding",
    "disorder",
    "condition",
    "problem",
)
TREATMENT_KEYWORDS = (
    "treatment",
    "therapy",
    "therapeutic",
    "preventive procedure",
    "health care activity",
    "rehabilitation procedure",
    "surgical procedure",
    "procedure",
    "intervention",
)
TEST_KEYWORDS = (
    "test",
    "diagnostic",
    "laboratory",
    "lab",
    "examination",
)
DRUG_KEYWORDS = (
    "drug",
    "chemical",
    "pharmacologic",
    "medication",
    "medicine",
    "antibiotic",
    "hormone",
    "enzyme",
    "vitamin",
    "substance",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a true public multi-site NER dataset from different source datasets "
            "and write repo-compatible files (tokens/tags/html)."
        )
    )
    parser.add_argument("--out_root", type=str, default="./sim_data")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--keep_empty_samples", action="store_true")
    parser.add_argument(
        "--label_mapping_profile",
        choices=LABEL_MAPPING_PROFILES,
        default="legacy_broad",
        help=(
            "legacy_broad preserves the historical fallback-to-problem rule; "
            "explicit_four_class maps only documented source labels."
        ),
    )
    parser.add_argument(
        "--allow_site_source_mismatch",
        action="store_true",
        help="Allow a site name such as JNLPBA_SITE to use another source dataset.",
    )
    parser.add_argument("--max_train_per_site", type=int, default=None)
    parser.add_argument("--max_test_per_site", type=int, default=None)

    parser.add_argument("--site1_name", type=str, default=DEFAULT_SITE1_NAME)
    parser.add_argument("--site2_name", type=str, default=DEFAULT_SITE2_NAME)
    parser.add_argument("--site3_name", type=str, default=DEFAULT_SITE3_NAME)
    parser.add_argument("--holdout_name", type=str, default=DEFAULT_HOLDOUT_NAME)

    parser.add_argument("--site1_dataset", type=str, default=DEFAULT_SITE1_DATASET)
    parser.add_argument("--site2_dataset", type=str, default=DEFAULT_SITE2_DATASET)
    parser.add_argument("--site3_dataset", type=str, default=DEFAULT_SITE3_DATASET)
    return parser.parse_args()


def _validate_site_source(
    site_name: str, dataset_name: str, allow_mismatch: bool
) -> None:
    expected = EXPECTED_SOURCE_HINTS.get(site_name)
    if not expected or allow_mismatch:
        return
    normalized = dataset_name.strip().lower()
    if any(hint in normalized for hint in expected):
        return
    expected_text = ", ".join(expected)
    raise RuntimeError(
        f"{site_name} must use a source containing [{expected_text}], "
        f"but received {dataset_name!r}. Rename the site or pass "
        "--allow_site_source_mismatch explicitly."
    )


def _load_dataset_once(dataset_name: str, trust_remote_code: bool) -> DatasetDict:
    normalized = dataset_name.strip().lower()
    if normalized in NCBI_DISEASE_DATASET_KEYS:
        return _load_ncbi_disease_from_conll_urls(dataset_name=dataset_name)
    if normalized in JNLPBA_DATASET_KEYS:
        return _load_jnlpba_from_official_archives(dataset_name=dataset_name)

    try:
        return _load_dataset_with_optional_config(
            dataset_name=dataset_name,
            trust_remote_code=trust_remote_code,
            config_name=None,
        )
    except ValueError as exc:
        message = str(exc).lower()
        if (
            "config name is missing" not in message
            and "please pick one among the available configs" not in message
            and "available configs" not in message
        ):
            raise
        return _load_dataset_with_best_config(
            dataset_name=dataset_name,
            trust_remote_code=trust_remote_code,
        )


def _load_text_from_url(url: str) -> str:
    with urlopen(url, timeout=60) as response:
        payload = response.read()
    return payload.decode("utf-8")


def _parse_conll_ner_text(raw_text: str, split_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    tokens: list[str] = []
    tags: list[str] = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            if tokens:
                records.append(
                    {"id": f"{split_name}-{len(records)}", "tokens": tokens, "ner_tags": tags}
                )
                tokens = []
                tags = []
            continue
        if line.startswith("#"):
            continue

        parts = line.split("\t")
        if len(parts) < 2:
            parts = line.split()
        if len(parts) < 2:
            continue

        token = parts[0].strip()
        tag = parts[-1].strip()
        if not token or token == "-DOCSTART-":
            continue
        if not tag:
            tag = "O"
        tokens.append(token)
        tags.append(tag)

    if tokens:
        records.append(
            {"id": f"{split_name}-{len(records)}", "tokens": tokens, "ner_tags": tags}
        )
    return records


def _load_ncbi_disease_from_conll_urls(dataset_name: str) -> DatasetDict:
    datasets_by_split: dict[str, Dataset] = {}
    for split_name, url in NCBI_DISEASE_CONLL_URLS.items():
        raw_text = _load_text_from_url(url=url)
        records = _parse_conll_ner_text(raw_text=raw_text, split_name=split_name)
        if not records:
            raise RuntimeError(f"{dataset_name}: parsed zero records for split '{split_name}'")
        datasets_by_split[split_name] = Dataset.from_list(records)

    print(
        "[warn] using built-in NCBI Disease CoNLL fallback loader "
        f"for {dataset_name}"
    )
    return DatasetDict(datasets_by_split)


def _normalize_jnlpba_tag(tag: str) -> str:
    normalized = tag.strip()
    if normalized in {"B-cell_line", "I-cell_line"}:
        return normalized.replace("cell_line", "CELL_LINE")
    if normalized in {"B-cell_type", "I-cell_type"}:
        return normalized.replace("cell_type", "CELL_TYPE")
    if normalized in {"B-protein", "I-protein"}:
        return normalized.replace("protein", "PROTEIN")
    return normalized


def _parse_jnlpba_iob2(raw_text: str, source_name: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    tokens: list[str] = []
    tags: list[str] = []

    def flush() -> None:
        if tokens:
            records.append(
                {
                    "id": f"{source_name}-{len(records)}",
                    "tokens": list(tokens),
                    "ner_tags": list(tags),
                }
            )
            tokens.clear()
            tags.clear()

    for raw_line in raw_text.splitlines():
        if raw_line.startswith("###MEDLINE:"):
            continue
        line = raw_line.strip()
        if not line:
            flush()
            continue
        parts = re.split(r"\s+", line, maxsplit=1)
        if len(parts) != 2:
            continue
        token, tag = parts
        if token:
            tokens.append(token)
            tags.append(_normalize_jnlpba_tag(tag))
    flush()
    return records


def _load_jnlpba_from_official_archives(dataset_name: str) -> DatasetDict:
    datasets_by_split: dict[str, Dataset] = {}
    for split_name, url in JNLPBA_ARCHIVE_URLS.items():
        with urlopen(url, timeout=120) as response:
            archive_bytes = response.read()
        records: list[dict[str, Any]] = []
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
            members = sorted(
                (
                    member
                    for member in archive.getmembers()
                    if member.isfile()
                    and Path(member.name).name.startswith("Genia4ER")
                    and member.name.endswith(".iob2")
                ),
                key=lambda item: item.name,
            )
            for member in members:
                extracted = archive.extractfile(member)
                if extracted is None:
                    continue
                records.extend(
                    _parse_jnlpba_iob2(
                        raw_text=extracted.read().decode("utf-8"),
                        source_name=Path(member.name).stem,
                    )
                )
        if not records:
            raise RuntimeError(
                f"{dataset_name}: official JNLPBA archive produced zero records "
                f"for split '{split_name}'"
            )
        datasets_by_split[split_name] = Dataset.from_list(records)

    print(
        "[warn] using the official GENIA JNLPBA archive loader for "
        f"{dataset_name}; the Hugging Face script is not executed"
    )
    return DatasetDict(datasets_by_split)


def _load_dataset_with_optional_config(
    dataset_name: str,
    trust_remote_code: bool,
    config_name: str | None,
) -> DatasetDict:
    kwargs: dict[str, Any] = {}
    if config_name:
        kwargs["name"] = config_name
    try:
        return load_dataset(
            dataset_name,
            trust_remote_code=trust_remote_code,
            **kwargs,
        )
    except TypeError:
        # Backward compatibility for old datasets versions without trust_remote_code.
        try:
            return load_dataset(dataset_name, **kwargs)
        except RuntimeError as exc:
            if "Dataset scripts are no longer supported" not in str(exc):
                raise
            return _load_dataset_from_repo_files(dataset_name=dataset_name)
    except RuntimeError as exc:
        if "Dataset scripts are no longer supported" not in str(exc):
            raise
        return _load_dataset_from_repo_files(dataset_name=dataset_name)


def _get_dataset_config_names_safe(
    dataset_name: str, trust_remote_code: bool
) -> list[str]:
    try:
        configs = get_dataset_config_names(
            dataset_name, trust_remote_code=trust_remote_code
        )
    except TypeError:
        configs = get_dataset_config_names(dataset_name)
    return [str(cfg) for cfg in configs]


def _ordered_config_candidates(config_names: list[str]) -> list[str]:
    if not config_names:
        return []
    ordered: list[str] = []
    seen: set[str] = set()

    def _append(candidate: str) -> None:
        if candidate in config_names and candidate not in seen:
            seen.add(candidate)
            ordered.append(candidate)

    for exact in ("raw_data", "raw", "default"):
        _append(exact)

    for keyword in ("raw", "ner", "bio"):
        for name in config_names:
            if keyword in name.lower():
                _append(name)

    for name in config_names:
        _append(name)
    return ordered


def _load_dataset_with_best_config(
    dataset_name: str,
    trust_remote_code: bool,
) -> DatasetDict:
    config_names = _get_dataset_config_names_safe(
        dataset_name=dataset_name,
        trust_remote_code=trust_remote_code,
    )
    ordered_configs = _ordered_config_candidates(config_names)
    if not ordered_configs:
        raise RuntimeError(f"{dataset_name}: no dataset configs available")

    errors: list[str] = []
    for config_name in ordered_configs:
        try:
            ds = _load_dataset_with_optional_config(
                dataset_name=dataset_name,
                trust_remote_code=trust_remote_code,
                config_name=config_name,
            )
            print(
                f"[warn] dataset config auto-selected: {dataset_name}/{config_name}"
            )
            return ds
        except Exception as exc:
            errors.append(f"{config_name}: {exc}")
            continue

    joined = "\n".join(errors)
    raise RuntimeError(
        f"{dataset_name}: failed to load all configs.\nattempts:\n{joined}"
    )


def _get_dataset_aliases(dataset_name: str) -> list[str]:
    probe_keys = [dataset_name]
    lowered = dataset_name.lower()
    if lowered not in probe_keys:
        probe_keys.append(lowered)
    if "/" in lowered:
        short = lowered.split("/", 1)[1]
        if short not in probe_keys:
            probe_keys.append(short)

    aliases: list[str] = []
    seen: set[str] = set()
    for key in probe_keys:
        for alias in SCRIPTLESS_DATASET_ALIASES.get(key, []):
            if alias not in seen:
                seen.add(alias)
                aliases.append(alias)
    return aliases


def _load_dataset(dataset_name: str, trust_remote_code: bool) -> DatasetDict:
    candidates = [dataset_name]
    for alias in _get_dataset_aliases(dataset_name):
        if alias not in candidates:
            candidates.append(alias)

    errors: list[str] = []
    for candidate in candidates:
        try:
            ds = _load_dataset_once(
                dataset_name=candidate,
                trust_remote_code=trust_remote_code,
            )
            ds = _ensure_train_and_eval_splits(ds=ds, dataset_name=candidate)
            if candidate != dataset_name:
                print(
                    "[warn] dataset fallback applied: "
                    f"{dataset_name} -> {candidate}"
                )
            return ds
        except Exception as exc:
            errors.append(f"{candidate}: {exc}")
            continue

    joined = "\n".join(errors)
    raise RuntimeError(
        "Failed to load dataset with all candidates.\n"
        f"requested={dataset_name}\n"
        f"attempts:\n{joined}"
    )


def _ensure_train_and_eval_splits(ds: DatasetDict, dataset_name: str) -> DatasetDict:
    split_names = list(ds.keys())
    if not split_names:
        raise RuntimeError(f"{dataset_name}: loaded dataset has no splits")

    has_eval = any(name in split_names for name in ("validation", "test", "dev", "eval"))
    if has_eval or len(split_names) >= 2:
        return ds

    only_split = split_names[0]
    base_split = ds[only_split]
    if len(base_split) < 2:
        raise RuntimeError(
            f"{dataset_name}: cannot synthesize eval split from '{only_split}' (<2 samples)"
        )
    split_ds = base_split.train_test_split(test_size=0.2, seed=13)
    print(
        "[warn] dataset has a single split; synthesized train/test from "
        f"{dataset_name}:{only_split}"
    )
    return DatasetDict({"train": split_ds["train"], "test": split_ds["test"]})


def _infer_split_from_filename(filename: str) -> str | None:
    lowered = filename.lower()
    if "train" in lowered:
        return "train"
    if any(key in lowered for key in ("validation", "valid", "dev")):
        return "validation"
    if "test" in lowered:
        return "test"
    return None


def _infer_loader_from_filename(filename: str) -> tuple[str, dict[str, Any]] | None:
    lowered = filename.lower()
    if lowered.endswith(".parquet"):
        return "parquet", {}
    if lowered.endswith(".jsonl") or lowered.endswith(".json"):
        return "json", {}
    if lowered.endswith(".tsv"):
        return "csv", {"delimiter": "\t"}
    if lowered.endswith(".csv"):
        return "csv", {}
    return None


def _extract_label_names_from_json_obj(obj: Any) -> list[str] | None:
    if isinstance(obj, list) and obj and all(isinstance(v, str) for v in obj):
        return [v.strip() for v in obj if str(v).strip()]
    if not isinstance(obj, dict):
        return None

    for key in ("labels", "label_names", "tag_names"):
        value = obj.get(key, None)
        if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
            return [v.strip() for v in value if str(v).strip()]

    for key in ("id2label", "id_to_label", "id2tag", "id_to_tag"):
        value = obj.get(key, None)
        if isinstance(value, dict) and value:
            pairs: list[tuple[int, str]] = []
            for k, v in value.items():
                try:
                    idx = int(k)
                except Exception:
                    continue
                if isinstance(v, str) and v.strip():
                    pairs.append((idx, v.strip()))
            if pairs:
                return [v for _, v in sorted(pairs, key=lambda t: t[0])]

    for key in ("label2id", "label_to_id", "tag2id", "tag_to_id"):
        value = obj.get(key, None)
        if isinstance(value, dict) and value:
            pairs: list[tuple[int, str]] = []
            for k, v in value.items():
                if not isinstance(k, str):
                    continue
                try:
                    idx = int(v)
                except Exception:
                    continue
                if k.strip():
                    pairs.append((idx, k.strip()))
            if pairs:
                return [v for _, v in sorted(pairs, key=lambda t: t[0])]

    return None


def _extract_label_names_from_text(content: str) -> list[str] | None:
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    if not lines:
        return None

    id_mapping: dict[int, str] = {}
    plain_labels: list[str] = []
    for line in lines:
        if line.startswith("#"):
            continue
        parts = line.replace("\t", " ").split()
        if len(parts) >= 2 and parts[0].isdigit():
            idx = int(parts[0])
            label = " ".join(parts[1:]).strip()
            if label:
                id_mapping[idx] = label
            continue
        plain_labels.append(line)

    if id_mapping:
        return [label for _, label in sorted(id_mapping.items(), key=lambda t: t[0])]
    if plain_labels:
        return plain_labels
    return None


def _candidate_label_files(repo_files: list[str]) -> list[str]:
    preferred_basenames = (
        "labels.txt",
        "label.txt",
        "tag.txt",
        "tags.txt",
        "ner_tags.txt",
        "label2id.json",
        "id2label.json",
        "labels.json",
    )
    candidates: list[str] = []
    seen: set[str] = set()

    for basename in preferred_basenames:
        for path in repo_files:
            if path.lower().endswith(f"/{basename}") or path.lower() == basename:
                if path not in seen:
                    seen.add(path)
                    candidates.append(path)

    for path in repo_files:
        lowered = path.lower()
        if not (
            lowered.endswith(".txt")
            or lowered.endswith(".json")
            or lowered.endswith(".jsonl")
        ):
            continue
        if "label" not in lowered and "tag" not in lowered:
            continue
        if path not in seen:
            seen.add(path)
            candidates.append(path)

    return candidates


def _load_label_names_from_repo(dataset_name: str) -> list[str] | None:
    if dataset_name in _LABEL_NAMES_CACHE:
        return _LABEL_NAMES_CACHE[dataset_name]

    api = HfApi()
    repo_files = api.list_repo_files(repo_id=dataset_name, repo_type="dataset")
    for filename in _candidate_label_files(repo_files):
        try:
            local_path = hf_hub_download(
                repo_id=dataset_name,
                repo_type="dataset",
                filename=filename,
            )
        except Exception:
            continue
        path = Path(local_path)
        try:
            if path.suffix.lower() in {".json", ".jsonl"}:
                text = path.read_text(encoding="utf-8")
                obj = json.loads(text)
                names = _extract_label_names_from_json_obj(obj)
            else:
                text = path.read_text(encoding="utf-8")
                names = _extract_label_names_from_text(text)
        except Exception:
            names = None
        if names:
            _LABEL_NAMES_CACHE[dataset_name] = names
            return names

    _LABEL_NAMES_CACHE[dataset_name] = None
    return None


def _infer_generic_label_names_from_split(split: Any, tag_field: str) -> list[str] | None:
    tag_counter: Counter[int] = Counter()
    for row in split:
        raw_tags = row.get(tag_field, None) if isinstance(row, dict) else None
        if not isinstance(raw_tags, list):
            continue
        for value in raw_tags:
            if isinstance(value, int):
                tag_counter[value] += 1
    if not tag_counter:
        return None

    max_id = max(tag_counter.keys())
    o_id = max(tag_counter.items(), key=lambda kv: kv[1])[0]
    names = [f"B-UNK_{i}" for i in range(max_id + 1)]
    if 0 <= o_id < len(names):
        names[o_id] = "O"
    return names


def _load_dataset_from_repo_files(dataset_name: str) -> DatasetDict:
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=dataset_name, repo_type="dataset")
    split_files: dict[str, str] = {}
    unsplit_files: list[str] = []

    for filename in repo_files:
        loader_info = _infer_loader_from_filename(filename)
        if loader_info is None:
            continue
        split = _infer_split_from_filename(filename)
        if split is None:
            unsplit_files.append(filename)
            continue
        if split not in split_files:
            split_files[split] = filename

    if "train" not in split_files:
        if not unsplit_files:
            raise RuntimeError(
                f"{dataset_name}: cannot locate train data files in repo for scriptless loading"
            )
        split_files["train"] = unsplit_files.pop(0)
    if not any(split in split_files for split in ("validation", "test")) and unsplit_files:
        split_files["test"] = unsplit_files.pop(0)

    datasets_by_split: dict[str, Any] = {}
    for split, filename in split_files.items():
        loader_info = _infer_loader_from_filename(filename)
        assert loader_info is not None
        loader_name, loader_kwargs = loader_info
        local_path = hf_hub_download(
            repo_id=dataset_name,
            repo_type="dataset",
            filename=filename,
        )
        one_split = load_dataset(
            loader_name,
            data_files={split: local_path},
            **loader_kwargs,
        )[split]
        datasets_by_split[split] = one_split

    if "train" not in datasets_by_split:
        raise RuntimeError(f"{dataset_name}: scriptless loader produced no train split")

    if not any(split in datasets_by_split for split in ("validation", "test")):
        train_ds = datasets_by_split["train"]
        if len(train_ds) < 2:
            raise RuntimeError(
                f"{dataset_name}: unable to synthesize test split from train (<2 samples)"
            )
        split_ds = train_ds.train_test_split(test_size=0.2, seed=13)
        datasets_by_split["train"] = split_ds["train"]
        datasets_by_split["test"] = split_ds["test"]

    return DatasetDict(datasets_by_split)


def _normalize_label_text(label: str) -> str:
    lowered = label.strip().lower().replace("_", " ").replace("-", " ")
    lowered = " ".join(lowered.split())
    return lowered


def _parse_bio_label(label: str) -> tuple[str, str]:
    clean = label.strip()
    if clean == "O":
        return "O", "O"
    if clean.startswith("B-") or clean.startswith("I-"):
        return clean[:1], clean[2:].strip()
    if clean.startswith("B_") or clean.startswith("I_"):
        return clean[:1], clean[2:].strip()
    return "B", clean


def _classify_to_target_class(
    raw_semantic: str,
    mapping_profile: str = "legacy_broad",
    dataset_name: str | None = None,
) -> tuple[str | None, str]:
    semantic = _normalize_label_text(raw_semantic)
    if not semantic:
        return None, "empty"
    if mapping_profile in {"explicit_four_class", "clinical_grouped"}:
        target = EXPLICIT_FOUR_CLASS_MAP.get(semantic)
        if target is not None:
            return target, "explicit"
        if mapping_profile == "clinical_grouped":
            normalized_dataset = (dataset_name or "").strip().lower()
            if normalized_dataset in JNLPBA_DATASET_KEYS:
                return "problem", "site_ontology"
            if semantic in CLINICAL_GROUPED_PROBLEM_TYPES:
                return "problem", "grouped"
            if semantic in CLINICAL_GROUPED_DRUG_TYPES:
                return "drug", "grouped"
        return None, "unmapped"
    if any(key in semantic for key in TEST_KEYWORDS):
        return "test", "keyword"
    if any(key in semantic for key in TREATMENT_KEYWORDS):
        return "treatment", "keyword"
    if any(key in semantic for key in DRUG_KEYWORDS):
        return "drug", "keyword"
    if any(key in semantic for key in PROBLEM_KEYWORDS):
        return "problem", "keyword"
    # Fallback for NER corpora with entity taxonomies outside our target ontology
    # (e.g., gene/protein/cell labels): keep entities by mapping to "problem".
    return "problem", "fallback"


def _map_to_target_class(
    raw_semantic: str,
    mapping_profile: str = "legacy_broad",
    dataset_name: str | None = None,
) -> str | None:
    return _classify_to_target_class(
        raw_semantic=raw_semantic,
        mapping_profile=mapping_profile,
        dataset_name=dataset_name,
    )[0]


def _find_tag_field(row: dict[str, Any]) -> str | None:
    for candidate in ("ner_tags", "tags", "labels", "bio_tags"):
        value = row.get(candidate, None)
        if isinstance(value, list):
            return candidate
    return None


def _extract_label_names(ds: DatasetDict, split_name: str, tag_field: str) -> list[str] | None:
    try:
        feature = ds[split_name].features[tag_field]
    except Exception:
        return None
    names = getattr(feature, "names", None)
    if isinstance(names, list):
        return names
    inner = getattr(feature, "feature", None)
    names = getattr(inner, "names", None)
    if isinstance(names, list):
        return names
    return None


def _decode_raw_tags(
    raw_tags: list[Any],
    label_names: list[str] | None,
    fallback_label_names: list[str] | None = None,
    dataset_name: str | None = None,
) -> list[str]:
    if not raw_tags:
        return []
    if isinstance(raw_tags[0], str):
        return [str(tag) for tag in raw_tags]
    effective_label_names = label_names if label_names is not None else fallback_label_names
    if effective_label_names is None:
        raise RuntimeError(
            "Integer tags detected but label names are unavailable. "
            f"dataset={dataset_name or 'unknown'}"
        )
    decoded: list[str] = []
    for tag in raw_tags:
        if isinstance(tag, int) and 0 <= tag < len(effective_label_names):
            decoded.append(effective_label_names[tag])
        else:
            decoded.append("O")
    return decoded


def _convert_tags_to_target(
    decoded_tags: list[str],
    mapping_profile: str = "legacy_broad",
    mapping_stats: dict[str, Any] | None = None,
    dataset_name: str | None = None,
) -> list[str]:
    mapped: list[str | None] = []
    for decoded in decoded_tags:
        prefix, semantic = _parse_bio_label(decoded)
        if prefix == "O":
            mapped.append(None)
            continue
        target, reason = _classify_to_target_class(
            raw_semantic=semantic,
            mapping_profile=mapping_profile,
            dataset_name=dataset_name,
        )
        if mapping_stats is not None:
            raw_counts = mapping_stats.setdefault("raw_label_counts", Counter())
            raw_counts[_normalize_label_text(semantic)] += 1
            mapped_counts = mapping_stats.setdefault("mapped_label_counts", Counter())
            if target is not None:
                mapped_counts[target] += 1
            reason_counts = mapping_stats.setdefault("mapping_reason_counts", Counter())
            reason_counts[reason] += 1
        mapped.append(target)

    target_tags: list[str] = []
    prev_class: str | None = None
    for target in mapped:
        if target is None:
            target_tags.append("O")
            prev_class = None
            continue
        bio = "I" if prev_class == target else "B"
        target_tags.append(f"{bio}-{target}")
        prev_class = target
    return target_tags


def _render_html(tokens: list[str], tags: list[str]) -> str:
    parts: list[str] = []
    open_label: str | None = None
    for token, tag in zip(tokens, tags, strict=True):
        if tag == "O":
            if open_label is not None:
                parts.append("</span>")
                open_label = None
            parts.append(token)
            continue
        prefix, label = tag.split("-", 1)
        if open_label is None:
            parts.append(f'<span class="{label}">')
            open_label = label
        elif prefix == "B" or open_label != label:
            parts.append("</span>")
            parts.append(f'<span class="{label}">')
            open_label = label
        parts.append(token)
    if open_label is not None:
        parts.append("</span>")
    return " ".join(parts)


def _convert_row(
    row: dict[str, Any],
    label_names: list[str] | None,
    tag_field: str,
    keep_empty_samples: bool,
    fallback_label_names: list[str] | None = None,
    dataset_name: str | None = None,
    mapping_profile: str = "legacy_broad",
    mapping_stats: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    tokens = row.get("tokens", None)
    raw_tags = row.get(tag_field, None)
    if not isinstance(tokens, list) or not isinstance(raw_tags, list):
        return None
    if len(tokens) != len(raw_tags):
        return None
    text_tokens = [str(token) for token in tokens]
    decoded = _decode_raw_tags(
        raw_tags=raw_tags,
        label_names=label_names,
        fallback_label_names=fallback_label_names,
        dataset_name=dataset_name,
    )
    target_tags = _convert_tags_to_target(
        decoded_tags=decoded,
        mapping_profile=mapping_profile,
        mapping_stats=mapping_stats,
        dataset_name=dataset_name,
    )
    if not keep_empty_samples and all(tag == "O" for tag in target_tags):
        return None
    html = _render_html(tokens=text_tokens, tags=target_tags)
    return {"tokens": text_tokens, "tags": target_tags, "html": html}


def _get_split_candidates(ds: DatasetDict) -> tuple[list[str], list[str]]:
    split_names = list(ds.keys())
    train_candidates = [s for s in ("train", "training") if s in split_names]
    if not train_candidates:
        train_candidates = split_names[:1]
    eval_candidates: list[str] = []
    for candidate in ("validation", "test", "dev", "eval"):
        if candidate in split_names and candidate not in train_candidates:
            eval_candidates.append(candidate)
    for name in split_names:
        if name not in train_candidates and name not in eval_candidates:
            eval_candidates.append(name)
    return train_candidates, eval_candidates


def _convert_split(
    ds: DatasetDict,
    split_name: str,
    keep_empty_samples: bool,
    dataset_name: str | None = None,
    mapping_profile: str = "legacy_broad",
    mapping_stats: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    split = ds[split_name]
    if len(split) == 0:
        return []
    first = split[0]
    if not isinstance(first, dict):
        return []
    tag_field = _find_tag_field(first)
    if tag_field is None:
        raise RuntimeError(f"Could not find tag field in split '{split_name}'")
    label_names = _extract_label_names(ds=ds, split_name=split_name, tag_field=tag_field)
    fallback_label_names = KNOWN_DATASET_LABEL_NAMES.get(
        dataset_name.strip().lower() if dataset_name else ""
    )
    if label_names is None:
        if fallback_label_names is None and dataset_name:
            dataset_candidates = [dataset_name] + _get_dataset_aliases(dataset_name)
            for dataset_candidate in dataset_candidates:
                fallback_label_names = _load_label_names_from_repo(
                    dataset_name=dataset_candidate
                )
                if fallback_label_names is not None:
                    break
        if fallback_label_names is None:
            fallback_label_names = _infer_generic_label_names_from_split(
                split=split, tag_field=tag_field
            )
        if fallback_label_names is not None:
            print(
                "[warn] label names unavailable from dataset features; "
                f"using fallback labels for {dataset_name or 'unknown'}:{split_name}"
            )
    converted: list[dict[str, Any]] = []
    for row in split:
        one = _convert_row(
            row=row,
            label_names=label_names,
            tag_field=tag_field,
            keep_empty_samples=keep_empty_samples,
            fallback_label_names=fallback_label_names,
            dataset_name=dataset_name,
            mapping_profile=mapping_profile,
            mapping_stats=mapping_stats,
        )
        if one is not None:
            converted.append(one)
    return converted


def _slice_records(records: list[dict[str, Any]], max_records: int | None) -> list[dict[str, Any]]:
    if max_records is None or max_records < 0:
        return records
    return records[:max_records]


def _split_for_site_and_holdout(
    records: list[dict[str, Any]], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if len(records) < 2:
        return records, records
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    pivot = len(shuffled) // 2
    site_records = shuffled[:pivot]
    holdout_records = shuffled[pivot:]
    if not site_records:
        site_records = holdout_records
    if not holdout_records:
        holdout_records = site_records
    return site_records, holdout_records


def _save_json(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False)


def _counter_dict(value: Any) -> dict[str, int]:
    if not isinstance(value, Counter):
        return {}
    return {str(key): int(count) for key, count in value.items()}


def _present_target_classes(records: list[dict[str, Any]]) -> set[str]:
    present: set[str] = set()
    for record in records:
        for tag in record.get("tags", []):
            if tag != "O" and "-" in tag:
                present.add(tag.split("-", 1)[1])
    return present


def main() -> None:
    args = _parse_args()
    out_root = Path(args.out_root).expanduser().resolve()
    ner_train_dir = out_root / "NER_data" / "train"
    ner_test_dir = out_root / "NER_data" / "test"

    site_configs = [
        {"name": args.site1_name, "dataset": args.site1_dataset},
        {"name": args.site2_name, "dataset": args.site2_dataset},
        {"name": args.site3_name, "dataset": args.site3_dataset},
    ]

    train_written: dict[str, int] = {}
    test_written: dict[str, int] = {}
    dataset_meta: dict[str, Any] = {}
    label_counter = Counter()
    pending_writes: list[tuple[Path, list[dict[str, Any]]]] = []

    holdout_records: list[dict[str, Any]] = []

    for index, cfg in enumerate(site_configs):
        site_name = cfg["name"]
        dataset_name = cfg["dataset"]
        _validate_site_source(
            site_name=site_name,
            dataset_name=dataset_name,
            allow_mismatch=bool(args.allow_site_source_mismatch),
        )
        ds = _load_dataset(dataset_name=dataset_name, trust_remote_code=bool(args.trust_remote_code))
        train_candidates, eval_candidates = _get_split_candidates(ds=ds)
        if not train_candidates:
            raise RuntimeError(f"{dataset_name}: no train split found")
        if not eval_candidates:
            raise RuntimeError(f"{dataset_name}: no eval/test split found")

        train_split = train_candidates[0]
        mapping_stats: dict[str, Any] = {}
        train_records = _convert_split(
            ds=ds,
            split_name=train_split,
            keep_empty_samples=bool(args.keep_empty_samples),
            dataset_name=dataset_name,
            mapping_profile=args.label_mapping_profile,
            mapping_stats=mapping_stats,
        )
        train_records = _slice_records(train_records, args.max_train_per_site)
        if not train_records:
            raise RuntimeError(f"{dataset_name}: train conversion produced zero records")

        # Evaluation split selection:
        # site1 uses first eval split, holdout uses second if available.
        # if only one eval split exists, split it into site-test and holdout halves.
        eval_records_site: list[dict[str, Any]]
        eval_records_holdout: list[dict[str, Any]] = []
        eval_first = eval_candidates[0]
        eval_records_first = _convert_split(
            ds=ds,
            split_name=eval_first,
            keep_empty_samples=bool(args.keep_empty_samples),
            dataset_name=dataset_name,
            mapping_profile=args.label_mapping_profile,
            mapping_stats=mapping_stats,
        )
        if not eval_records_first:
            raise RuntimeError(f"{dataset_name}:{eval_first} conversion produced zero records")

        if index == 0:
            if len(eval_candidates) >= 2:
                eval_second = eval_candidates[1]
                eval_records_second = _convert_split(
                    ds=ds,
                    split_name=eval_second,
                    keep_empty_samples=bool(args.keep_empty_samples),
                    dataset_name=dataset_name,
                    mapping_profile=args.label_mapping_profile,
                    mapping_stats=mapping_stats,
                )
                if not eval_records_second:
                    eval_records_site, eval_records_holdout = _split_for_site_and_holdout(
                        records=eval_records_first, seed=args.seed + 701
                    )
                else:
                    eval_records_site = eval_records_first
                    eval_records_holdout = eval_records_second
            else:
                eval_records_site, eval_records_holdout = _split_for_site_and_holdout(
                    records=eval_records_first, seed=args.seed + 701
                )
            holdout_records = eval_records_holdout
        else:
            eval_records_site = eval_records_first

        eval_records_site = _slice_records(eval_records_site, args.max_test_per_site)
        if not eval_records_site:
            raise RuntimeError(f"{dataset_name}: site test split produced zero records")

        present_classes = _present_target_classes(train_records + eval_records_site)
        if site_name == DEFAULT_SITE2_NAME:
            required_classes = {"problem", "drug"}
            missing_classes = sorted(required_classes - present_classes)
            if missing_classes:
                raise RuntimeError(
                    f"{site_name} conversion produced no required target classes "
                    f"{missing_classes}; check source label metadata for {dataset_name}."
                )

        pending_writes.append((ner_train_dir / f"{site_name}.json", train_records))
        pending_writes.append((ner_test_dir / f"{site_name}.json", eval_records_site))
        train_written[site_name] = len(train_records)
        test_written[site_name] = len(eval_records_site)

        for record in train_records + eval_records_site:
            for tag in record["tags"]:
                if tag != "O":
                    label_counter[tag.split("-", 1)[1]] += 1

        normalized_dataset_name = dataset_name.strip().lower()
        source_provenance: dict[str, Any] = {
            "loader": "huggingface_datasets",
        }
        if normalized_dataset_name in JNLPBA_DATASET_KEYS:
            source_provenance = {
                "loader": "official_genia_archives",
                "urls": dict(JNLPBA_ARCHIVE_URLS),
            }
        elif normalized_dataset_name in NCBI_DISEASE_DATASET_KEYS:
            source_provenance = {
                "loader": "official_ncbi_conll_urls",
                "urls": dict(NCBI_DISEASE_CONLL_URLS),
            }

        dataset_meta[site_name] = {
            "dataset": dataset_name,
            "source_provenance": source_provenance,
            "train_split": train_split,
            "eval_splits": eval_candidates,
            "mapping_profile": args.label_mapping_profile,
            "present_target_classes": sorted(present_classes),
            "mapping_stats": {
                "raw_label_counts": _counter_dict(
                    mapping_stats.get("raw_label_counts")
                ),
                "mapped_label_counts": _counter_dict(
                    mapping_stats.get("mapped_label_counts")
                ),
                "mapping_reason_counts": _counter_dict(
                    mapping_stats.get("mapping_reason_counts")
                ),
            },
        }

    holdout_records = _slice_records(holdout_records, args.max_test_per_site)
    if not holdout_records:
        raise RuntimeError(
            "Holdout conversion produced zero records. "
            "Please choose another site1 dataset or disable strict filtering."
        )
    pending_writes.append((ner_test_dir / f"{args.holdout_name}.json", holdout_records))
    test_written[args.holdout_name] = len(holdout_records)
    for record in holdout_records:
        for tag in record["tags"]:
            if tag != "O":
                label_counter[tag.split("-", 1)[1]] += 1

    for path, records in pending_writes:
        _save_json(path, records)

    summary = {
        "profile": "PUBLIC",
        "target_classes": list(TARGET_CLASSES),
        "label_mapping_profile": args.label_mapping_profile,
        "site_source_validation": {
            "enabled": not bool(args.allow_site_source_mismatch),
            "allow_site_source_mismatch": bool(args.allow_site_source_mismatch),
        },
        "out_root": str(out_root),
        "train_files": [f"train/{cfg['name']}.json" for cfg in site_configs],
        "test_files": [f"test/{cfg['name']}.json" for cfg in site_configs]
        + [f"test/{args.holdout_name}.json"],
        "sites": dataset_meta,
        "holdout_name": args.holdout_name,
        "holdout_source_dataset": args.site1_dataset,
        "train_counts": train_written,
        "test_counts": test_written,
        "entity_label_counts": dict(label_counter),
        "dropped_empty_samples": not bool(args.keep_empty_samples),
    }
    summary_path = out_root / "NER_data" / "public_data_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("[done] prepared public multi-site NER data")
    print("train files:", summary["train_files"])
    print("test files :", summary["test_files"])
    print("train counts:", summary["train_counts"])
    print("test counts :", summary["test_counts"])
    print("entity label counts:", summary["entity_label_counts"])
    print("summary:", summary_path)


if __name__ == "__main__":
    main()
