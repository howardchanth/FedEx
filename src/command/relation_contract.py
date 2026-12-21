"""Small, dependency-free helpers for the medical relation format contract."""

from __future__ import annotations

import copy
import html
import re
from collections.abc import Mapping
from pathlib import Path
from string import Formatter
from typing import Any


RELATION_LABELS = ("problem_drug", "problem_treatment", "problem_test")
_SENTENCE_BREAKS = {".", "!", "?", ";", ":"}
RELATION_OUTPUT_MARKER = "### Output Text:\n"
_RELATION_TAG_START = re.compile(r"<relation\b", re.IGNORECASE)
_RELATION_TAG = re.compile(
    r"<relation\b([^>]*?)(?:/\s*>|>\s*</relation\s*>)",
    re.IGNORECASE | re.DOTALL,
)
_ATTRIBUTE = re.compile(
    r"([A-Za-z_:][A-Za-z0-9_.:-]*)\s*=\s*([\"'])(.*?)\2",
    re.DOTALL,
)


def validate_relation_prompt_template(
    template: str, *, for_evaluation: bool
) -> None:
    """Fail fast when relation prompts hide entity IDs or expose gold targets.

    The relation records store the entity-marked note in ``input``/``html`` and
    the unmarked token list in ``tokens``. Relation labels refer to the
    ``data-entity-id`` values, so a prompt based on ``space_join_tokens`` is
    not a valid relation-extraction input.
    """
    fields: set[str] = set()
    try:
        for _, field_name, _, _ in Formatter().parse(template):
            if field_name:
                root = field_name.split(".", 1)[0].split("[", 1)[0]
                fields.add(root)
    except ValueError as error:
        raise ValueError("invalid relation prompt template") from error

    if "input" not in fields:
        raise ValueError("relation prompt must include the entity-marked {input} field")
    if "space_join_tokens" in fields:
        raise ValueError(
            "relation prompt cannot use {space_join_tokens}; it omits entity IDs"
        )
    if for_evaluation:
        gold_fields = fields & {"output", "relations", "entities", "html", "tags", "target", "label"}
        if gold_fields:
            raise ValueError(
                "relation evaluation prompt contains gold-target fields: "
                + ",".join(sorted(gold_fields))
            )
    elif "output" not in fields:
        raise ValueError("relation training prompt must include the {output} target field")


def render_entity_marked_context(
    tokens: list[str], entities: list[Mapping[str, Any]]
) -> str:
    """Keep all entity-bearing sentences, preserving their original entity IDs.

    Relation candidates are defined within one sentence. Removing sentences
    without a marked entity therefore shortens the input without consulting
    the gold relation labels or dropping any entity that those labels can
    reference. ``...`` separates retained, nonadjacent sentences.
    """
    if not isinstance(tokens, list) or not tokens:
        raise ValueError("relation context requires a nonempty token list")
    if not isinstance(entities, list) or not entities:
        raise ValueError("relation context requires a nonempty entity list")

    sentence_ids: list[int] = []
    sentence_id = 0
    for token in tokens:
        sentence_ids.append(sentence_id)
        if token in _SENTENCE_BREAKS:
            sentence_id += 1

    included_sentences: set[int] = set()
    starts: dict[int, tuple[int, str]] = {}
    ends: dict[int, int] = {}
    spans: list[tuple[int, int]] = []
    for entity_id, entity in enumerate(entities):
        start = int(entity["start"])
        end = int(entity["end"])
        label = str(entity["type"])
        if start < 0 or end <= start or end > len(tokens):
            raise ValueError("relation entity span is outside the token sequence")
        if sentence_ids[start] != sentence_ids[end - 1]:
            raise ValueError("relation entity span crosses a sentence boundary")
        if any(start < other_end and other_start < end for other_start, other_end in spans):
            raise ValueError("overlapping relation entity spans are unsupported")
        starts[start] = (entity_id, label)
        ends[end - 1] = entity_id
        spans.append((start, end))
        included_sentences.add(sentence_ids[start])

    rendered: list[str] = []
    prior_sentence: int | None = None
    for index, token in enumerate(tokens):
        current_sentence = sentence_ids[index]
        if current_sentence not in included_sentences:
            continue
        if prior_sentence is not None and current_sentence != prior_sentence:
            rendered.append(" ... ")
        if index in starts:
            entity_id, label = starts[index]
            rendered.append(
                f'<span class="{html.escape(label)}" data-entity-id="{entity_id}">'
            )
        rendered.append(html.escape(str(token)))
        if index in ends:
            rendered.append("</span>")
        if index + 1 < len(tokens) and sentence_ids[index + 1] == current_sentence:
            rendered.append(" ")
        prior_sentence = current_sentence
    return "".join(rendered)


def split_relation_prompt_completion(
    formatted_text: str, target: str
) -> tuple[str, str, bool]:
    """Separate the gold completion from a formatted training example.

    Evaluation prompts have no output marker and are returned unchanged. For
    training prompts, the inline template target must exactly match the
    authoritative structured target; otherwise training fails closed.
    """
    text = str(formatted_text)
    completion = str(target).strip()
    if not completion:
        raise ValueError("relation completion cannot be empty")
    marker_index = text.rfind(RELATION_OUTPUT_MARKER)
    if marker_index < 0:
        return text, completion, False
    prompt_end = marker_index + len(RELATION_OUTPUT_MARKER)
    inline_completion = text[prompt_end:].strip()
    if inline_completion != completion:
        raise ValueError(
            "formatted relation target does not match the structured relation label"
        )
    return text[:prompt_end], completion, True


def render_relation_output(relations: list[Mapping[str, Any]]) -> str:
    """Render the compact ``<relations>`` target used by training."""
    relation_tags = "".join(
        f'<relation type="{html.escape(str(relation["type"]))}" '
        f'head="{int(relation["head"])}" tail="{int(relation["tail"])}"></relation>'
        for relation in relations
    )
    return f"<relations>{relation_tags}</relations>"


def relation_target_from_record(record: Any) -> tuple[bool, Any]:
    """Build the compact training target from the authoritative relation list.

    Some existing relation files were generated with ``output`` containing the
    entire entity-marked note followed by the relation block.  Reusing that
    field makes the model spend its output budget copying the note and can
    truncate the relation tags.  The structured ``relations`` field is the
    source of truth, so render it directly for both old and new records.
    """
    if isinstance(record, dict) and "relations" in record:
        relations = record["relations"]
        if not isinstance(relations, list):
            raise TypeError("relation records must contain a list-valued 'relations' field")
        return True, render_relation_output(relations)
    return False, None


def validate_relation_adapter(
    adapter_dir: str | None,
    *,
    expected_adapter_dir: str | None = None,
    required: bool = False,
) -> dict[str, Any]:
    """Validate and describe the adapter selected for relation evaluation."""
    adapter_path = Path(adapter_dir).expanduser() if adapter_dir else None
    has_config = bool(adapter_path and (adapter_path / "adapter_config.json").is_file())
    has_weights = bool(
        adapter_path
        and any(
            (adapter_path / name).is_file()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        )
    )
    expected = expected_adapter_dir.strip() if expected_adapter_dir else ""
    matches_expected = None
    if expected and adapter_path:
        matches_expected = Path(expected).expanduser().resolve() == adapter_path.resolve()
    if required and not (has_config and has_weights):
        raise RuntimeError(
            "A valid LoRA adapter is required, but the resolved adapter is missing "
            "adapter_config.json or adapter weights."
        )
    if required and expected and matches_expected is not True:
        raise RuntimeError(
            "The resolved LoRA adapter does not match the expected adapter path."
        )
    return {
        "required": required,
        "resolved": adapter_path is not None,
        "valid_config": has_config,
        "valid_weights": has_weights,
        "matches_expected_adapter": matches_expected,
        "adapter_dir": str(adapter_path.resolve()) if adapter_path else None,
    }


def parse_relation_output(
    text: str,
) -> tuple[set[tuple[str, int, int]], dict[str, int]]:
    """Parse supported relation tags and return privacy-safe format counters.

    A tag is counted as valid when it has an allowed relation type and
    nonnegative integer entity indices.  Counters contain no generated text.
    """
    output = text or ""
    candidates = len(list(_RELATION_TAG_START.finditer(output)))
    parsed: set[tuple[str, int, int]] = set()
    valid_tags = 0
    unknown_types = 0
    for match in _RELATION_TAG.finditer(output):
        raw_attributes = match.group(1)
        attributes: dict[str, str] = {}
        offset = 0
        malformed_attributes = False
        while offset < len(raw_attributes):
            while offset < len(raw_attributes) and raw_attributes[offset].isspace():
                offset += 1
            if offset == len(raw_attributes):
                break
            attribute = _ATTRIBUTE.match(raw_attributes, offset)
            if attribute is None:
                malformed_attributes = True
                break
            key = attribute.group(1).lower()
            if key in attributes:
                malformed_attributes = True
                break
            attributes[key] = html.unescape(attribute.group(3))
            offset = attribute.end()
        if malformed_attributes or set(attributes) not in (
            {"type", "head", "tail"},
            {"label", "head", "tail"},
        ):
            continue
        relation_type = attributes.get("type", attributes.get("label"))
        if relation_type not in RELATION_LABELS:
            if relation_type is not None:
                unknown_types += 1
            continue
        try:
            head = int(attributes["head"])
            tail = int(attributes["tail"])
        except (KeyError, TypeError, ValueError):
            continue
        if head < 0 or tail < 0:
            continue
        parsed.add((relation_type, head, tail))
        valid_tags += 1

    counters = {
        "relation_tag_candidates": candidates,
        "valid_relation_tag_count": valid_tags,
        "malformed_relation_tag_count": max(0, candidates - valid_tags),
        "unknown_relation_type_count": unknown_types,
        "relation_container_closed_count": int(
            re.search(r"</relations\s*>", output, re.IGNORECASE) is not None
        ),
    }
    return parsed, counters


def empty_generation_diagnostics() -> dict[str, int]:
    """Create aggregate-only counters for one evaluated dataset."""
    return {
        "outputs": 0,
        "empty_output_count": 0,
        "outputs_without_valid_relation_tags": 0,
        "relation_tag_candidates": 0,
        "valid_relation_tag_count": 0,
        "malformed_relation_tag_count": 0,
        "unknown_relation_type_count": 0,
        "relation_container_closed_count": 0,
        "input_truncated_outputs": 0,
        "input_truncation_checked_outputs": 0,
        "input_truncation_unmeasured_outputs": 0,
        "output_limit_outputs": 0,
        "output_truncation_checked_outputs": 0,
        "output_truncation_unmeasured_outputs": 0,
        "input_token_total": 0,
        "input_token_total_before_truncation": 0,
        "generated_token_total": 0,
        "generated_token_max": 0,
    }


def record_generation_output(
    diagnostics: dict[str, int],
    *,
    text: str,
    relation_counters: Mapping[str, int],
    input_token_count: int | None = None,
    input_token_count_before_truncation: int | None = None,
    generated_token_count: int | None = None,
    hit_max_new_tokens: bool | None = None,
) -> None:
    """Update counters for one output without retaining its text or prediction."""
    diagnostics["outputs"] += 1
    if not text.strip():
        diagnostics["empty_output_count"] += 1
    if relation_counters.get("valid_relation_tag_count", 0) == 0:
        diagnostics["outputs_without_valid_relation_tags"] += 1
    for key in (
        "relation_tag_candidates",
        "valid_relation_tag_count",
        "malformed_relation_tag_count",
        "unknown_relation_type_count",
        "relation_container_closed_count",
    ):
        diagnostics[key] += int(relation_counters.get(key, 0))
    if input_token_count is not None:
        diagnostics["input_token_total"] += int(input_token_count)
    if (
        input_token_count_before_truncation is not None
        and input_token_count is not None
    ):
        diagnostics["input_truncation_checked_outputs"] += 1
        before = int(input_token_count_before_truncation)
        diagnostics["input_token_total_before_truncation"] += before
        if before > int(input_token_count):
            diagnostics["input_truncated_outputs"] += 1
    else:
        diagnostics["input_truncation_unmeasured_outputs"] += 1
    if generated_token_count is not None:
        generated = int(generated_token_count)
        diagnostics["generated_token_total"] += generated
        diagnostics["generated_token_max"] = max(
            diagnostics["generated_token_max"], generated
        )
    if hit_max_new_tokens is None:
        diagnostics["output_truncation_unmeasured_outputs"] += 1
    else:
        diagnostics["output_truncation_checked_outputs"] += 1
    if hit_max_new_tokens is True:
        diagnostics["output_limit_outputs"] += 1


def aggregate_generation_diagnostics(
    by_dataset: Mapping[str, Mapping[str, int]],
) -> dict[str, int]:
    """Sum dataset-level counters; retain the maximum generated length."""
    totals = empty_generation_diagnostics()
    for dataset_diagnostics in by_dataset.values():
        for key, value in dataset_diagnostics.items():
            if key == "generated_token_max":
                totals[key] = max(totals[key], int(value))
            else:
                totals[key] = totals.get(key, 0) + int(value)
    return totals


def _prf(true_positive: int, predicted: int, gold: int) -> dict[str, float | int]:
    precision = true_positive / predicted if predicted else 0.0
    recall = true_positive / gold if gold else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1-score": f1,
        "support": gold,
    }


def score_relation_sets(
    gold_sets: list[set[tuple[str, int, int]]],
    predicted_sets: list[set[tuple[str, int, int]]],
) -> dict[str, Any]:
    """Score exact relation tuples using the evaluator's established schema."""
    labels = sorted(
        set(RELATION_LABELS)
        | {item[0] for values in gold_sets for item in values}
        | {item[0] for values in predicted_sets for item in values}
    )
    per_relation: dict[str, dict[str, float | int]] = {}
    total_true_positive = 0
    total_predicted = 0
    total_gold = 0
    for label in labels:
        true_positive = 0
        predicted_count = 0
        gold_count = 0
        for gold, predicted in zip(gold_sets, predicted_sets):
            gold_label = {item for item in gold if item[0] == label}
            predicted_label = {item for item in predicted if item[0] == label}
            true_positive += len(gold_label & predicted_label)
            predicted_count += len(predicted_label)
            gold_count += len(gold_label)
        per_relation[label] = _prf(true_positive, predicted_count, gold_count)
        total_true_positive += true_positive
        total_predicted += predicted_count
        total_gold += gold_count

    micro = _prf(total_true_positive, total_predicted, total_gold)
    macro_f1 = (
        sum(float(values["f1-score"]) for values in per_relation.values())
        / len(per_relation)
        if per_relation
        else 0.0
    )
    relation_summary = {
        "task": "relation_extraction",
        "relation_labels": list(labels),
        "relation_f1": per_relation,
        "f1": {
            "micro": micro["f1-score"],
            "macro": macro_f1,
            "weighted": micro["f1-score"],
        },
        "support": {
            "gold_relations": total_gold,
            "predicted_relations": total_predicted,
            "true_positive_relations": total_true_positive,
            "records": len(gold_sets),
        },
        "auroc": {"macro_ovr_hard": None, "weighted_ovr_hard": None},
    }
    return {
        "strict": {"unified_class": copy.deepcopy(micro)},
        "lenient": {"unified_class": copy.deepcopy(micro)},
        "extra": relation_summary,
    }


def empty_partial_relation_counts() -> dict[str, Any]:
    """Create privacy-safe counters for an interrupted relation evaluation."""
    return {
        "records": 0,
        "gold_relations": 0,
        "predicted_relations": 0,
        "true_positive_relations": 0,
        "by_relation": {
            label: {"gold": 0, "predicted": 0, "true_positive": 0}
            for label in RELATION_LABELS
        },
    }


def update_partial_relation_counts(
    counts: dict[str, Any],
    gold: set[tuple[str, int, int]],
    predicted: set[tuple[str, int, int]],
) -> dict[str, Any]:
    """Accumulate exact-match counts without retaining records or outputs."""
    for label in RELATION_LABELS:
        gold_label = {item for item in gold if item[0] == label}
        predicted_label = {item for item in predicted if item[0] == label}
        relation_counts = counts["by_relation"][label]
        relation_counts["gold"] += len(gold_label)
        relation_counts["predicted"] += len(predicted_label)
        relation_counts["true_positive"] += len(gold_label & predicted_label)
    counts["records"] += 1
    counts["gold_relations"] += len(gold)
    counts["predicted_relations"] += len(predicted)
    counts["true_positive_relations"] += len(gold & predicted)
    return counts


def score_partial_relation_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    """Score only processed records and label the result as nonterminal."""
    per_relation: dict[str, dict[str, float | int]] = {}
    for label in RELATION_LABELS:
        values = counts.get("by_relation", {}).get(label, {})
        per_relation[label] = _prf(
            int(values.get("true_positive", 0)),
            int(values.get("predicted", 0)),
            int(values.get("gold", 0)),
        )
    total = _prf(
        int(counts.get("true_positive_relations", 0)),
        int(counts.get("predicted_relations", 0)),
        int(counts.get("gold_relations", 0)),
    )
    macro_f1 = (
        sum(float(per_relation[label]["f1-score"]) for label in RELATION_LABELS)
        / len(RELATION_LABELS)
    )
    return {
        "status": "partial_diagnostic",
        "scope": "processed_records_before_interruption",
        "records_processed": int(counts.get("records", 0)),
        "precision_micro": total["precision"],
        "recall_micro": total["recall"],
        "f1_micro": total["f1-score"],
        "f1_macro": macro_f1,
        "support": {
            "gold_relations": int(counts.get("gold_relations", 0)),
            "predicted_relations": int(counts.get("predicted_relations", 0)),
            "true_positive_relations": int(counts.get("true_positive_relations", 0)),
        },
        "per_relation": per_relation,
        "not_a_full_test_result": True,
    }


def relation_evaluation_quality_warnings(
    metrics: Mapping[str, Any], diagnostics: Mapping[str, int]
) -> list[str]:
    """Return aggregate-only warning codes for scores that need diagnosis.

    A completed evaluator process is not necessarily a useful evaluation. In
    particular, relation targets cut off at the generation limit can produce
    zero exact-match F1 while all six datasets still report as "successful".
    """
    extra = metrics.get("extra", {})
    support = extra.get("support", {}) if isinstance(extra, Mapping) else {}
    gold = int(support.get("gold_relations", 0) or 0)
    predicted = int(support.get("predicted_relations", 0) or 0)
    true_positive = int(support.get("true_positive_relations", 0) or 0)
    output_count = int(diagnostics.get("outputs", 0) or 0)
    valid_tags = int(diagnostics.get("valid_relation_tag_count", 0) or 0)
    output_limit_count = int(diagnostics.get("output_limit_outputs", 0) or 0)
    input_truncated_count = int(
        diagnostics.get("input_truncated_outputs", 0) or 0
    )

    warnings: list[str] = []
    if output_count == 0:
        warnings.append("NO_GENERATION_OUTPUTS")
    if gold > 0 and valid_tags == 0:
        warnings.append("NO_VALID_RELATION_TAGS")
    if gold > 0 and predicted == 0:
        warnings.append("NO_PREDICTED_RELATIONS")
    if output_limit_count > 0:
        warnings.append("GENERATION_TOKEN_LIMIT_REACHED")
    if input_truncated_count > 0:
        warnings.append("INPUT_CONTEXT_TRUNCATED")
    if gold > 0 and predicted > 0 and true_positive == 0:
        warnings.append("ZERO_EXACT_RELATION_MATCHES")
    return warnings
