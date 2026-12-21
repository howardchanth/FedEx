"""Deterministic, relation-aware sampling for short training diagnostics."""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any


def _types_for_record(record: Any) -> frozenset[str]:
    if not isinstance(record, Mapping):
        return frozenset()
    relations = record.get("relations")
    if not isinstance(relations, list):
        return frozenset()
    return frozenset(
        str(value)
        for relation in relations
        if isinstance(relation, Mapping)
        for value in [relation.get("type", relation.get("label"))]
        if value is not None and str(value)
    )


def select_relation_training_indices(
    records: Sequence[Any],
    *,
    max_records: int,
    positive_share: float,
    seed: int,
) -> tuple[list[int], dict[str, Any]]:
    """Select a deterministic mini-training set while retaining rare labels.

    This is intended only for explicitly capped diagnostic runs.  Validation
    and test datasets must never be passed to this function.  Every available
    relation type is represented when the cap permits; remaining positive and
    no-relation records are sampled without replacement toward ``positive_share``.
    """

    count = len(records)
    cap = int(max_records)
    if cap <= 0 or count <= cap:
        selected = list(range(count))
        types = set().union(*(_types_for_record(records[i]) for i in selected)) if selected else set()
        positives = sum(bool(_types_for_record(records[i])) for i in selected)
        return selected, {
            "source_records": count,
            "selected_records": count,
            "positive_records": positives,
            "negative_records": count - positives,
            "relation_types": sorted(types),
            "capped": False,
        }

    share = min(0.8, max(0.05, float(positive_share)))
    rng = random.Random(int(seed))
    types_by_index = [_types_for_record(records[i]) for i in range(count)]
    positives = [i for i, types in enumerate(types_by_index) if types]
    negatives = [i for i, types in enumerate(types_by_index) if not types]

    if not positives:
        positive_quota = 0
    elif not negatives:
        positive_quota = cap
    else:
        positive_quota = min(len(positives), max(1, math.ceil(cap * share)))

    type_counts = Counter(
        relation_type
        for index in positives
        for relation_type in types_by_index[index]
    )
    selected_positive: list[int] = []
    remaining = set(positives)
    uncovered = set(type_counts)

    # Greedily cover rare relation types before filling the positive quota.
    while uncovered and len(selected_positive) < positive_quota:
        candidates = [index for index in remaining if types_by_index[index] & uncovered]
        if not candidates:
            break
        rng.shuffle(candidates)
        chosen = max(
            candidates,
            key=lambda index: sum(
                1.0 / type_counts[relation_type]
                for relation_type in types_by_index[index] & uncovered
            ),
        )
        selected_positive.append(chosen)
        remaining.remove(chosen)
        uncovered.difference_update(types_by_index[chosen])

    needed_positive = positive_quota - len(selected_positive)
    if needed_positive > 0:
        remaining_positive = list(remaining)
        rng.shuffle(remaining_positive)
        selected_positive.extend(remaining_positive[:needed_positive])

    needed_negative = cap - len(selected_positive)
    rng.shuffle(negatives)
    selected = selected_positive + negatives[:needed_negative]

    # Fill any shortfall (for example, a positive-only input) from unused rows.
    if len(selected) < cap:
        used = set(selected)
        remainder = [index for index in range(count) if index not in used]
        rng.shuffle(remainder)
        selected.extend(remainder[: cap - len(selected)])

    rng.shuffle(selected)
    selected_types = set().union(*(types_by_index[i] for i in selected)) if selected else set()
    selected_positive_count = sum(bool(types_by_index[i]) for i in selected)
    return selected, {
        "source_records": count,
        "selected_records": len(selected),
        "positive_records": selected_positive_count,
        "negative_records": len(selected) - selected_positive_count,
        "relation_types": sorted(selected_types),
        "positive_share": selected_positive_count / max(1, len(selected)),
        "capped": True,
        "seed": int(seed),
    }


def add_positive_repeats_to_target_share(
    records: Sequence[Mapping[str, Any]],
    positive_indices: Sequence[int],
    *,
    target_share: float,
    seed: int,
    max_repeat: int = 10,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Add only enough deterministic positive copies to reach the target share.

    Repeating the complete positive set by an integer factor can substantially
    overshoot the requested share on a small diagnostic sample (for example,
    one missing positive can otherwise duplicate every positive record).
    ``max_repeat`` caps the multiplicity of any original positive record.
    """
    rows = [dict(record) for record in records]
    positives = sorted({int(index) for index in positive_indices})
    if any(index < 0 or index >= len(rows) for index in positives):
        raise IndexError("positive_indices contains an index outside records")

    positive_count = len(positives)
    negative_count = len(rows) - positive_count
    share = min(0.8, max(0.05, float(target_share)))
    repeat_limit = max(1, int(max_repeat))
    desired_positive_count = positive_count
    duplicate_count = 0

    if positive_count and negative_count:
        desired_positive_count = math.ceil(
            share / (1.0 - share) * negative_count
        )
        duplicate_count = max(0, desired_positive_count - positive_count)
        duplicate_count = min(
            duplicate_count, positive_count * (repeat_limit - 1)
        )

        repeat_sources = [
            index
            for index in positives
            for _ in range(repeat_limit - 1)
        ]
        random.Random(int(seed)).shuffle(repeat_sources)
        chosen_sources = repeat_sources[:duplicate_count]
        rows.extend(dict(rows[index]) for index in chosen_sources)
        added_per_source = Counter(chosen_sources)
    else:
        added_per_source = Counter()

    final_positive_count = positive_count + duplicate_count
    return rows, {
        "original_positive_records": positive_count,
        "negative_records": negative_count,
        "target_positive_records": desired_positive_count,
        "positive_duplicates_added": duplicate_count,
        "final_positive_records": final_positive_count,
        "final_positive_share": final_positive_count / max(1, len(rows)),
        "max_positive_multiplicity": 1 + max(added_per_source.values(), default=0),
    }
