"""Opt-in, TRAIN-only context fitting; all entity spans and targets are immutable."""
from __future__ import annotations

import html
from collections.abc import Mapping

from src.command.relation_contract import render_entity_marked_context
from src.command.relation_chat import format_relation_chat_prompt

MODE = "entity_window_v1"
RADII = (32, 24, 16, 12, 8, 4, 2, 1, 0)
BREAKS = {".", "!", "?", ";", ":"}


def render_entity_windows(tokens, entities, radius):
    # Reuse the established validation, including nonoverlap and sentence bounds.
    render_entity_marked_context(tokens, entities)
    if not isinstance(radius, int) or radius < 0:
        raise ValueError("entity context radius must be a nonnegative integer")
    sentence_ids = []
    sentence = 0
    for token in tokens:
        sentence_ids.append(sentence)
        if token in BREAKS:
            sentence += 1
    starts, ends, kept = {}, {}, set()
    for entity_id, entity in enumerate(entities):
        start, end = int(entity["start"]), int(entity["end"])
        starts[start] = (entity_id, str(entity["type"]))
        ends[end - 1] = entity_id
        kept.update(range(start, end))
        for index in range(max(0, start - radius), min(len(tokens), end + radius)):
            if sentence_ids[index] == sentence_ids[start]:
                kept.add(index)
    pieces, prior = [], None
    for index in sorted(kept):
        if prior is not None:
            pieces.append(" ... " if index != prior + 1 or sentence_ids[index] != sentence_ids[prior] else " ")
        if index in starts:
            entity_id, label = starts[index]
            pieces.append(f'<span class="{html.escape(label)}" data-entity-id="{entity_id}">')
        pieces.append(html.escape(str(tokens[index])))
        if index in ends:
            pieces.append("</span>")
        prior = index
    return "".join(pieces)


def fit_training_prompt(prompt, completion, record, tokenizer, *, max_length, chat):
    """Fit only overlength TRAIN context, without selecting tokens using gold labels.

    Caller must enforce paper TRAIN and opt-in MODE. Complete entity surfaces,
    original IDs, type and order survive every candidate. The target is used
    only to reserve its unchanged token budget, never to choose an entity.
    """
    if max_length != 3072:
        raise ValueError("qualified TRAIN context budget must remain 3072")
    if not isinstance(record, Mapping):
        raise TypeError("TRAIN compaction requires a structured source record")
    eos = str(getattr(tokenizer, "eos_token", "") or "")
    def finalize(value):
        return format_relation_chat_prompt(value, tokenizer) if chat else value
    def size(value):
        return len(tokenizer(value + completion + eos, add_special_tokens=True,
                             padding=False, truncation=False)["input_ids"])
    original = finalize(prompt)
    before_length = size(original)
    if before_length <= max_length:
        return original, dict(compacted=False, before_tokens=before_length,
                              after_tokens=before_length, radius=None)
    before, marker, rest = prompt.partition("### Input Text:\n")
    context, output_marker, suffix = rest.rpartition("\n### Output Text:")
    if not marker or not output_marker or suffix.strip():
        raise ValueError("TRAIN compaction requires a target-free marked prompt")
    tokens, entities = record.get("tokens"), record.get("entities")
    original_context = render_entity_marked_context(tokens, entities)
    if context.strip() != original_context.strip():
        raise ValueError("TRAIN source context does not match its original entity rendering")
    for radius in RADII:
        reduced = render_entity_windows(tokens, entities, radius)
        candidate = finalize(before + marker + reduced + output_marker + suffix)
        count = size(candidate)
        if count <= max_length:
            return candidate, dict(compacted=True, before_tokens=before_length,
                                   after_tokens=count, radius=radius,
                                   entity_count=len(entities))
    raise RuntimeError("all immutable entity spans plus unchanged TRAIN target exceed 3072 tokens")
