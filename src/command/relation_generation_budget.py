"""Context-budget helpers for decoder-only relation generation."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any


_CONTEXT_LENGTH_FIELDS = (
    "max_position_embeddings",
    "max_sequence_length",
    "max_seq_len",
    "n_positions",
    "seq_length",
    "model_max_length",
    "max_length",
)
_MAX_REASONABLE_CONTEXT = 1_000_000
_RELATION_BLOCK_CLOSE = re.compile(r"</relations\s*>", re.IGNORECASE)


def trim_after_relation_block_close(text: str) -> tuple[str, bool]:
    """Discard generation after the first completed relation block, if any."""
    match = _RELATION_BLOCK_CLOSE.search(text or "")
    if match is None:
        return text, False
    return text[: match.end()], True


def configure_left_padding(tokenizer: Any) -> str | None:
    """Set the padding side required for batched decoder-only generation."""
    previous = getattr(tokenizer, "padding_side", None)
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "padding_side", None) != "left":
        raise ValueError("decoder-only generation requires left-padded inputs")
    return previous


def normalize_requested_input_tokens(value: Any, *, default: int = 768) -> int:
    """Normalize a requested input limit without imposing a model-specific cap.

    The effective limit is applied later by ``resolve_generation_budget`` using
    model/tokenizer context metadata. This avoids silently overriding longer
    profiles.
    """
    if isinstance(value, bool):
        value = default
    try:
        requested = int(value)
    except (TypeError, ValueError, OverflowError):
        requested = int(default)
    return max(64, requested)


def _positive_context_length(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        length = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if 64 <= length < _MAX_REASONABLE_CONTEXT:
        return length
    return None


def _config_candidates(config: Any) -> list[Any]:
    if config is None:
        return []
    result = [config]
    if isinstance(config, Mapping):
        nested = config.get("text_config")
    else:
        nested = getattr(config, "text_config", None)
        get_text_config = getattr(config, "get_text_config", None)
        if callable(get_text_config):
            try:
                nested = get_text_config()
            except Exception:
                pass
    if nested is not None and nested is not config:
        result.append(nested)
    return result


def _read_context_limits(source: Any) -> list[tuple[int, str]]:
    if source is None:
        return []
    limits: list[tuple[int, str]] = []
    for config in _config_candidates(source):
        for field in _CONTEXT_LENGTH_FIELDS:
            value = config.get(field) if isinstance(config, Mapping) else getattr(config, field, None)
            length = _positive_context_length(value)
            if length is not None:
                limits.append((length, field))
    return limits


def resolve_generation_budget(
    model: Any,
    tokenizer: Any,
    *,
    requested_input_tokens: int,
    requested_new_tokens: int,
    context_limit_override: int | None = None,
) -> dict[str, int | str]:
    """Fit requested prompt and completion limits within the model context."""
    requested_input = max(64, int(requested_input_tokens))
    requested_output = max(1, int(requested_new_tokens))

    limits = _read_context_limits(getattr(model, "config", None))
    limits.extend(_read_context_limits(tokenizer))
    override = _positive_context_length(context_limit_override)
    if override is not None:
        limits.append((override, "EVAL_MAX_MODEL_CONTEXT_TOKENS"))

    if limits:
        context_limit = min(length for length, _ in limits)
        context_source = "+".join(
            sorted({name for length, name in limits if length == context_limit})
        )
    else:
        context_limit = requested_input + requested_output
        context_source = "requested_budget_fallback"

    if context_limit < 128:
        raise ValueError(
            f"model context limit {context_limit} is too small for relation generation"
        )

    effective_output = min(requested_output, context_limit - 64)
    effective_input = min(requested_input, context_limit - effective_output)
    effective_input = max(64, effective_input)

    return {
        "model_context_tokens": context_limit,
        "input_max_tokens": effective_input,
        "max_new_tokens": effective_output,
        "context_source": context_source,
        "requested_input_tokens": requested_input,
        "requested_new_tokens": requested_output,
    }
