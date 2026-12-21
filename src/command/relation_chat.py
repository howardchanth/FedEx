"""Consistent, opt-in chat formatting for relation training and evaluation."""
from __future__ import annotations

RELATION_INSTRUCTION = """Extract clinical relations between the marked entities.
Return only one <relations> block. Use integer data-entity-id values from the input.
Allowed types: problem_drug, problem_test, problem_treatment.
For example: <relations><relation type="problem_drug" head="0" tail="1"></relation></relations>
The head is a problem; the tail is the related drug, test, or treatment.
Do not copy the note, invent IDs, repeat a pair, or add explanations.
If no relation is supported, return <relations></relations>."""

def format_relation_chat_prompt(prompt: str, tokenizer) -> str:
    """Extract input context only; never include an inline gold completion."""
    before, marker, remainder = str(prompt).partition("### Input Text:\n")
    if not marker:
        raise ValueError("relation chat prompt is missing its input marker")
    context, output_marker, completion = remainder.rpartition("\n### Output Text:")
    if not output_marker or completion.strip():
        raise ValueError("relation chat requires a target-free generation prompt")
    if not context.strip():
        raise ValueError("relation chat prompt has empty input context")
    if not getattr(tokenizer, "chat_template", None):
        raise ValueError("relation chat requires the model tokenizer's chat template")
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": RELATION_INSTRUCTION + "\n\nInput:\n" + context.strip()}],
        tokenize=False, add_generation_prompt=True,
    )
