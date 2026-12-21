"""Explicit paper-only execution backend; legacy defaults and production gate unchanged."""
from __future__ import annotations

BACKEND_KEY = "ntk_paper_memory_backend"

def validate_paper_backend(value="whole_model"):
    if not isinstance(value, str) or value not in ("whole_model", "layer_replay"):
        raise ValueError("paper memory backend must be whole_model or layer_replay")
    return value

def paper_execution_logits(model, inputs, factors, *, backend="whole_model"):
    """Same fixed first-order objective; never silently fall back on an error."""
    backend = validate_paper_backend(backend)
    if nonlinear_surrogate_requested():
        # FEDEX_FIX (opt-in): the actual adapted network, not the expansion
        return nonlinear_execution_logits(model, inputs, factors)
    if backend == "layer_replay":
        from src.fedex_paper_layer_replay import layer_replayed_paper_model_logits
        return layer_replayed_paper_model_logits(model, inputs, factors)
    from src.fedex_paper_objective import paper_model_logits
    return paper_model_logits(model, inputs, factors)


def nonlinear_surrogate_requested():
    """FEDEX_FIX_NONLINEAR_SURROGATE=1 (selection candidates only; default 0 = the paper's fixed first-order JVP)."""
    import os
    value = os.environ.get("FEDEX_FIX_NONLINEAR_SURROGATE", "0").strip() or "0"
    if value not in ("0", "1"):
        raise ValueError("FEDEX_FIX_NONLINEAR_SURROGATE must be 0 or 1")
    return value == "1"


def nonlinear_execution_logits(model, inputs, factors):
    """The deployed network W0 + s*BA at the given factors (FEDEX_FIX, opt-in).

    Same contract as paper_model_logits: every LoRA factor participates, base weights frozen, eval-mode features
    (no dropout), use_cache off, module training flags restored. Gradients flow to the given factors through a
    functional call, so the leader fit, the site gradients and the leader solve all see the real loss."""
    from collections.abc import Mapping
    import torch
    from src.fedex_paper_objective import _scaled_paper_factors
    _scaled_paper_factors(model, factors)  # Validate adapter convention/scaling.
    named = dict(model.named_parameters())
    all_lora = {n for n in named if ".lora_A." in n or ".lora_B." in n}
    if all_lora != set(factors):
        raise ValueError("all LoRA factors must participate in the paper product")
    if any(p.requires_grad for n, p in named.items() if n not in factors):
        raise ValueError("paper objective requires frozen pretrained base weights")
    modes = [(module, module.training) for module in model.modules()]
    kwargs = dict(inputs)
    kwargs["use_cache"] = False
    try:
        model.eval()
        outputs = torch.func.functional_call(model, dict(factors), args=(), kwargs=kwargs, strict=False)
        logits = outputs.get("logits") if isinstance(outputs, Mapping) else outputs.logits
        if not isinstance(logits, torch.Tensor):
            raise RuntimeError("paper forward must provide logits")
        return logits
    finally:
        for module, training in modes:
            module.training = training
