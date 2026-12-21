"""Experimental worker objective for the verified FedEx paper.

This is NOT the complete production algorithm: balanced broadcast, sample-weighted
server aggregation and leader-local optimization must be integrated separately.
PEFT lora_B is the paper output factor A; lora_A is its input factor B.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
import torch
from torch.nn import functional as F

from src.fedex_paper_math import group_penalty, pretrained_linearized_output, _pairs


def _scaled_paper_factors(model, factors: Mapping[str, torch.Tensor]):
    """Absorb sqrt(PEFT scaling) in BOTH paper factors, preserving Delta=s*BA."""
    modules = dict(model.named_modules())
    scaled = {}
    for input_name, output_name in _pairs(factors):
        if ".lora_A." not in input_name:
            raise ValueError("paper objective requires named PEFT adapters")
        prefix, adapter_tail = input_name.split(".lora_A.", 1)
        adapter = adapter_tail.split(".", 1)[0]
        module = modules.get(prefix)
        if module is None or not hasattr(module, "scaling"):
            raise ValueError("missing PEFT layer scaling")
        if bool(getattr(module, "merged", False)):
            raise ValueError("merged adapters are unsupported by paper objective")
        if bool(getattr(module, "use_dora", {}).get(adapter, False)):
            raise ValueError("DoRA is not the paper low-rank product")
        if list(getattr(module, "active_adapters", [])) != [adapter]:
            raise ValueError("paper objective requires one active adapter per layer")
        scale = float(module.scaling[adapter])
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("PEFT scaling must be finite and positive")
        multiplier = math.sqrt(scale)
        scaled[input_name] = factors[input_name] * multiplier
        scaled[output_name] = factors[output_name] * multiplier
    return scaled


def paper_group_penalty(model, factors, lambda_output: float, lambda_input: float):
    return group_penalty(_scaled_paper_factors(model, factors),
                         lambda_output, lambda_input)


def paper_model_logits(model, model_inputs, factors):
    """Fixed pretrained-weight JVP, with no finite-factor fallback or dense G."""
    _scaled_paper_factors(model, factors)  # Validate adapter convention/scaling.
    if bool(getattr(model, "is_gradient_checkpointing", False)):
        raise RuntimeError("paper JVP checkpointing is not yet validated")
    if (bool(getattr(model, "is_loaded_in_4bit", False))
            or bool(getattr(model, "is_loaded_in_8bit", False))):
        raise RuntimeError("paper JVP quantized-base execution is not yet validated")
    if getattr(getattr(model, "config", None), "_attn_implementation", None) != "eager":
        raise RuntimeError("paper JVP requires qualified eager attention; SDPA/flash forward AD is unqualified")
    named = dict(model.named_parameters())
    all_lora = {n for n in named if ".lora_A." in n or ".lora_B." in n}
    if all_lora != set(factors):
        raise ValueError("all LoRA factors must participate in the paper product")
    if any(p.requires_grad for n, p in named.items() if n not in factors):
        raise ValueError("paper objective requires frozen pretrained base weights")
    modes = [(module, module.training) for module in model.modules()]
    kwargs = dict(model_inputs)
    kwargs["use_cache"] = False
    try:
        # Fixed features must not depend on fresh dropout masks per loss call.
        model.eval()
        def forward(scale):
            overrides = {name: (value * scale if ".lora_B." in name else value)
                         for name, value in factors.items()}
            outputs = torch.func.functional_call(
                model, overrides, args=(), kwargs=kwargs, strict=False)
            logits = outputs.get("logits") if isinstance(outputs, Mapping) else outputs.logits
            if not isinstance(logits, torch.Tensor):
                raise RuntimeError("paper forward must provide logits")
            return logits
        return pretrained_linearized_output(forward, next(iter(factors.values())))
    finally:
        for module, training in modes:
            module.training = training


def record_mean_causal_loss(logits, labels):
    """Mean of record-wise valid-token CE, so site risk is exactly a record mean."""
    if not isinstance(labels, torch.Tensor) or labels.ndim != 2:
        raise ValueError("paper causal risk requires two-dimensional labels")
    shifted_logits, shifted_labels = logits[:, :-1, :], labels[:, 1:]
    valid = shifted_labels.ne(-100)
    counts = valid.sum(dim=1)
    if not bool(counts.gt(0).all()):
        raise ValueError("paper risk cannot silently include an empty-label record")
    # Preserve the declared CE/record mean in FP32 when the fixed JVP emits
    # BF16/FP16 logits outside autocast. FP32/FP64 callers stay unchanged.
    ce_logits = (shifted_logits.float()
                 if shifted_logits.dtype in (torch.float16, torch.bfloat16)
                 else shifted_logits)
    token_loss = F.cross_entropy(
        ce_logits.reshape(-1, ce_logits.shape[-1]),
        shifted_labels.reshape(-1), ignore_index=-100, reduction="none",
    ).reshape_as(shifted_labels)
    return (token_loss.sum(dim=1) / counts).mean()
