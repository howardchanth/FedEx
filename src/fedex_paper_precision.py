"""Experimental adapter arithmetic precision, not a new FedEx objective.

PEFT casts adapter inputs to factor dtype but ambient autocast can immediately
run their nn.Linear projections in BF16. This scope evaluates only the adapter
projections in their existing stored dtype; pretrained base and final PEFT
output dtype are unchanged. All values, scaling, rank and group penalties stay
unchanged. No production callers are enabled by this module.
"""
from contextlib import contextmanager
import torch
from src.fedex_paper_objective import paper_model_logits,_scaled_paper_factors

def _projection_forward(module,original):
    def forward(inputs):
        with torch.autocast(inputs.device.type,enabled=False):
            return original(inputs.to(dtype=module.weight.dtype))
    return forward

@contextmanager
def _full_factor_precision(model,factors):
    _scaled_paper_factors(model,factors)
    modules=dict(model.named_modules());originals=[]
    try:
        for name in factors:
            if not name.endswith(".weight"):
                raise ValueError("full-factor precision requires matrix weights")
            module=modules[name.removesuffix(".weight")]
            if not isinstance(module,torch.nn.Linear):
                raise ValueError("unqualified non-linear adapter projection")
            original=module.forward;originals.append((module,original))
            module.forward=_projection_forward(module,original)
        yield
    finally:
        for module,original in originals:module.forward=original

def full_precision_paper_model_logits(model,inputs,factors):
    """Same mathematical pretrained JVP, using stored adapter precision."""
    with _full_factor_precision(model,factors):
        return paper_model_logits(model,inputs,factors)
