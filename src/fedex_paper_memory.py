"""Experimental exact first-order VJP recomputation; not production-integrated.

The original batch and linearized logits are unchanged. Reverse AD recomputes
independent causal-LM records sequentially, so only one record's JVP graph is
live. This is NOT microbatch optimizer stepping, risk resampling, additional
site gradient exchange, approximate JVP, or a different regularizer.
"""
from __future__ import annotations
from collections.abc import Mapping
import torch
from src.fedex_paper_objective import paper_model_logits, _scaled_paper_factors

def _signature(model):
    base=tuple((n,id(p),p._version) for n,p in model.named_parameters()
               if ".lora_A." not in n and ".lora_B." not in n)
    scales=tuple((n,tuple(sorted((str(k),float(v)) for k,v in module.scaling.items())))
                 for n,module in model.named_modules()
                 if hasattr(module,"lora_A") and hasattr(module,"lora_B"))
    return base,scales

def _validate(model,inputs,factors):
    from transformers import LlamaForCausalLM,Qwen2ForCausalLM
    underlying=model.get_base_model() if hasattr(model,"get_base_model") else model
    if type(underlying) not in (LlamaForCausalLM,Qwen2ForCausalLM):
        raise ValueError("recomputed paper VJP only qualifies independent Llama/Qwen2 causal records")
    if not isinstance(inputs,Mapping) or set(inputs)-{"input_ids","attention_mask","position_ids"}:
        raise ValueError("unsupported recomputed paper input contract")
    if "input_ids" not in inputs:
        raise ValueError("recomputed paper VJP requires input_ids")
    ids=inputs["input_ids"]
    if not isinstance(ids,torch.Tensor) or ids.ndim!=2 or ids.shape[0]<1:
        raise ValueError("recomputed paper VJP requires a nonempty two-dimensional batch")
    batch,length=ids.shape
    for name,value in inputs.items():
        if not isinstance(value,torch.Tensor) or value.ndim!=2 or value.requires_grad:
            raise ValueError("recomputed paper inputs must be frozen two-dimensional tensors")
        rows=(1,batch) if name=="position_ids" else (batch,)
        if value.shape[0] not in rows or value.shape[1]!=length or value.device!=ids.device:
            raise ValueError("recomputed paper input shape/device mismatch")
    _scaled_paper_factors(model,factors)
    if any(v.device!=ids.device for v in factors.values()):
        raise ValueError("recomputed paper factors and inputs must share a device")
    return batch

class _RecordRecomputedLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx,model,input_names,factor_names,full_factor_precision,*values):
        count=len(factor_names)
        factors=dict(zip(factor_names,values[:count]))
        inputs=dict(zip(input_names,values[count:]))
        ctx.model=model;ctx.input_names=input_names;ctx.factor_names=factor_names
        ctx.full_factor_precision=full_factor_precision
        ctx.factor_count=count;ctx.batch_size=inputs["input_ids"].shape[0]
        ctx.signature=_signature(model)
        device=values[0].device.type
        ctx.autocast=(device,torch.is_autocast_enabled(device),
                      torch.get_autocast_dtype(device),torch.is_autocast_cache_enabled())
        ctx.save_for_backward(*values)
        # Custom-autograd forward is no-grad, but forward AD still computes
        # the SAME exact pretrained JVP for the complete original batch.
        return _logits(model,inputs,factors,ctx.full_factor_precision)

    @staticmethod
    def backward(ctx,cotangent):
        if torch.is_grad_enabled():
            raise RuntimeError("recomputed paper VJP supports first-order backward only")
        if _signature(ctx.model)!=ctx.signature:
            raise RuntimeError("pretrained base or adapter scaling changed before backward")
        saved=ctx.saved_tensors  # Also enforces factor/input tensor version checks.
        old_factors=saved[:ctx.factor_count]
        inputs=dict(zip(ctx.input_names,saved[ctx.factor_count:]))
        totals=[torch.zeros_like(v) for v in old_factors]
        device,enabled,dtype,cache_enabled=ctx.autocast
        for index in range(ctx.batch_size):
            record={name:(value[index:index+1] if value.shape[0]==ctx.batch_size else value)
                    for name,value in inputs.items()}
            with torch.enable_grad(),torch.autocast(device,enabled=enabled,dtype=dtype,
                                                   cache_enabled=cache_enabled):
                variables=tuple(value.detach().requires_grad_(True) for value in old_factors)
                factors=dict(zip(ctx.factor_names,variables))
                logits=_logits(ctx.model,record,factors,ctx.full_factor_precision)
                gradients=torch.autograd.grad(logits,variables,
                    grad_outputs=cotangent[index:index+1],create_graph=False)
            for total,gradient in zip(totals,gradients):
                total.add_(gradient.detach())
            del variables,factors,logits,gradients,record
        # The incoming full-batch CE cotangent ALREADY carries record-mean
        # weighting. No extra /batch, token weighting, or clipping is allowed.
        return (None,None,None,None,*totals,*([None]*len(ctx.input_names)))

def _logits(model,inputs,factors,full_factor_precision):
    if full_factor_precision:
        from src.fedex_paper_precision import full_precision_paper_model_logits
        return full_precision_paper_model_logits(model,inputs,factors)
    return paper_model_logits(model,inputs,factors)

def recomputed_paper_model_logits(model,model_inputs,factors,*,full_factor_precision=False):
    """Unchanged full-batch logits and exact first-order factor VJP.

    Isolated qualification primitive: callers must explicitly select this
    function. No production caller or source-level launch gate is modified.
    Higher-order derivatives, input gradients and batch-coupled models fail
    closed rather than silently using an incorrect execution assumption.
    """
    if not isinstance(full_factor_precision,bool):raise ValueError("invalid precision flag")
    _validate(model,model_inputs,factors)
    input_names=tuple(sorted(model_inputs));factor_names=tuple(sorted(factors))
    return _RecordRecomputedLogits.apply(model,input_names,factor_names,full_factor_precision,
        *(factors[n] for n in factor_names),*(model_inputs[n] for n in input_names))
