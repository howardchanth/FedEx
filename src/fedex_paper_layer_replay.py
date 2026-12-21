"""Experimental full-batch layer-local reverse replay of fixed pretrained JVPs.

The primal/direction chain is the first-order chain rule, not a finite-factor
model or extra federated gradient round. One decoder reverse graph is live at
a time. No production caller, manuscript, baseline or launch gate is changed.
"""
from __future__ import annotations
from contextlib import contextmanager
import hashlib,inspect
import torch
from src.fedex_paper_memory import _validate,_signature
from src.fedex_paper_objective import _scaled_paper_factors

_INSTALLED_FORWARD_HASHES={
 "LlamaModel":"6cb5500039ceb75a5d377e874ee45058d2593118942b17ed574db596f6e642ad",
 "LlamaForCausalLM":"b92c46ac7a56fce53ab0c38cc809fdd4eaa5fb8fc92bd72f82667d7d022ac0e4",
 "Qwen2Model":"0d10a46667325e2ff33858cc66f76b872b355aa8c6240e2c6bf33c4a88ec4646",
 "Qwen2ForCausalLM":"540bb16550ad70707f3ba70325929cf920046f5c4cb04a3c3af3ba16859648f1",
 "create_causal_mask":"1d2844908947aaaaf7902d57d6b7dd2fa7d230ea068f96fc70d00e60a7290271",
 "create_sliding_window_causal_mask":"f1641de3d5c642881e82b5b5dc014279102168ee7bfc99e3875fc2705f09e746",
}
def _check_installed_forward(model):
    from transformers.models.llama.modeling_llama import LlamaModel,LlamaForCausalLM
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model,Qwen2ForCausalLM
    from transformers.masking_utils import create_causal_mask,create_sliding_window_causal_mask
    base=model.get_base_model()
    classes=(LlamaModel,LlamaForCausalLM) if type(base) is LlamaForCausalLM else (Qwen2Model,Qwen2ForCausalLM)
    for cls in classes:
        if hashlib.sha256(inspect.getsource(cls.forward).encode()).hexdigest()!=_INSTALLED_FORWARD_HASHES[cls.__name__]:
            raise RuntimeError("installed model forward changed; requalification required")
    for func in (create_causal_mask,create_sliding_window_causal_mask):
        if hashlib.sha256(inspect.getsource(func).encode()).hexdigest()!=_INSTALLED_FORWARD_HASHES[func.__name__]:
            raise RuntimeError("installed causal mask changed; requalification required")
    return base

@contextmanager
def _fixed_modes(module):
    modes=[(m,m.training) for m in module.modules()]
    try:
        module.eval();yield
    finally:
        for m,training in modes:m.training=training

def _tensors(tree):
    if isinstance(tree,torch.Tensor):yield tree
    elif isinstance(tree,dict):
        for value in tree.values():yield from _tensors(value)
    elif isinstance(tree,(tuple,list)):
        for value in tree:yield from _tensors(value)

def _layer_pair(layer,names,kwargs,primal,direction,parameters):
    zero=parameters[0].new_zeros(())
    def forward(scale):
        replacements={n:(p*scale if ".lora_B." in n else p)
                      for n,p in zip(names,parameters)}
        out=torch.func.functional_call(layer,replacements,
            (primal+scale*direction,),kwargs,strict=False)
        if not isinstance(out,torch.Tensor):
            raise RuntimeError("unexpected installed decoder output")
        return out
    return torch.func.jvp(forward,(zero,),(torch.ones_like(zero),))

class _LayerPairReplay(torch.autograd.Function):
    @staticmethod
    def forward(ctx,layer,names,kwargs,feature_guard,primal,direction,*parameters):
        ctx.layer=layer;ctx.names=names;ctx.kwargs=kwargs
        ctx.feature_guard=feature_guard
        ctx.signature=_signature(layer)
        ctx.kwargs_versions=[(t,t._version) for t in _tensors(kwargs)]
        ctx.save_for_backward(primal,direction,*parameters)
        device=primal.device.type
        ctx.autocast=(device,torch.is_autocast_enabled(device),
            torch.get_autocast_dtype(device),torch.is_autocast_cache_enabled())
        # Match grad-enabled full-batch kernels. Detach the local graph before
        # returning; the custom reverse node saves ONLY inputs and factors.
        with torch.enable_grad(),_fixed_modes(layer):
            a,b=_layer_pair(layer,names,kwargs,primal,direction,parameters)
            return a.detach(),b.detach()
    @staticmethod
    def backward(ctx,grad_primal,grad_direction):
        if torch.is_grad_enabled():
            raise RuntimeError("layer pair replay is first-order reverse AD only")
        root,signature,input_versions=ctx.feature_guard
        if _signature(root)!=signature or any(t._version!=v for t,v in input_versions):
            raise RuntimeError("fixed pretrained features or source inputs changed")
        if _signature(ctx.layer)!=ctx.signature:
            raise RuntimeError("pretrained layer or adapter scaling changed")
        if any(t._version!=version for t,version in ctx.kwargs_versions):
            raise RuntimeError("fixed decoder metadata changed")
        saved=ctx.saved_tensors
        device,enabled,dtype,cache=ctx.autocast
        with torch.enable_grad(),_fixed_modes(ctx.layer),torch.autocast(
                device,enabled=enabled,dtype=dtype,cache_enabled=cache):
            variables=tuple(t.detach().requires_grad_(True) for t in saved)
            a,b=_layer_pair(ctx.layer,ctx.names,ctx.kwargs,*variables[:2],variables[2:])
            if grad_primal is None:grad_primal=torch.zeros_like(a)
            if grad_direction is None:grad_direction=torch.zeros_like(b)
            gradients=torch.autograd.grad((a,b),variables,
                grad_outputs=(grad_primal,grad_direction),allow_unused=True,create_graph=False)
        return (None,None,None,None,*(torch.zeros_like(t) if g is None else g
            for t,g in zip(saved,gradients)))

def layer_replayed_paper_model_logits(model,inputs,factors,*,rematerialize=True):
    """Isolated installed-Llama/Qwen2 chain-rule qualification primitive.

    Uses every original record and every factor. No output sampling, finite
    difference, altered penalty, extra site exchange or precision override.
    Higher-order reverse derivatives and changed installed forward code fail
    closed. Historical adapters and model cache are untouched.
    """
    if not isinstance(rematerialize,bool):raise ValueError("invalid replay flag")
    _validate(model,inputs,factors);_scaled_paper_factors(model,factors)
    base=_check_installed_forward(model)
    if model.config._attn_implementation!="eager":
        raise ValueError("qualified eager attention required")
    if model.is_gradient_checkpointing or getattr(model,"is_loaded_in_4bit",False) or getattr(model,"is_loaded_in_8bit",False):
        raise ValueError("built-in checkpointing/quantized base unqualified")
    named=dict(model.named_parameters())
    if any(p.requires_grad for n,p in named.items() if n not in factors):
        raise ValueError("pretrained base must remain frozen")
    backbone=base.model
    layer_names={id(m):n for n,m in model.named_modules()}
    covered=set()
    feature_guard=(model,_signature(model),[(t,t._version) for t in inputs.values()])
    from transformers.masking_utils import create_causal_mask,create_sliding_window_causal_mask
    with _fixed_modes(model):
        primal=backbone.embed_tokens(inputs["input_ids"])
        direction=torch.zeros_like(primal)
        cache_position=torch.arange(primal.shape[1],device=primal.device)
        position_ids=inputs.get("position_ids",cache_position.unsqueeze(0))
        mask_kwargs=dict(config=backbone.config,inputs_embeds=primal,
            attention_mask=inputs.get("attention_mask"),cache_position=cache_position,
            past_key_values=None,position_ids=position_ids)
        masks={"full_attention":create_causal_mask(**mask_kwargs)}
        if bool(getattr(backbone,"has_sliding_layers",False)):
            masks["sliding_attention"]=create_sliding_window_causal_mask(**mask_kwargs)
        positions=backbone.rotary_emb(primal,position_ids=position_ids)
        for layer in backbone.layers[:backbone.config.num_hidden_layers]:
            prefix=layer_names[id(layer)]+"."
            selected={n[len(prefix):]:p for n,p in factors.items() if n.startswith(prefix)}
            if not selected:raise ValueError("all decoder layers need qualified factor pairs")
            names=tuple(sorted(selected));parameters=tuple(selected[n] for n in names)
            covered.update(prefix+n for n in names)
            kwargs=dict(attention_mask=masks[getattr(layer,"attention_type","full_attention")],
                position_embeddings=positions,position_ids=position_ids,past_key_values=None,
                use_cache=False,cache_position=cache_position)
            if rematerialize:
                primal,direction=_LayerPairReplay.apply(layer,names,kwargs,feature_guard,primal,direction,*parameters)
            else:
                primal,direction=_layer_pair(layer,names,kwargs,primal,direction,parameters)
        if covered!=set(factors):raise ValueError("adapters outside decoder layers are unqualified")
        zero=next(iter(factors.values())).new_zeros(())
        def tail(scale):
            hidden=backbone.norm(primal+scale*direction)
            return base.lm_head(hidden[:,slice(0,None),:])
        a,b=torch.func.jvp(tail,(zero,),(torch.ones_like(zero),))
        result=(a.float()+b.float() if a.dtype in (torch.bfloat16,torch.float16) or b.dtype in (torch.bfloat16,torch.float16) else a+b)
        if not bool(torch.isfinite(result).all()):raise ValueError("nonfinite pretrained JVP")
        return result
