"""Opt-in, server-local exact surrogate replay; contains no clinical records."""
from __future__ import annotations
import json, math, os
from pathlib import Path
from types import SimpleNamespace
import torch

def validate_replay(payload):
    base, gradients = payload["base"], payload["gradients"]
    if not base or set(base) != set(gradients):
        raise ValueError("incomplete replay tensor coverage")
    settings = payload["settings"]
    if settings.get("ntk_gradient_source") != "all" or float(settings.get("ntk_leader_gradient_mix", 0)) != 0:
        raise ValueError("replay requires the all-worker, zero-leader-mix profile")
    workers = payload["workers"]
    if set(workers) != {"0","1","2"}:
        raise ValueError("missing replay worker")
    for w in workers.values():
        if w.get("ntk_reference_match_ratio",0) < .95 or w.get("ntk_gradient_transport_dtype") != "float32":
            raise ValueError("invalid replay worker coverage")
    for name, value in base.items():
        gradient = gradients[name]
        if not ("lora_A" in name or "lora_B" in name) or value.shape != gradient.shape:
            raise ValueError("invalid replay tensor")
        if not torch.isfinite(value).all() or not torch.isfinite(gradient).all():
            raise ValueError("nonfinite replay tensor")
    if not any("lora_B" in n and torch.count_nonzero(v) for n,v in base.items()):
        raise ValueError("collapsed replay LoRA-B")

def capture_replay(path, base, gradients, settings, workers):
    path=Path(path)
    if path.exists():
        raise FileExistsError("replay capture already exists; unique run required")
    payload={"schema":1,
        "base":{n:v.detach().cpu().to(torch.float64).clone() for n,v in base.items()},
        "gradients":{n:v.detach().cpu().to(torch.float32).clone() for n,v in gradients.items()},
        "settings":{k:v for k,v in settings.items() if k.startswith("ntk_") and isinstance(v,(str,int,float,bool,type(None)))},
        "workers":{str(k):dict(v) for k,v in workers.items()}}
    validate_replay(payload)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+".tmp")
    try:
        with temporary.open("xb") as f:
            torch.save(payload,f)
        temporary.chmod(0o600)
        os.replace(temporary,path)
    finally:
        if temporary.exists():temporary.unlink()
    metadata={"schema":1,"tensor_count":len(base),"worker_count":3,
        "reference_coverage_passed":True,"transport_dtype":"float32",
        "source_eta":float(settings["ntk_surrogate_eta"]),
        "clinical_records_saved":False,"remote_only":True}
    path.with_suffix(".json").write_text(json.dumps(metadata,indent=2))
    return metadata

def replay_update(payload, eta):
    validate_replay(payload)
    if not math.isfinite(eta) or eta < 0 or eta > 1:
        raise ValueError("eta outside diagnostic range [0,1]")
    base={n:v.clone() for n,v in payload["base"].items()}
    if eta==0:
        return base,{"eta":0,"adapter_scope":"leader_before_correction","relative_update_norm":0.,
                     "surrogate_update_complete":False}
    from src.algorithm.fedntk_lora_algorithm import FedNTKLoRAAlgorithm
    algorithm=FedNTKLoRAAlgorithm.__new__(FedNTKLoRAAlgorithm)
    settings=dict(payload["settings"],ntk_surrogate_eta=eta)
    algorithm._config=SimpleNamespace(algorithm_kwargs=settings)
    algorithm._current_phase="federated_round"
    algorithm._leader_gradients=lambda:{}
    if not algorithm._apply_surrogate_update(base,aggregated_gradients=payload["gradients"]):
        raise ValueError("incomplete replay update")
    algorithm._apply_hard_threshold_pruning(base)
    support=algorithm._lora_support_stats(base)
    if support["lora_B"]["all_zero"]:
        raise ValueError("replay LoRA-B collapsed")
    change=sum(float((base[n]-payload["base"][n]).square().sum()) for n in base)**.5
    norm=sum(float(v.square().sum()) for v in payload["base"].values())**.5
    return base,{"eta":eta,"adapter_scope":"aggregate_replay",
        "relative_update_norm":change/max(norm,1e-12),"update_norm":change,
        "surrogate_update_complete":True,"lora_support":support}
