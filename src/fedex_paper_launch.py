"""Fail-closed opt-in configuration for the verified paper workflow."""
from __future__ import annotations

from collections.abc import Mapping
import math
from src.fedex_paper_backend import BACKEND_KEY, validate_paper_backend

PAPER_KEYS = ("ntk_paper_objective", "ntk_paper_leader_step_size",
              "ntk_paper_leader_max_steps", "ntk_paper_leader_tolerance")


def paper_flag(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("0", "1", "true", "false"):
        return value.strip().lower() in ("1", "true")
    raise ValueError("invalid paper-objective boolean")


def _number(value, key):
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a positive finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be explicit and positive") from exc
    if not math.isfinite(number) or number <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    if key == "ntk_paper_leader_max_steps":
        if number != int(number):
            raise ValueError("leader max steps must be an integer")
        return int(number)
    return number


def validate_paper_model_execution(model_kwargs):
    """Reject explicitly unqualified paper execution, never alter legacy defaults.

    The paper launcher must also request eager attention explicitly. An absent
    attention option is not GPU qualification; the actual JVP model is guarded.
    """
    if not isinstance(model_kwargs, Mapping):
        raise ValueError("paper model execution requires a mapping")
    for name in ("load_in_4bit", "load_in_8bit", "use_gradient_checkpointing"):
        if model_kwargs.get(name, False) is not False:
            raise ValueError(f"paper JVP requires {name}=False")
    if model_kwargs.get("quantization_config") is not None:
        raise ValueError("paper JVP quantization configuration is unqualified")
    if model_kwargs.get("attn_implementation", "eager") != "eager":
        raise ValueError("paper JVP requires explicitly selected eager attention")


def normalize_paper_kwargs(algorithm_kwargs, model_kwargs):
    """Keep algorithm controls out of model constructors; reject contradictions."""
    if not isinstance(algorithm_kwargs, dict) or not isinstance(model_kwargs, dict):
        raise ValueError("paper kwargs require dictionaries")
    # Validate first so a failed migration leaves both mappings untouched.
    pending = {}
    for key in (*PAPER_KEYS, BACKEND_KEY):
        if key not in model_kwargs:
            continue
        convert = (validate_paper_backend if key == BACKEND_KEY else
                   paper_flag if key == "ntk_paper_objective" else lambda v: _number(v, key))
        value = convert(model_kwargs[key])
        if key in algorithm_kwargs and convert(algorithm_kwargs[key]) != value:
            raise ValueError(f"conflicting model/algorithm {key}")
        pending[key] = value
    requested = paper_flag(algorithm_kwargs.get("ntk_paper_objective",
                                                pending.get("ntk_paper_objective", False)))
    candidate = dict(algorithm_kwargs)
    candidate.update(pending)
    candidate["ntk_paper_objective"] = requested
    backend = validate_paper_backend(candidate.get(BACKEND_KEY, "whole_model"))
    if not requested and backend != "whole_model":
        raise ValueError("layer replay requires explicit paper objective mode")
    if requested:
        validate_paper_options(candidate)
        validate_paper_model_execution(model_kwargs)
    for key, value in pending.items():
        algorithm_kwargs.setdefault(key, value)
        model_kwargs.pop(key)
    if "ntk_paper_objective" in algorithm_kwargs:
        algorithm_kwargs["ntk_paper_objective"] = requested


def validate_paper_options(options):
    if not isinstance(options, Mapping) or not paper_flag(options.get("ntk_paper_objective", False)):
        raise ValueError("explicit paper mode is required")
    validate_paper_backend(options.get(BACKEND_KEY, "whole_model"))
    controls = {key: _number(options.get(key), key) for key in PAPER_KEYS[1:]}
    required_flags = {
        "ntk_enable_leader_init": True,
        "ntk_gradient_only_surrogate": True,
        "ntk_capture_local_gradients": False,
        "ntk_leader_init_use_standard_loss": False,
    }
    for key, expected in required_flags.items():
        if key not in options or paper_flag(options[key]) != expected:
            raise ValueError(f"paper mode requires {key}={expected}")
    for key, expected in (("ntk_gradient_source", "all"), ("ntk_site_weighting", "sample"),
                          ("ntk_gradient_transport_dtype", "float32")):
        if options.get(key) != expected:
            raise ValueError(f"paper mode requires {key}={expected}")
    if float(options.get("ntk_gradient_max_batches", 0)) != 0:
        raise ValueError("paper gradient collection must cover all records")
    return controls


def paper_environment_options(environment):
    """No leader budget/tolerance defaults: they need a declared validation plan."""
    if not paper_flag(environment.get("NTK_PAPER_OBJECTIVE", "0")):
        return None
    for name in ("FEDEX_CAPTURE_UPDATE_REPLAY", "FEDEX_UPDATE_CALIBRATION"):
        if paper_flag(environment.get(name, "0")):
            raise ValueError("legacy gradient-step replay/calibration is not a paper optimizer")
    if int(environment.get("ROUND", "2")) != 2:
        raise ValueError("paper mode requires exactly one initialization and one correction phase")
    return {
        "ntk_paper_objective": True,
        BACKEND_KEY: environment.get("NTK_PAPER_MEMORY_BACKEND", "whole_model"),
        "ntk_paper_leader_step_size": environment.get("NTK_PAPER_LEADER_STEP_SIZE"),
        "ntk_paper_leader_max_steps": environment.get("NTK_PAPER_LEADER_MAX_STEPS"),
        "ntk_paper_leader_tolerance": environment.get("NTK_PAPER_LEADER_TOLERANCE"),
        "ntk_enable_leader_init": True, "ntk_gradient_only_surrogate": True,
        "ntk_capture_local_gradients": False, "ntk_leader_init_use_standard_loss": False,
        "ntk_gradient_source": "all", "ntk_site_weighting": "sample",
        "ntk_gradient_transport_dtype": "float32",
        "ntk_gradient_max_batches": environment.get("NTK_GRADIENT_MAX_BATCHES", "0"),
    }


def preflight_paper_environment(environment):
    options = paper_environment_options(environment)
    if options is None:
        return None
    validate_paper_options(options)
    from src.fedex_paper_worker import PAPER_WORKFLOW_READY
    if not PAPER_WORKFLOW_READY:
        raise RuntimeError("paper workflow activation blocked: RNG/memory/end-to-end validation pending")
    return options
