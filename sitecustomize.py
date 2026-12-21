from __future__ import annotations
import os

# Auto-loaded by Python at interpreter startup (if discoverable on sys.path).
# Keep compatibility shims here so subprocesses (e.g. vLLM registry workers)
# receive the same Torch patches as the main process.


def _patch_torch_inductor_compat() -> None:
    try:
        import torch._inductor.ir as inductor_ir
    except Exception:
        return

    if not hasattr(inductor_ir, "get_free_symbols"):
        def get_free_symbols(expr):
            return getattr(expr, "free_symbols", set())

        inductor_ir.get_free_symbols = get_free_symbols

    if not hasattr(inductor_ir, "get_symbolic_inputs"):
        def get_symbolic_inputs(expr):
            symbolic_inputs = getattr(expr, "symbolic_inputs", None)
            if symbolic_inputs is not None:
                return symbolic_inputs
            return ()

        inductor_ir.get_symbolic_inputs = get_symbolic_inputs

    if not hasattr(inductor_ir, "gm_original_output_strides"):
        def gm_original_output_strides(*args, **kwargs):
            return ()

        inductor_ir.gm_original_output_strides = gm_original_output_strides

    if not hasattr(inductor_ir, "CuteDSLTemplateBuffer"):
        class CuteDSLTemplateBuffer:  # pragma: no cover - compat shim
            pass

        inductor_ir.CuteDSLTemplateBuffer = CuteDSLTemplateBuffer

    try:
        import torch._inductor.autotune_process as autotune_process
    except Exception:
        return

    if not hasattr(autotune_process, "CuteDSLBenchmarkRequest"):
        benchmark_request = getattr(autotune_process, "CUDABenchmarkRequest", object)
        autotune_process.CuteDSLBenchmarkRequest = benchmark_request

    try:
        import torch._inductor.utils as inductor_utils
    except Exception:
        return

    if not hasattr(inductor_utils, "OrderedSet"):
        class OrderedSet(set):  # pragma: no cover - compat shim
            pass

        inductor_utils.OrderedSet = OrderedSet


def _patch_torch_accelerator_compat() -> None:
    try:
        import torch
    except Exception:
        return
    if hasattr(torch, "accelerator"):
        return

    class _TorchAcceleratorCompat:
        def __getattr__(self, name):
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and hasattr(cuda, name):
                return getattr(cuda, name)
            raise AttributeError(name)

        @staticmethod
        def is_available() -> bool:
            cuda = getattr(torch, "cuda", None)
            return bool(cuda is not None and cuda.is_available())

        @staticmethod
        def device_count() -> int:
            cuda = getattr(torch, "cuda", None)
            if cuda is None:
                return 0
            try:
                return int(cuda.device_count())
            except Exception:
                return 0

        @staticmethod
        def current_accelerator():
            cuda = getattr(torch, "cuda", None)
            if cuda is not None and cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")

    torch.accelerator = _TorchAcceleratorCompat()


def _patch_torch_inductor_cse_generic() -> None:
    try:
        from torch._inductor.codegen.common import CSE
    except Exception:
        return
    if hasattr(CSE, "__class_getitem__"):
        return

    @classmethod
    def __class_getitem__(cls, _item):  # pragma: no cover - compat shim
        return cls

    CSE.__class_getitem__ = __class_getitem__


def _maybe_block_vllm_import() -> None:
    disable_vllm_import = os.environ.get("DISABLE_VLLM_IMPORT", "0").strip().lower()
    if disable_vllm_import not in {"1", "true", "yes", "on"}:
        return

    import builtins

    original_import = builtins.__import__
    if getattr(original_import, "_vllm_import_blocked", False):
        return

    def blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "vllm" or name.startswith("vllm."):
            raise ModuleNotFoundError(
                "vllm import is disabled by DISABLE_VLLM_IMPORT=1"
            )
        return original_import(name, globals, locals, fromlist, level)

    blocked_import._vllm_import_blocked = True
    builtins.__import__ = blocked_import


def _maybe_stub_torch_compile() -> None:
    if os.environ.get("FORCE_TORCH_COMPILE_STUB", "0").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return

    try:
        import torch
    except Exception:
        return

    original_compile = getattr(torch, "compile", None)
    if original_compile is None or getattr(original_compile, "_is_compile_stub", False):
        return

    def compile_stub(model=None, *args, **kwargs):  # pragma: no cover - runtime shim
        if model is None:
            def decorator(fn):
                return fn
            return decorator
        return model

    compile_stub._is_compile_stub = True
    torch.compile = compile_stub


_patch_torch_inductor_compat()
_patch_torch_inductor_cse_generic()
_patch_torch_accelerator_compat()
_maybe_block_vllm_import()
_maybe_stub_torch_compile()
