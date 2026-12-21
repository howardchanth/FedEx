"""FedSA-only opt-in guard for single-process detached SFT diagnostics.

The model loss and its autograd graph do not pass through this helper.
Sample-axis truncation is not defined for zero-dimensional summary scalars.
"""
from functools import wraps
import torch

def install_scalar_metric_guard(accelerator):
    if getattr(accelerator, "_fedsa_scalar_metric_guard_installed", False):
        return
    original = accelerator.gather_for_metrics

    @wraps(original)
    def gather(input_data, use_gather_object=False):
        if (accelerator.num_processes == 1 and not use_gather_object
                and isinstance(input_data, torch.Tensor) and input_data.ndim == 0
                and not input_data.requires_grad):
            accelerator._fedsa_scalar_metric_guard_hits += 1
            return input_data.detach().reshape(1).cpu()
        return original(input_data, use_gather_object=use_gather_object)

    accelerator._fedsa_scalar_metric_guard_hits = 0
    accelerator._fedsa_scalar_metric_guard_installed = True
    accelerator.gather_for_metrics = gather
