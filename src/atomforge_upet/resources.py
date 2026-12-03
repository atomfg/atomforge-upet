"""Translate atomforge's resource names into torch's.

The checkpoints declare the devices cpu and cuda (metatomic's
``supported_devices``); MPS is not among them. Plain strings, so this can be
tested on the host without torch.
"""

from atomforge_core.resources.resource_models import ResolvedResources

_DEVICES = {"cpu": "cpu", "cuda": "cuda"}
_DTYPES = {"f32": "float32", "f64": "float64"}


def torch_device(resolved: ResolvedResources) -> str:
    """Name of the torch device, for torch.device(...)."""
    if resolved.accelerator is None:
        return "cpu"
    try:
        return _DEVICES[resolved.accelerator]
    except KeyError:
        raise ValueError(
            f"Unsupported accelerator for upet: {resolved.accelerator!r}"
        ) from None


def torch_dtype(resolved: ResolvedResources) -> str:
    """Name of the torch dtype, for getattr(torch, ...). The checkpoints are
    stored in float32, which is the default."""
    if resolved.precision is None:
        return "float32"
    try:
        return _DTYPES[resolved.precision]
    except KeyError:
        raise ValueError(
            f"Unsupported precision for upet: {resolved.precision!r}"
        ) from None
