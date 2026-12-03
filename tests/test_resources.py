"""Unit tests for the resource translation. They run on the host, without
torch, and cover the GPU mapping that CI cannot execute."""

import pytest
from atomforge_core.resources.resource_models import ResolvedResources

from atomforge_upet.definitions import UPETResourceCapabilities
from atomforge_upet.resources import torch_device, torch_dtype


def resolved(accelerator=None, precision=None):
    return ResolvedResources(accelerator=accelerator, precision=precision)


@pytest.mark.parametrize(
    ("accelerator", "expected"), [("cpu", "cpu"), ("cuda", "cuda"), (None, "cpu")]
)
def test_torch_device(accelerator, expected):
    assert torch_device(resolved(accelerator=accelerator)) == expected


@pytest.mark.parametrize(
    ("precision", "expected"),
    [("f32", "float32"), ("f64", "float64"), (None, "float32")],
)
def test_torch_dtype(precision, expected):
    assert torch_dtype(resolved(precision=precision)) == expected


def test_every_declared_capability_has_a_translation():
    for accelerator, precision in UPETResourceCapabilities.pairs():
        torch_device(resolved(accelerator=accelerator))
        torch_dtype(resolved(precision=precision))


@pytest.mark.parametrize("accelerator", ["mps", "rocm"])
def test_undeclared_accelerator_is_rejected(accelerator):
    with pytest.raises(ValueError, match=accelerator):
        torch_device(resolved(accelerator=accelerator))
