"""The atomforge-testing contracts for the upet kind.

    uv run pytest                            # wiring
    uv run pytest --atomforge-environment    # + the model environment resolves
    uv run pytest --atomforge-runtime        # + runs the model

The case's spec is pet-mad-xs-1.6.0 (21 MB, 4.9 million parameters), which
fits CI's runners; PET-OAM-XL (2.9 GB, 730 million parameters) does not run
the contracts there. This module runs conservative forces;
test_contracts_direct.py runs direct forces, in a module of its own so that
its references (named by variant, not by settings) are kept apart.
--atomforge-all-variants runs all 30 checkpoints here (about 15 GB of
downloads; the XL models need at least 3 GB of memory at f32, 6 GB at f64).
Select one checkpoint per command (-k pet-omat-l-1.0.0): the worker keeps
every model it has loaded, and all 30 together do not fit in memory.
"""

import shutil
from pathlib import Path

from atomforge_core.model.weights import LocalWeights
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData
from atomforge_testing import ModelManifestCase, ModelPhysics, ModelPluginContract

from atomforge_upet.cache import fetch_checkpoint
from atomforge_upet.definitions import checkpoint_for, checkpoint_url
from atomforge_upet.manifest import upet_manifest

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def conservative_spec(model_cls):
    return model_cls(model="pet-mad", size="xs", version="1.6.0")


def carbon_diamond() -> StructureData:
    """The runtime structure: a cubic diamond cell, slightly displaced. The
    default (bulk Si for stress) is outside PET-SPICE's elements (H, C, N, O,
    F, P, S, Cl, Br, I); carbon is in every variant's."""
    a = 3.567
    fractional = [
        (0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0),
        (0.25, 0.25, 0.25), (0.25, 0.75, 0.75), (0.75, 0.25, 0.75), (0.75, 0.75, 0.25),
    ]  # fmt: skip
    positions = [
        [a * x + 0.02 * ((i % 3) - 1), a * y, a * z]
        for i, (x, y, z) in enumerate(fractional)
    ]
    return StructureData(
        numbers=[6] * 8,
        positions=positions,
        cell=[[a, 0, 0], [0, a, 0], [0, 0, a]],
        pbc=[True, True, True],
    )


def upet_local_weights(spec, directory: Path) -> LocalWeights:
    # The variant's own pinned checkpoint, from the plugin's cache (urllib and
    # filelock only, so it runs in the test process), under its upet name.
    checkpoint = checkpoint_for(spec)
    path = directory / checkpoint.filename
    source = fetch_checkpoint(
        checkpoint_url(checkpoint.filename), checkpoint.sha256, checkpoint.filename
    )
    shutil.copyfile(source, path)
    return LocalWeights(path)


def case(spec_factory, physics: ModelPhysics, variants=None) -> ModelManifestCase:
    return ModelManifestCase(
        manifest=upet_manifest,
        entry_point_name="upet",
        entry_point_package="atomforge-upet",
        pyproject_path=PYPROJECT,
        expected_entry_point_target="atomforge_upet.manifest:upet_manifest",
        model_spec_factory=spec_factory,
        runtime_structure=carbon_diamond(),
        runtime_exec_resources=ExecutionResources(accelerator="cpu", precision="f32"),
        physics=physics,
        variants=variants,
        local_weights_factory=upet_local_weights,
    )


class TestUPETConservative(ModelPluginContract):
    # PET is not rotationally equivariant by construction: "By design, UPET
    # models are not exactly equivariant with respect to rotations and
    # inversions" (upet's ASE usage docs); PET learns the symmetry from data
    # (Pozdnyakov and Ceriotti, arXiv:2305.19302). Forces and stress are
    # derivatives of the energy in this mode.
    manifest_case = case(conservative_spec, ModelPhysics(rotation_invariant=False))
