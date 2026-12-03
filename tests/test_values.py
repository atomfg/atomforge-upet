"""atomforge's numbers against upet's own, computed outside atomforge by
upet_values.py with upet's ASE calculator (built by name, as a user of upet
would), at float64, for every checkpoint and both force modes, and for
PET-OMol on charged and open-shell molecules. Also checks the pinned hashes
against the files upet loads by name, and the checkpoint table against upet's
own list of models.

By default the runtime tests run the checkpoints of at most 60 MB, the
default spec's pet-mad-s-1.6.0 and pet-omol-s-1.0.0 (12 of 30, about 435 MB
of downloads), which fit CI. --atomforge-all-variants runs all 30 (about
15 GB; PET-OAM-XL and PET-OMat-XL need at least 6 GB of memory each at f64).

    uv run pytest --atomforge-runtime tests/test_values.py
    uv run pytest --atomforge-runtime --atomforge-all-variants tests/test_values.py
"""

import json
from pathlib import Path

import numpy as np
import pytest
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ExecutionResources
from atomforge_core.structure import StructureData

from atomforge_upet.definitions import CHECKPOINTS
from atomforge_upet.spec import UPET

VALUES = json.loads((Path(__file__).parent / "upet_values.json").read_text())
CPU_F64 = ExecutionResources(accelerator="cpu", precision="f64", strict=True)
DEFAULT_MAX_BYTES = 60_000_000
# Run by default whatever their size: the default spec (UPET()) and the
# smallest checkpoint that reads charge and spin.
DEFAULT_INCLUDE = {"pet-mad-s-1.6.0", "pet-omol-s-1.0.0"}

# The same checkpoint, calculator and device at float64: what remains is
# float64 rounding.
ENERGY_PER_ATOM = 1e-6  # eV
ENERGIES = 1e-6  # eV, per atom
FORCES = 1e-5  # eV/Å
STRESS = 1e-6  # eV/Å³


def _cases():
    for (model, size, version), checkpoint in CHECKPOINTS.items():
        modes = ["conservative"] + (["direct"] if checkpoint.direct_heads else [])
        for mode in modes:
            yield pytest.param(
                (model, size, version), mode, id=f"{model}-{size}-{version}-{mode}"
            )


@pytest.fixture
def fresh_backend():
    """A backend (and worker) of its own for each test. A worker keeps every
    model session it has loaded, and the 30 checkpoints at f64 do not fit in
    memory together."""
    import atomforge.backend.subprocess as subprocess_backend

    with subprocess_backend.SubprocessBackend() as backend:
        yield backend


def skip_unless_selected(request, key) -> None:
    checkpoint = CHECKPOINTS[key]
    all_variants = request.config.getoption("atomforge_all_variants", default=False)
    if (
        checkpoint.size > DEFAULT_MAX_BYTES
        and "-".join(key) not in DEFAULT_INCLUDE
        and not all_variants
    ):
        pytest.skip(
            f"{checkpoint.filename} is {checkpoint.size / 1e6:.0f} MB; "
            "pass --atomforge-all-variants to run it"
        )


def single_point(backend, spec: UPET, structure: StructureData):
    from atomforge_builtins.task.single_point import SinglePoint

    properties = {Property.ENERGY, Property.ENERGIES, Property.FORCES}
    if all(structure.pbc):
        properties.add(Property.STRESS)
    task = SinglePoint(structure=structure, properties=frozenset(properties))
    return backend.execute(task, model=spec, exec_resources=CPU_F64)


def voigt(stress) -> list[float]:
    s = np.asarray(stress)
    return [s[0, 0], s[1, 1], s[2, 2], s[1, 2], s[0, 2], s[0, 1]]


def check(result, expected, n_atoms: int) -> None:
    assert abs(result.energy - expected["energy"]) / n_atoms <= ENERGY_PER_ATOM
    np.testing.assert_allclose(
        np.asarray(result.forces), expected["forces"], rtol=0, atol=FORCES
    )
    if "stress" in expected:
        np.testing.assert_allclose(
            voigt(result.stress), expected["stress"], rtol=0, atol=STRESS
        )
    # Recorded since the values were built by name; the XL records predate it.
    if "energies" in expected:
        np.testing.assert_allclose(
            np.asarray(result.energies), expected["energies"], rtol=0, atol=ENERGIES
        )


def test_pins_match_the_checkpoints_upet_loads():
    assert set(VALUES["models"]) == {"-".join(key) for key in CHECKPOINTS}
    for key, checkpoint in CHECKPOINTS.items():
        assert VALUES["models"]["-".join(key)]["sha256"] == checkpoint.sha256


def test_checkpoints_are_the_models_upet_lists():
    listed = {(m["model"], m["size"], m["version"]) for m in VALUES["upet_models"]}
    assert listed == set(CHECKPOINTS)


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize(("key", "mode"), list(_cases()))
def test_matches_upet(fresh_backend, request, key, mode):
    skip_unless_selected(request, key)
    model, size, version = key
    spec = UPET(model=model, size=size, version=version, force_mode=mode)
    expected_by_structure = VALUES["models"]["-".join(key)][mode]
    assert expected_by_structure
    for name, expected in expected_by_structure.items():
        structure = StructureData(**VALUES["structures"][name])
        result = single_point(fresh_backend, spec, structure)
        check(result, expected, len(structure.numbers))


CHARGE_READERS = [key for key, c in CHECKPOINTS.items() if c.reads_charge_and_spin]


def test_charged_values_depend_on_charge_and_spin():
    """The charged and open-shell references differ from the same geometry as
    a neutral singlet, so a plugin that dropped charge or spin would fail
    test_matches_upet_with_charge_and_spin."""
    assert CHARGE_READERS
    for key in CHARGE_READERS:
        charged = VALUES["models"]["-".join(key)]["charged"]
        assert len(charged) == 3
        for name, expected in charged.items():
            structure = VALUES["structures"][name]
            assert (structure["charge"], structure["spin_multiplicity"]) != (0, 1)
            n_atoms = len(structure["numbers"])
            change = abs(expected["energy"] - expected["neutral_singlet_energy"])
            assert change / n_atoms > 100 * ENERGY_PER_ATOM


@pytest.mark.atomforge_runtime
@pytest.mark.parametrize("key", CHARGE_READERS, ids="-".join)
def test_matches_upet_with_charge_and_spin(fresh_backend, request, key):
    skip_unless_selected(request, key)
    model, size, version = key
    spec = UPET(model=model, size=size, version=version)
    for name, expected in VALUES["models"]["-".join(key)]["charged"].items():
        structure = StructureData(**VALUES["structures"][name])
        assert structure.charge is not None
        result = single_point(fresh_backend, spec, structure)
        check(result, expected, len(structure.numbers))
