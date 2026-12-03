"""Reference values from upet's own ASE calculator, computed outside atomforge.

For every checkpoint in definitions.CHECKPOINTS, builds upet's calculator by
name, ``upet.ase.UPETCalculator(model="<model>-<size>", version=...,
dtype=torch.float64)``, which downloads the checkpoint from the head of upet's
Hugging Face repository as upet does (about 15 GB in all). It records:

- the sha256 of the file upet loaded, which test_values.py compares with the
  plugin's pin;
- the loaded model's metatomic capabilities (atomic types, output names,
  requested inputs), which test_spec.py compares with definitions.py;
- energy, per-atom energies, forces and stress on fixed structures, in both
  force modes where the checkpoint has both direct heads;
- for the checkpoints that read charge and spin (PET-OMol), the same on
  charged and open-shell molecules, with charge and spin multiplicity set in
  atoms.info as metatomic reads them, and the energy of the same geometry as
  a neutral singlet;
- a central finite-difference check of one force component and the energy
  change under a rigid rotation, for the model notes; and upet's own list of
  models.

Run it in a scratch environment with the tested pins, from the plugin root:

    uv run --isolated --no-project --python 3.12 \
        --with upet==0.3.1 --with metatrain==2026.4.1 \
        --with metatomic-torch==0.1.19 --with metatomic-ase==0.1.4 \
        --with torch==2.14.1 --with numpy==2.5.4 --with ase==3.30.0 \
        --with-editable . \
        python tests/upet_values.py tests/upet_values.json [--keep NAME ...]

--keep NAME (a variant name, e.g. pet-oam-xl-1.0.0) keeps that checkpoint's
record from the existing file instead of loading it. Writes the JSON file
rather than printing: the libraries print banners.
"""

import gc
import importlib.metadata
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule

from atomforge_upet.cache import file_sha256
from atomforge_upet.definitions import CHECKPOINTS, REVISION


def structures() -> dict[str, Atoms]:
    rng = np.random.default_rng(7)
    out = {}
    si = bulk("Si", "diamond", a=5.43)
    out["Si-diamond-strained"] = si
    si.set_cell(si.cell * [1.02, 0.99, 1.0], scale_atoms=True)
    cu = bulk("Cu", "fcc", a=3.61, cubic=True).repeat((2, 2, 2))
    del cu[0]
    cu.positions += rng.normal(0, 0.05, cu.positions.shape)
    out["Cu-vacancy-rattled"] = cu
    c = bulk("C", "diamond", a=3.57, cubic=True)
    c.positions += rng.normal(0, 0.05, c.positions.shape)
    out["C-diamond-rattled"] = c
    ethanol = molecule("CH3CH2OH")
    ethanol.positions += rng.normal(0, 0.03, ethanol.positions.shape)
    ethanol.pbc = False
    out["ethanol-rattled"] = ethanol
    return out


def charged_structures() -> dict[str, Atoms]:
    """Molecules for the variants that read charge and spin, with
    ``info["charge"]`` and ``info["spin_multiplicity"]`` as metatomic reads
    them."""
    out = {}
    ammonium = molecule("CH4")
    ammonium.numbers[ammonium.numbers == 6] = 7
    ammonium.info.update(charge=1, spin_multiplicity=1)
    out["ammonium-cation"] = ammonium
    hydroxide = molecule("OH")
    hydroxide.info.update(charge=-1, spin_multiplicity=1)
    out["hydroxide-anion"] = hydroxide
    methyl = molecule("CH3")
    methyl.info.update(charge=0, spin_multiplicity=2)
    out["methyl-radical-doublet"] = methyl
    for atoms in out.values():
        atoms.pbc = False
    return out


def ase_structure(atoms: Atoms) -> dict:
    out = {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": np.asarray(atoms.cell).tolist(),
        "pbc": atoms.pbc.tolist(),
    }
    for key in ("charge", "spin_multiplicity"):
        if key in atoms.info:
            out[key] = atoms.info[key]
    return out


def evaluate(calc, atoms: Atoms) -> dict:
    atoms = atoms.copy()
    # ASE's result cache does not notice a change of atoms.info.
    calc.reset()
    atoms.calc = calc
    entry = {
        "energy": float(atoms.get_potential_energy()),
        "forces": atoms.get_forces().tolist(),
    }
    if atoms.pbc.all():
        entry["stress"] = atoms.get_stress().tolist()  # ASE Voigt order
    entry["energies"] = atoms.get_potential_energies().tolist()
    return entry


def neutral_singlet_energy(calc, atoms: Atoms) -> float:
    atoms = atoms.copy()
    atoms.info.pop("charge", None)
    atoms.info.pop("spin_multiplicity", None)
    calc.reset()
    atoms.calc = calc
    return float(atoms.get_potential_energy())


def capabilities(calc) -> dict:
    model = calc.calculator._model  # metatomic's AtomisticModel
    caps = model.capabilities()
    return {
        "atomic_types": [int(t) for t in caps.atomic_types],
        "outputs": sorted(caps.outputs),
        "requested_inputs": sorted(model.requested_inputs(use_new_names=True)),
    }


def finite_difference(calc, atoms: Atoms, index: int = 1, axis: int = 0) -> dict:
    atoms = atoms.copy()
    atoms.calc = calc
    analytic = float(atoms.get_forces()[index, axis])
    step = 1e-3
    energies = []
    for sign in (1, -1):
        displaced = atoms.copy()
        displaced.positions[index, axis] += sign * step
        displaced.calc = calc
        energies.append(displaced.get_potential_energy())
    return {"analytic": analytic, "fd": -(energies[0] - energies[1]) / (2 * step)}


def rotation_change(calc, atoms: Atoms) -> float:
    """|E(rotated) - E| per atom, eV, for a generic rigid rotation."""
    atoms = atoms.copy()
    atoms.calc = calc
    energy = atoms.get_potential_energy()
    rotated = atoms.copy()
    rotated.rotate(37, (1, 2, 3), rotate_cell=True)
    rotated.calc = calc
    return abs(rotated.get_potential_energy() - energy) / len(atoms)


def main(out_path: str, keep: list[str]) -> None:
    import torch
    from upet import list_upet
    from upet._models import _resolve_and_download_checkpoint
    from upet.ase import UPETCalculator

    previous = {}
    if keep:
        with open(out_path) as handle:
            previous = json.load(handle)["models"]
    structs = structures()
    charged = charged_structures()
    out = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("upet", "metatrain", "metatomic-torch", "torch", "ase")
        },
        "revision": REVISION,
        "upet_models": list_upet(print_summary=False),
        "structures": {
            name: ase_structure(a) for name, a in {**structs, **charged}.items()
        },
        "models": {},
    }
    for model, size, version in CHECKPOINTS:
        name = f"{model}-{size}-{version}"
        if name in keep:
            out["models"][name] = previous[name]
            continue
        # The file upet loads for this name (the function its calculator
        # calls; cached by huggingface_hub, so the calculator reuses it).
        _, _, path = _resolve_and_download_checkpoint(model, size, version)
        record = {"sha256": file_sha256(Path(path))}
        modes = ["conservative", "direct"]
        for mode in modes:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    calc = UPETCalculator(
                        model=f"{model}-{size}",
                        version=version,
                        dtype=torch.float64,
                        device="cpu",
                        non_conservative=mode == "direct",
                        uncertainty_threshold=None,
                    )
                except NotImplementedError:  # no direct force or stress head
                    continue
                if mode == "conservative":
                    record["capabilities"] = capabilities(calc)
                types = set(record["capabilities"]["atomic_types"])
                usable = {
                    key: atoms
                    for key, atoms in structs.items()
                    if set(atoms.numbers) <= types
                }
                record[mode] = {k: evaluate(calc, a) for k, a in usable.items()}
                if mode == "conservative":
                    record["finite_difference"] = finite_difference(
                        calc, usable["ethanol-rattled"]
                    )
                    record["rotation_energy_change_per_atom"] = {
                        k: rotation_change(calc, a) for k, a in usable.items()
                    }
                    requested = set(record["capabilities"]["requested_inputs"])
                    if {"charge", "spin_multiplicity"} <= requested:
                        record["charged"] = {
                            k: {
                                **evaluate(calc, a),
                                "neutral_singlet_energy": neutral_singlet_energy(
                                    calc, a
                                ),
                            }
                            for k, a in charged.items()
                        }
            del calc
            gc.collect()
        out["models"][name] = record
        print(name, "done", file=sys.stderr, flush=True)
        with open(out_path, "w") as handle:
            json.dump(out, handle, indent=1)


if __name__ == "__main__":
    args = sys.argv[1:]
    keep = args[args.index("--keep") + 1 :] if "--keep" in args else []
    main(args[0], keep)
