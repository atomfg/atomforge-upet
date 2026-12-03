"""Reference values from upet's own ASE calculator, computed outside atomforge.

For every checkpoint in definitions.CHECKPOINTS, loads the pinned file (from
the plugin's cache, downloading it if needed; about 15 GB in all) with
``upet.ase.UPETCalculator(checkpoint_path=..., dtype=torch.float64)`` and
records energy, forces and stress on fixed structures, in both force modes
where the checkpoint has direct heads. Also records, per checkpoint, a central
finite-difference check of one force component and the energy change under a
rigid rotation, for the model notes, and upet's own list of models.

Run it in a scratch environment with the tested pins, from the plugin root:

    uv run --isolated --no-project --python 3.12 \
        --with upet==0.3.1 --with metatrain==2026.4.1 \
        --with metatomic-torch==0.1.19 --with metatomic-ase==0.1.4 \
        --with torch==2.14.1 --with numpy==2.5.4 --with ase==3.30.0 \
        --with filelock --with-editable . \
        python tests/upet_values.py tests/upet_values.json

Writes the JSON file rather than printing: the libraries print banners.
"""

import gc
import importlib.metadata
import json
import sys
import warnings

import numpy as np
from ase import Atoms
from ase.build import bulk, molecule

from atomforge_upet.cache import fetch_checkpoint, file_sha256
from atomforge_upet.definitions import CHECKPOINTS, REVISION, checkpoint_url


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


def ase_structure(atoms: Atoms) -> dict:
    return {
        "numbers": atoms.numbers.tolist(),
        "positions": atoms.positions.tolist(),
        "cell": np.asarray(atoms.cell).tolist(),
        "pbc": atoms.pbc.tolist(),
    }


def evaluate(calc, atoms: Atoms) -> dict:
    atoms = atoms.copy()
    atoms.calc = calc
    entry = {
        "energy": float(atoms.get_potential_energy()),
        "forces": atoms.get_forces().tolist(),
    }
    if atoms.pbc.all():
        entry["stress"] = atoms.get_stress().tolist()  # ASE Voigt order
    return entry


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


def main(out_path: str) -> None:
    import torch
    from upet import list_upet
    from upet.ase import UPETCalculator

    structs = structures()
    out = {
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("upet", "metatrain", "metatomic-torch", "torch", "ase")
        },
        "revision": REVISION,
        "upet_models": list_upet(print_summary=False),
        "structures": {name: ase_structure(a) for name, a in structs.items()},
        "models": {},
    }
    for (model, size, version), checkpoint in CHECKPOINTS.items():
        name = f"{model}-{size}-{version}"
        path = fetch_checkpoint(
            checkpoint_url(checkpoint.filename),
            checkpoint.sha256,
            checkpoint.filename,
        )
        record = {"sha256": file_sha256(path)}
        usable = {
            key: atoms
            for key, atoms in structs.items()
            if set(atoms.get_chemical_symbols()) <= checkpoint.elements
        }
        modes = ["conservative"] + (["direct"] if checkpoint.direct_heads else [])
        for mode in modes:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                calc = UPETCalculator(
                    checkpoint_path=str(path),
                    dtype=torch.float64,
                    device="cpu",
                    non_conservative=mode == "direct",
                    uncertainty_threshold=None,
                )
                record[mode] = {k: evaluate(calc, a) for k, a in usable.items()}
                if mode == "conservative":
                    record["finite_difference"] = finite_difference(
                        calc, usable["ethanol-rattled"]
                    )
                    record["rotation_energy_change_per_atom"] = {
                        k: rotation_change(calc, a) for k, a in usable.items()
                    }
            del calc
            gc.collect()
        out["models"][name] = record
        print(name, "done", file=sys.stderr, flush=True)
        with open(out_path, "w") as handle:
            json.dump(out, handle, indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
