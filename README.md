# atomforge-upet

atomforge model plugin for the universal interatomic potentials published by
[upet](https://github.com/lab-cosmo/upet): PET-MAD, PET-OAM, PET-OMat,
PET-OMAD, PET-OMATPES, PET-OMol, PET-MOLS and PET-SPICE, all on the Point Edge
Transformer (PET) architecture. Forces and stress come either as derivatives
of the energy or from the checkpoints' direct heads.

```python
from atomforge_upet import UPET

UPET()                                              # pet-mad-s-1.6.0
UPET(model="pet-oam", size="xl", version="1.0.0")   # Matbench Discovery's pet-oam-xl-1.0.0
UPET(model="pet-omat", size="s", force_mode="direct")
```

Model kind: `upet`, with 30 checkpoints.

Properties:

- energy
- forces
- stress (structures periodic in all three directions)
- energies (per atom)

Resources:

- cpu: f32, f64
- cuda: f32, f64

## Spec

| Field | Role | Values |
|---|---|---|
| `model` | Variant | `pet-mad` (default), `pet-omat`, `pet-oam`, `pet-omad`, `pet-omatpes`, `pet-omol`, `pet-mols`, `pet-spice`; `None` with local weights |
| `size` | Variant | `xs`, `s`, `m`, `l`, `xl`, as published for the model |
| `version` | Variant | as published for the model and size |
| `force_mode` | Setting | `"conservative"` (default), `"direct"` |
| `weights` | local weights | a metatrain checkpoint (`.ckpt`) of a PET model, e.g. a fine-tuned one |

`size` and `version` may be left out. They are then chosen the way upet
chooses them: size `s` if the model has it, else `m`, `xs`, `l`, `xl`, and the
newest version. So `UPET(model="pet-oam")` is `pet-oam-l-0.1.1`. Variant names
follow upet's file names: `pet-oam-xl-1.0.0` is `pet-oam-xl-v1.0.0.ckpt`.

The 30 checkpoints (`atomforge model variants upet` lists them with their
training data):

| Model | Size: versions | Level of theory | Direct heads |
|---|---|---|---|
| `pet-mad` | xs: 1.5.0, 1.6.0; s: 1.0.2, 1.1.0, 1.5.0, 1.6.0; m: 1.6.0 | r2SCAN (1.5, 1.6), PBEsol (1.0.2, 1.1.0) | all but s-1.0.2 |
| `pet-omat` | xs, s, m: 0.2.0, 1.0.0; l: 0.1.0, 0.2.0, 1.0.0; xl: 1.0.0 | PBE/PBE+U | yes |
| `pet-oam` | l: 0.1.1; xl: 1.0.0 | PBE/PBE+U (Materials Project compatible) | yes |
| `pet-omad` | xs, s: 1.0.0; l: 0.1.0 | PBEsol | yes |
| `pet-omatpes` | l: 0.1.0 | r2SCAN | yes |
| `pet-omol` | s, m, l: 1.0.0 | ωB97M-V | no stress head |
| `pet-mols` | s: 1.0.0, 1.1.0 | PBE0+MBD | no |
| `pet-spice` | s, l: 0.2.0 | ωB97M-D3(BJ) | no |

`force_mode="direct"` takes forces and stress from the checkpoint's separate
output heads (upet's `non_conservative=True`), which upet describes as
typically two to three times faster. They are not derivatives of the energy,
so they need care in molecular dynamics. The spec rejects `"direct"` for a
checkpoint without both heads (PET-OMol has a direct force head but no
direct stress head). With local weights it cannot check: upet then raises
when the checkpoint lacks a head, with a message naming "model None vNone".

PET-OMol reads the structure's total charge and spin multiplicity
(`StructureData.charge`, `.spin_multiplicity`; a neutral singlet when they
are not given). The other models do not read them, and atomforge rejects a
charged structure for them. Local weights declare neither, whatever the
checkpoint: a local PET-OMol checkpoint runs as a neutral singlet, and a
charged structure is rejected.

## Weights and the cache

The checkpoints are files in the Hugging Face repository
[lab-cosmo/upet](https://huggingface.co/lab-cosmo/upet), `models/`. With the
`tested` environment profile (the default), the plugin downloads each one
from a fixed commit of that repository, checks it against the sha256 pinned in
`definitions.py`, and passes the file to upet. With `latest`, it downloads the
file of the same name at the repository's head through `huggingface_hub`,
into the Hugging Face cache, as upet itself does.

The tested profile's cache is `~/.atomforge/cache/upet/checkpoints/<sha256>/`,
or `$ATOMFORGE_UPET_CACHE_DIR`. Files are written under a lock and renamed
into place, so parallel workers download once. Nothing is removed
automatically; delete the folder to clear it. The checkpoints range from 13 MB
(`pet-mad-s-1.1.0`) to 2.9 GB (`pet-oam-xl-1.0.0`, `pet-omat-xl-1.0.0`);
all 30 are about 15 GB.

## Layout

```
src/atomforge_upet/
    definitions.py   checkpoints (revision, hashes, facts), properties, resources, metadata
    spec.py          the UPET spec
    environment.py   worker environment profiles
    cache.py         pinned checkpoint download
    executor.py      loads and runs the model (the only module that imports upet)
    resources.py     atomforge accelerator and precision -> torch
    manifest.py      the entry point's ModelManifest
tests/
    test_contracts.py         atomforge-testing contracts, conservative forces
    test_contracts_direct.py  the same with direct forces (own module: own references)
    test_spec.py        spec and definitions (host)
    test_cache.py       checkpoint download and hash check (host)
    test_resources.py   resource translation (host)
    test_values.py      atomforge against upet's own numbers (runtime)
    upet_values.py      computes upet_values.json outside atomforge
```

## Run the tests

```bash
uv run pytest                                          # wiring and host tests
uv run pytest --atomforge-environment                  # + worker environments resolve
uv run pytest --atomforge-runtime                      # + runs the models
```

The contracts run `pet-mad-xs-1.6.0` (21 MB). By default `test_values.py`
runs the checkpoints of at most 60 MB, the default spec's `pet-mad-s-1.6.0`
and `pet-omol-s-1.0.0` (12 checkpoints, about 435 MB), each in a worker of
its own.

To run every checkpoint (about 15 GB of downloads; the XL models need at
least 3 GB of memory at f32 and 6 GB at f64):

```bash
uv run pytest --atomforge-runtime --atomforge-all-variants tests/test_values.py
uv run pytest --atomforge-environment --atomforge-runtime --atomforge-all-variants \
    tests/test_contracts.py -k pet-omat-l-1.0.0        # one checkpoint at a time
```

Run the contracts for one checkpoint per command: a worker keeps every model
it has loaded, at each precision, so all 30 in one session need far more
memory than a workstation has. The direct contracts stay on
`pet-mad-xs-1.6.0`, since not every checkpoint has direct heads.

Known results of the per-checkpoint contract runs:

- PET-MOLS-S and PET-SPICE fail `test_matches_reference` (and, for PET-MOLS-S
  1.0.0 and PET-SPICE-L, `test_per_atom_energies_sum_to_energy`) on the
  molecule, by 1e-5 to 9e-5 eV/atom against a tolerance of 1e-5. These models
  predict total energies of about -469 eV/atom, and the contracts run at f32,
  whose resolution there is about 5e-5 eV/atom (see "Absolute energies at
  f32" in the
  [model notes](https://github.com/atomfg/atomforge-upet/blob/main/model_notes.md)).
- The references of the two XL checkpoints were recorded but have not been
  checked by a second run.

## Model notes

The [model notes](https://github.com/atomfg/atomforge-upet/blob/main/model_notes.md)
give the evidence behind each declaration: the package and its pins, the
pinned weights, training data, elements, outputs, physics, the direct heads,
precision, resources, global state and local weights.

## Licences

This plugin is licensed under the Apache License 2.0 (see `LICENSE`). It does
not include the model's code or weights: the worker environment installs the
model's packages, and the plugin downloads the weights, each under its own
terms.

- Code: [upet](https://github.com/lab-cosmo/upet) is under the
  [BSD 3-Clause License](https://github.com/lab-cosmo/upet/blob/main/LICENSE).
- Weights: the checkpoints in the Hugging Face repository
  [lab-cosmo/upet](https://huggingface.co/lab-cosmo/upet) are under the BSD
  3-Clause License, according to its model card. upet asks users to cite
  the article of each model they use; its
  [documentation](https://lab-cosmo.github.io/upet/latest/cite.html) lists
  them.
