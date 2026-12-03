# atomforge-upet

atomforge model plugin for the universal interatomic potentials published by
[upet](https://github.com/lab-cosmo/upet): PET-MAD, PET-OAM, PET-OMat,
PET-OMAD, PET-OMATPES, PET-OMol, PET-MOLS and PET-SPICE, all on the Point Edge
Transformer (PET) architecture. It returns energy, per-atom energies, forces
and stress, with forces and stress either as derivatives of the energy or from
the checkpoints' direct heads.

```python
from atomforge_upet import UPET

UPET()                                              # pet-mad-s-1.6.0
UPET(model="pet-oam", size="xl", version="1.0.0")   # Matbench Discovery's pet-oam-xl-1.0.0
UPET(model="pet-omat", size="s", force_mode="direct")
```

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
  f32" below).
- The references of the two XL checkpoints were recorded but have not been
  checked by a second run.

## Model notes

- **Package.** [upet](https://pypi.org/project/upet/) 0.3.1 (BSD-3-Clause),
  on metatrain 2026.4.1, metatomic-torch 0.1.19 and metatomic-ase 0.1.4, with
  torch 2.14.1 and Python 3.12 in `tested`. metatomic-torch 0.1.19 caps torch
  below 2.15, and torch 2.14 has no CPython 3.15 wheels, so `latest` is capped
  below Python 3.15. upet also installs nvalchemi-toolkit-ops and warp-lang
  (warp prints a banner when it loads).
- **Weights.** upet downloads `models/<model>-<size>-v<version>.ckpt` from
  the head of [lab-cosmo/upet](https://huggingface.co/lab-cosmo/upet),
  unpinned. The tested profile pins commit
  `c6c1b881df213680ea946953510f6d4ae5ea43c7` (the head on 2026-12-03, last
  changed 2026-11-15) and each file's LFS sha256. The 30 checkpoints are every
  file in `models/` at that commit, and the models `upet.list_upet()` lists
  (checked by `test_values.py`). `upet_values.py` builds each reference
  calculator by name, as a user of upet would, and records the hash of the
  file upet loads; `test_values.py` checks it against the pin. (The two XL
  records were kept from the first recording, made from the pinned files, to
  avoid loading the XL models again.) No account or token is needed.
  `pet-oam-xl-1.0.0` is Matbench Discovery's `pet-oam-xl-1.0.0` (sha256
  `c3a67cd0…`), evaluated there with upet 0.1.0; upet 0.1.0 and 0.3.1 agree to
  float32 precision on it (screening spike, atomfg workspace).
- **Training data and level of theory.** From upet's
  [model documentation](https://lab-cosmo.github.io/upet/latest/models.html)
  and the `UPETCalculator` docstring: PET-MAD 1.5 and 1.6 are pretrained on
  OMat24 and trained on MAD-1.5/1.6 at r2SCAN; PET-MAD 1.0.2 and 1.1.0 (legacy)
  on MAD-1.0 at PBEsol; PET-OMat on OMat24 (PBE/PBE+U); PET-OAM on OMat24 then
  sAlex and MPtrj; PET-OMAD (legacy) on OMat24 then MAD-1.0 (PBEsol);
  PET-OMATPES on OMat24 then MatPES (r2SCAN); PET-OMol on OMol25 (ωB97M-V);
  PET-MOLS on a CSD subsample (PBE0+MBD); PET-SPICE on SPICE (ωB97M-D3).
- **Elements.** The atomic types of each loaded checkpoint (recorded with
  the output names and requested inputs in `upet_values.json`, which
  `test_spec.py` checks the table in `definitions.py` against), declared per
  variant: H to No (102) for most; H to Pu without Po, At, Rn, Fr, Ra for the
  0.1.x L models; H to Rn without At for PET-MAD 1.0.2/1.1.0 and PET-MOLS;
  H to Bi for PET-OMol; H, C, N, O, F, P, S, Cl, Br, I for PET-SPICE. No
  periodicity limit: every model runs isolated and periodic structures.
- **Calling.** `upet.ase.UPETCalculator(checkpoint_path=...)`, which loads the
  checkpoint with metatrain, exports and scripts it, and wraps metatomic's
  ASE calculator. The executor calls the calculator's `calculate` once per
  compute for all requested properties, bypassing ASE's result cache, which
  does not notice a change of charge or spin in `atoms.info`. The uncertainty
  warning is switched off (`uncertainty_threshold=None`), which does not
  change the results.
- **Outputs.** Energy (eV), per-atom energies (which sum to the energy),
  forces (eV/Å) and stress (eV/Å³, ASE's sign convention, ASE's Voigt order,
  converted to 3×3). Stress for a structure not periodic in all three
  directions is an error. In direct mode metatomic removes the net force of
  the direct head's forces.
- **Physics.** Conservative mode: forces and stress are derivatives of the
  energy, by autograd. Direct mode: forces and stress come from separate
  output heads (`non_conservative_force`, `non_conservative_stress`), so
  `conservative_forces=False`. Rotation invariance is not built in: "By
  design, UPET models are not exactly equivariant with respect to rotations
  and inversions" ([upet ASE docs](https://lab-cosmo.github.io/upet/latest/usage/ase.html));
  PET is not intrinsically equivariant and learns the symmetry from data
  ([Pozdnyakov and Ceriotti](https://arxiv.org/abs/2305.19302)). So
  `rotation_invariant=False` in both modes. For every checkpoint,
  `upet_values.py` records the energy change under a rigid rotation and a
  finite-difference check of a conservative force (in `upet_values.json`), at
  float64. The forces match minus the central difference of the energy
  (step 1e-3 Å, rattled ethanol) within 1e-5 eV/Å for all 30. A rotation by
  37° changes the energy by between 5e-5 and 6e-3 eV/atom, depending on the
  checkpoint and structure: not invariant, as declared.
- **Direct heads, measured.** In `upet_values.json` (upet's own calculator,
  f64), the direct stress of PET-MAD 1.5 and 1.6 and of PET-OMAD xs and s is
  close to zero: 7 to 260 times smaller than the conservative stress on the
  three periodic structures. For the other checkpoints the largest stress
  components agree within a factor of ten, except PET-OMAD-L, whose direct
  stress on rattled diamond is 19 times larger and whose direct forces differ
  from its conservative ones by up to 4.2 eV/Å. Prefer
  `force_mode="conservative"` where stress matters.
- **Absolute energies at f32.** PET-MOLS and PET-SPICE predict total DFT
  energies (about -470 eV/atom for ethanol, against about -5 eV/atom for the
  other models), and metatomic sums them in the model's dtype. At f32 the
  total is then rounded to the float32 spacing (4.9e-4 eV at 4000 eV), about
  5e-5 eV/atom for a 9-atom molecule. Use f64 where that matters.
- **Resources.** CPU and CUDA, at f32 and f64. Every checkpoint declares the
  devices `cuda` and `cpu` (metatomic's `supported_devices`), not MPS. They
  are stored in float32; upet's calculator casts the model to float64 on
  request. CUDA is declared from upet's support for it; the plugin has not yet
  run on an NVIDIA GPU. TF32 stays off (float32 matmul precision `highest`,
  set around each compute).
- **Global state.** Loading does not change torch's default dtype. Importing
  upet sets TorchScript's fusion strategy for the process
  (`torch.jit.set_fusion_strategy([("DYNAMIC", 10)])`), the same for every
  session.
- **Local weights.** `UPETCalculator` loads any metatrain checkpoint of a PET
  model (it holds the architecture and the parameters), so `weights` replaces
  `model`, `size` and `version`, which are `None` with local weights. upet
  reads the model name from a file named like its own checkpoints, for the
  model's metadata only. Nothing is declared about a local checkpoint: no
  element limit, and neither charge nor spin is read (a local PET-OMol
  checkpoint cannot take a charge), and `force_mode="direct"` is not checked
  until upet loads it.
- **Files outside the environment.** The plugin's cache (above); with
  `latest`, the Hugging Face cache (`~/.cache/huggingface/hub`). warp writes a
  kernel cache (`~/Library/Caches/warp` on macOS, `~/.cache/warp` on Linux).
- **Not exposed.** upet's rotational averaging (`rotational_average_order`),
  its uncertainty outputs, the DOS model (PET-MAD-DOS), direct forces with
  conservative stress (upet's `non_conservative="forces"`), and D3 dispersion.
