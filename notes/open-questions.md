# Open questions

- **References are named by variant, not settings (atomforge-testing).**
  `test_matches_reference` names its file `<kind>-<variant>-<structure>`, so
  two test classes that run the same variant with different settings
  (`force_mode="conservative"` and `"direct"`) share a reference, and the
  second fails against the first's forces. The plugin keeps the direct class in
  its own module (`tests/test_contracts_direct.py`), whose references
  pytest-datadir keeps in `tests/test_contracts_direct/`. A reference name that
  includes the settings payload (or a case field for it) would remove the
  need.
- **`--atomforge-all-variants` with a setting not valid for every variant
  (atomforge-testing).** The flag applies the case's settings to every
  generated variant, and `force_mode="direct"` is invalid for checkpoints
  without direct heads (PET-MAD 1.0.2, PET-OMol, PET-MOLS, PET-SPICE), so the
  direct class names its variant explicitly and runs only `pet-mad-xs-1.6.0`
  even with the flag. `test_values.py` covers the direct heads of every other
  checkpoint against upet's own values. A way to run "every variant valid
  with these settings" would close the gap.
- **A worker keeps every session (atomforge).** `--atomforge-all-variants`
  over the 30 checkpoints in one pytest session loads each into the same
  worker, at f32 and f64, per environment profile, and nothing is released:
  the first attempt reached 41 GB per worker and 93 GB of swap before it was
  stopped. `test_values.py` now uses a backend per test, and the contracts
  are run one checkpoint per command (`-k <variant>`). A session limit or
  eviction in the backend, or a per-variant backend in the runtime contracts,
  would let the flag work as written.
- **PET-OMol direct forces.** PET-OMol has a direct force head but no direct
  stress head. `force_mode="direct"` needs both, so PET-OMol runs conservative
  only. upet's `non_conservative="forces"` (direct forces, conservative
  stress) would reach it; it could be a third `force_mode` value if wanted.
- **Direct stress of PET-MAD 1.5/1.6 and PET-OMAD xs/s.** upet's own
  calculator returns direct stresses 7 to 260 times smaller than the
  conservative ones on Si, Cu and C cells (`upet_values.json`), and
  PET-OMAD-L's direct stress on rattled diamond is 19 times larger than its
  conservative stress, with direct forces up to 4.2 eV/Å off. The plugin passes these through unchanged (the
  value test checks it matches upet). Perhaps those heads were not trained on
  stress in the final stage; worth asking upstream before anyone uses direct
  stress from them. The contracts' direct class runs `pet-mad-xs-1.6.0`, whose
  direct stress is one of the near-zero ones; the contracts do not check
  stress values against the conservative stress, so they pass.
- **f32 tolerances against absolute energies (not loosened).** Run one
  checkpoint at a time with `--atomforge-all-variants`, the conservative
  contracts pass for 26 of the 28 non-XL checkpoints (the XL ones were not
  run through the contracts, to spare memory; `test_values.py` covers them).
  PET-MOLS-S (1.0.0, 1.1.0) and PET-SPICE (S, L) fail on the molecule:
  `test_matches_reference` (f32 run against the f64-recorded reference:
  8.7e-5 to 9.4e-5 eV/atom off, tolerance 1e-5) and, for PET-MOLS-S 1.0.0 and
  PET-SPICE-L, `test_per_atom_energies_sum_to_energy` (1.23e-5 and
  8.27e-5 eV/atom, tolerance 1e-5). These models predict total DFT energies,
  about -469 eV/atom for ethanol, and the float32 spacing at a 4200 eV total
  is 4.9e-4 eV (5e-5 eV/atom over 9 atoms): the f32 default tolerances are
  below float32 resolution for them. Bulk and slab pass. The case's
  checkpoint (pet-mad-xs-1.6.0, about -5.5 eV/atom) is not affected. A
  relative or magnitude-aware energy tolerance in atomforge-testing would fit
  such models; the plugin does not change any tolerance.
- **Rotational averaging.** upet offers `rotational_average_order` (an average
  over a Lebedev grid of rotations), which makes the results closer to
  rotation invariant at a multiple of the cost. Not exposed. It would be a
  Setting, and with it the rotation contracts could perhaps run with a
  tolerance tied to the grid order.
- **CUDA** is declared (every checkpoint lists `cuda` in its
  `supported_devices`) but has not run. ROCm is not declared: upet depends on
  nvalchemi-toolkit-ops and warp-lang, whose GPU paths are NVIDIA's.
- **latest profile weights.** `latest` downloads the checkpoint of the same
  name at the Hugging Face repository's head, unverified, into the Hugging
  Face cache; a re-upload shows up in the reference contract. New checkpoints
  published after the pinned revision need a plugin update (a new `Version`
  literal and table entry), even under `latest`.
- **Charge and spin outside PET-OMol.** No other checkpoint reads them, so
  atomforge rejects a charged structure for those (as declared).
- **References of the other variants.** `tests/test_contracts/` holds the
  references of all 30 checkpoints, recorded (tested profile, cpu f64) by the
  first all-variants run. The 28 non-XL ones were then checked one checkpoint
  per run (above); the two XL ones were recorded but not re-run.
- **XL value records.** `upet_values.py` now builds its calculator by name
  through upet and records per-atom energies and capabilities. The two XL
  checkpoints were not re-run (`--keep`, to spare memory): their records are
  from the first recording (pinned files, no per-atom energies), and their
  capabilities from the screening probe's load of the same files (noted in
  `capabilities_source`). Re-running them by name needs about 6 GB at f64.
- **Local weights declare nothing.** `VariantInfo` for local weights reads
  neither charge nor spin, so a local PET-OMol checkpoint runs as a neutral
  singlet and a charged structure is rejected; `force_mode="direct"` is only
  checked when upet loads the file (its error then names "model None vNone").
  Declaring these would need facts read from the checkpoint before loading,
  which atomforge has no hook for.
