from contextlib import contextmanager
from pathlib import Path

from atomforge_core.model.executor import ModelExecutor
from atomforge_core.model.result import ModelResult
from atomforge_core.property import Property
from atomforge_core.resources.resource_models import ResolvedResources
from atomforge_core.structure import StructureData

from atomforge_upet.cache import fetch_checkpoint
from atomforge_upet.definitions import HF_REPO, checkpoint_for, checkpoint_url
from atomforge_upet.resources import torch_device, torch_dtype
from atomforge_upet.spec import UPET


class UPETExecutor(ModelExecutor[UPET]):
    """Runs a PET model through upet's ASE calculator, from a checkpoint file:
    the pinned one from the plugin's cache (tested profile), the newest one
    upet's Hugging Face repository has under that name (latest profile), or
    the local weights, whose hash atomforge has checked."""

    def __init__(self, spec: UPET, resolved_resources: ResolvedResources) -> None:
        super().__init__(spec, resolved_resources)
        import torch
        from upet.ase import UPETCalculator

        self._torch = torch
        path = self._checkpoint(spec)
        self._calc = UPETCalculator(
            checkpoint_path=str(path),
            dtype=getattr(torch, torch_dtype(resolved_resources)),
            device=torch_device(resolved_resources),
            non_conservative=spec.force_mode == "direct",
            # The calculator would otherwise also evaluate the uncertainty
            # head on every call, only to warn above this threshold; it does
            # not change the results.
            uncertainty_threshold=None,
        )
        # Loading does not change torch's default dtype (the calculator casts
        # the model to the requested dtype instead). Read it anyway and set it
        # around each compute, so that another session in the same worker
        # cannot change it under this one.
        self._default_dtype = torch.get_default_dtype()

    @staticmethod
    def _checkpoint(spec: UPET) -> Path:
        if spec.weights is not None:
            return spec.weights.path
        checkpoint = checkpoint_for(spec)
        if spec.environment_profile == "tested":
            return fetch_checkpoint(
                checkpoint_url(checkpoint.filename),
                checkpoint.sha256,
                checkpoint.filename,
            )
        # latest: the file under the same name at the repository's head, so
        # that a re-upload shows up here (and in the reference contract), not
        # in the tested profile.
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                HF_REPO, checkpoint.filename, subfolder="models", revision="main"
            )
        )

    @contextmanager
    def _model_state(self):
        torch = self._torch
        dtype = torch.get_default_dtype()
        matmul = torch.get_float32_matmul_precision()
        torch.set_default_dtype(self._default_dtype)
        # Strict float32: no TF32 in matrix multiplication.
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_default_dtype(dtype)
            torch.set_float32_matmul_precision(matmul)

    def compute(
        self, structure: StructureData, properties: frozenset[Property]
    ) -> ModelResult:
        import numpy as np
        from ase import Atoms
        from ase.calculators.calculator import all_changes

        if Property.STRESS in properties and not all(structure.pbc):
            raise ValueError(
                "stress needs a structure periodic in all three directions"
            )

        atoms = Atoms(**structure.to_ase_dict())
        # Read by metatomic's calculator for the variants that request them
        # (PET-OMol); atomforge gives those variants a neutral singlet for
        # None and rejects a charged structure for the others.
        if structure.charge is not None:
            atoms.info["charge"] = structure.charge
        if structure.spin_multiplicity is not None:
            atoms.info["spin_multiplicity"] = structure.spin_multiplicity
        # One call for every requested property, without ASE's result cache,
        # which compares positions, numbers, cell and pbc but not the charge
        # and spin in atoms.info.
        names = [_ASE_NAMES[p] for p in properties if p in _ASE_NAMES]
        with self._model_state():
            self._calc.calculate(atoms, names, all_changes)
        results = self._calc.results

        energy = forces = stress = energies = None
        if Property.ENERGY in properties:
            energy = float(results["energy"])
        if Property.ENERGIES in properties:
            energies = np.array(results["energies"], dtype=np.float64)
        if Property.FORCES in properties:
            forces = np.array(results["forces"], dtype=np.float64)
        if Property.STRESS in properties:
            # ASE's Voigt order: xx, yy, zz, yz, xz, xy.
            s = results["stress"]
            stress = np.array(
                [
                    [s[0], s[5], s[4]],
                    [s[5], s[1], s[3]],
                    [s[4], s[3], s[2]],
                ],
                dtype=np.float64,
            )
        return ModelResult(
            energy=energy, forces=forces, stress=stress, energies=energies
        )


_ASE_NAMES = {
    Property.ENERGY: "energy",
    Property.ENERGIES: "energies",
    Property.FORCES: "forces",
    Property.STRESS: "stress",
}
