from typing import Annotated, Literal
from warnings import warn

from atomforge_core.model.spec import ModelSpec, Setting, Variant
from atomforge_core.model.weights import LocalWeights
from pydantic import Field, model_validator

from atomforge_upet.definitions import (
    CHECKPOINTS,
    SIZE_PREFERENCE,
    model_kind,
    sizes_of,
    versions_of,
)

# The model families, sizes and versions of the checkpoints in upet's Hugging
# Face repository at the pinned revision (definitions.CHECKPOINTS). Not every
# combination exists; the spec rejects those that do not.
ModelName = Literal[
    "pet-mad",
    "pet-omat",
    "pet-oam",
    "pet-omad",
    "pet-omatpes",
    "pet-omol",
    "pet-mols",
    "pet-spice",
]
Size = Literal["xs", "s", "m", "l", "xl"]
Version = Literal[
    "0.1.0", "0.1.1", "0.2.0", "1.0.0", "1.0.2", "1.1.0", "1.5.0", "1.6.0"
]


class UPET(ModelSpec):
    """A PET model published by upet (PET-MAD, PET-OAM, PET-OMat, ...), or a
    local metatrain checkpoint of one.

    ``size`` and ``version`` may be left out: they are then resolved the way
    upet resolves them, from the checkpoints at the pinned revision (size
    ``s``, else ``m``, ``xs``, ``l``, ``xl``; the newest version), so that
    ``UPET(model="pet-oam")`` is ``pet-oam-l-0.1.1``.
    """

    environment_profile: Literal["tested", "latest"] = "tested"
    kind: Literal["upet"] = model_kind

    # The variant fields, in the order of upet's checkpoint names
    # (<model>-<size>-v<version>.ckpt), which the variant names follow:
    # pet-oam-xl-1.0.0 is Matbench Discovery's pet-oam-xl-1.0.0.
    model: Annotated[ModelName | None, Variant] = Field(
        default="pet-mad",
        description="The model family. None with local weights.",
    )
    size: Annotated[Size | None, Variant] = Field(
        default=None,
        description=(
            "The model size. Left out, upet's default for the model (s, else "
            "m, xs, l, xl)."
        ),
    )
    version: Annotated[Version | None, Variant] = Field(
        default=None,
        description="The checkpoint version. Left out, the newest one.",
    )
    force_mode: Annotated[Literal["conservative", "direct"], Setting] = Field(
        default="conservative",
        description=(
            "'conservative': forces and stress are derivatives of the energy. "
            "'direct': both come from the checkpoint's separate force and "
            "stress heads (upet's non_conservative=True), which is faster, "
            "but they are not derivatives of the energy. Not every checkpoint "
            "has both heads. Not checked for local weights: upet raises when "
            "the checkpoint lacks a head."
        ),
    )
    weights: LocalWeights | None = Field(
        default=None,
        description=(
            "A local metatrain checkpoint (.ckpt) of a PET model, for example "
            "a fine-tuned one. It holds the whole model and replaces the "
            "published one."
        ),
    )

    @model_validator(mode="before")
    @classmethod
    def canonical_checkpoint(cls, data):
        """Bring the variant fields to one canonical form: None with local
        weights (the checkpoint holds the whole model), otherwise the size
        and version upet would choose where they are left out."""
        if not isinstance(data, dict):
            return data
        if data.get("weights") is not None:
            given = [name for name in ("model", "size", "version") if data.get(name)]
            if given:
                warn(
                    f"{', '.join(given)} ignored: the local weights hold the "
                    "whole model."
                )
            return {**data, "model": None, "size": None, "version": None}
        model = data.get("model", "pet-mad")
        if model is None:
            return data
        size = data.get("size")
        if size is None:
            available = sizes_of(model)
            size = next((s for s in SIZE_PREFERENCE if s in available), None)
        version = data.get("version")
        if version is None and size is not None:
            versions = versions_of(model, size)
            version = versions[-1] if versions else None
        return {**data, "model": model, "size": size, "version": version}

    @model_validator(mode="after")
    def check_checkpoint(self):
        if self.weights is not None:
            return self
        if self.model is None:
            raise ValueError("Give a model, or local weights.")
        key = (self.model, self.size, self.version)
        if key not in CHECKPOINTS:
            available = ", ".join(
                f"{s}-{v}" for (m, s, v) in CHECKPOINTS if m == self.model
            )
            raise ValueError(
                f"upet has no checkpoint {self.model}-{self.size}-v{self.version}; "
                f"{self.model} has {available}"
            )
        checkpoint = CHECKPOINTS[key]
        if self.force_mode == "direct" and not checkpoint.direct_heads:
            missing = [
                head
                for head, present in (
                    ("force", checkpoint.direct_force_head),
                    ("stress", checkpoint.direct_stress_head),
                )
                if not present
            ]
            raise ValueError(
                f"{self.model}-{self.size}-v{self.version} has no direct "
                f"{' or '.join(missing)} head; force_mode='direct' needs both. "
                "Use force_mode='conservative'"
            )
        return self
