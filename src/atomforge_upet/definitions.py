"""Host-side facts about the upet models: the checkpoints with their pinned
revision and hashes, and what the plugin declares about them. Imports nothing
heavy, so it can be tested without the model's packages."""

from dataclasses import dataclass

from atomforge_core.elements import SYMBOLS
from atomforge_core.model.metadata import ModelMetadata, Reference, VariantInfo
from atomforge_core.property import Property
from atomforge_core.resources.resource_caps import ResourceCapabilities

model_kind = "upet"

HF_REPO = "lab-cosmo/upet"
# The commit of the Hugging Face repository the tested profile downloads from
# (its head on 2026-12-03, last changed 2026-11-15). upet itself downloads
# from the repository's head, unpinned.
REVISION = "c6c1b881df213680ea946953510f6d4ae5ea43c7"


def checkpoint_url(filename: str, revision: str = REVISION) -> str:
    return f"https://huggingface.co/{HF_REPO}/resolve/{revision}/models/{filename}"


@dataclass(frozen=True)
class Checkpoint:
    """A checkpoint in upet's Hugging Face repository, ``models/<filename>``.
    ``sha256`` is the file's LFS hash at REVISION, checked against the
    downloaded file; ``size`` is in bytes. ``parameters``,
    ``direct_force_head`` and ``direct_stress_head`` (outputs
    non_conservative_force and non_conservative_stress), ``elements`` (the
    checkpoint's atomic types) and ``reads_charge_and_spin`` (requested inputs
    charge and spin_multiplicity) are from the loaded checkpoints' metatomic
    capabilities; tests/upet_values.py records them and test_spec.py checks
    the table against that record."""

    model: str
    size_name: str
    version: str
    sha256: str
    size: int
    parameters: int
    direct_force_head: bool
    direct_stress_head: bool
    elements: frozenset[str]
    reads_charge_and_spin: bool = False

    @property
    def filename(self) -> str:
        return f"{self.model}-{self.size_name}-v{self.version}.ckpt"

    @property
    def direct_heads(self) -> bool:
        """Both direct heads, which force_mode="direct" needs."""
        return self.direct_force_head and self.direct_stress_head


def _checkpoint(model, size_name, version, sha256, **facts) -> Checkpoint:
    return Checkpoint(model, size_name, version, sha256, **facts)


def _symbols(first: int, last: int, without: str = "") -> frozenset[str]:
    return frozenset(SYMBOLS[first : last + 1]) - frozenset(without.split())


# The atomic types of the checkpoints, in five sets.
_Z1_TO_102 = _symbols(1, 102)  # H to No
_MAD1 = _symbols(1, 86, without="At")  # H to Rn, without At
_OMAT_L = _symbols(1, 94, without="Po At Rn Fr Ra")  # H to Pu
_OMOL = _symbols(1, 83)  # H to Bi
_SPICE = frozenset(["H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"])

# Every checkpoint in models/ at REVISION (30, about 15 GB). upet 0.3.1 lists
# the same models (upet.list_upet()).
_CHECKPOINTS = (
    _checkpoint(
        "pet-mad",
        "xs",
        "1.5.0",
        "50a16b14bbb67add3e8bc1c37edb94c1f4b6334b01c027998ff256c14fc14a3b",
        size=19742531,
        parameters=4520730,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-mad",
        "xs",
        "1.6.0",
        "d38a16b115f6f1f5a8e9d0f0aeed22272eea7f26b3773d46b052c970f58853a8",
        size=21309163,
        parameters=4913946,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-mad",
        "s",
        "1.0.2",
        "c7173d5990fce821ffbe75be30771d352a8af2e1a880257cd737877c10d72f30",
        size=13850042,
        parameters=2921476,
        direct_force_head=False,
        direct_stress_head=False,
        elements=_MAD1,
    ),
    _checkpoint(
        "pet-mad",
        "s",
        "1.1.0",
        "8d5e1588c70f7a4998940e7b535ab84aeb42c0f2253c889d4af23a1a8c6fd553",
        size=13105110,
        parameters=3257396,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_MAD1,
    ),
    _checkpoint(
        "pet-mad",
        "s",
        "1.5.0",
        "9f55849d1e757ceefdd2d7ebd2374b543d7fdb8972d0b96fb9bc890eff3b6029",
        size=110353539,
        parameters=25989658,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-mad",
        "s",
        "1.6.0",
        "3f52e97c459b2a28a94fc49b8a2f9a92551231a0ea4f5b5db2396f12d8ffa1e9",
        size=113487103,
        parameters=26776090,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-mad",
        "m",
        "1.6.0",
        "044418af7fcaf7dc6e65f5587d2afede2835f13e680dd296b399220ff786f8e4",
        size=453897678,
        parameters=109907738,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "xs",
        "0.2.0",
        "c63229268d42575111ad00a83b26d3a25066660366c1d5bf077bc639debb16b8",
        size=18018362,
        parameters=4487962,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "xs",
        "1.0.0",
        "64235c15f9351577db36068a833c36ba2bc0682f77121345926668c58c582299",
        size=18017273,
        parameters=4487962,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "s",
        "0.2.0",
        "c215dd88d0c8cca65ddf40ce400f887209a10201b226d077a84c11bf32415e88",
        size=103775363,
        parameters=25924122,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "s",
        "1.0.0",
        "7fc9c9158a6d39c4b272f6c4c45c6313eb902aefdef8014113884e434d14a589",
        size=103774114,
        parameters=25924122,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "m",
        "0.2.0",
        "34efb33adbfec5503d40994bd687b0861452391fc3c05f665116990158167461",
        size=434620491,
        parameters=108629786,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "m",
        "1.0.0",
        "78363306076ddfc0dfad69f2905cfd7536fc7bcf337b255a72ab988533209b1a",
        size=434618843,
        parameters=108629786,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "l",
        "0.1.0",
        "7a8137a327763565f127c656c64304d0e7b65f68f2c57b050b94e060012b50b2",
        size=771693355,
        parameters=192896538,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_OMAT_L,
    ),
    _checkpoint(
        "pet-omat",
        "l",
        "0.2.0",
        "25a94a5c0d782208691633328810162c88636fad2670a7b47b5c65a695d74da5",
        size=1021856163,
        parameters=255433754,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "l",
        "1.0.0",
        "57d26df422a19affc21921d8c41d547590c8402729b3756ede0074224b18412f",
        size=1021854222,
        parameters=255433754,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omat",
        "xl",
        "1.0.0",
        "61139743a01c89b6943c5412a2de2dfe3ec0065b2a300f223395844731e5387f",
        size=2920690613,
        parameters=730128666,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-oam",
        "l",
        "0.1.1",
        "d0323ca9e4ad3feee8710017b81d50ea3c454f5a59031e39a374d32607658c86",
        size=771693215,
        parameters=192896538,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_OMAT_L,
    ),
    _checkpoint(
        "pet-oam",
        "xl",
        "1.0.0",
        "c3a67cd019969dfd4dcabe9574682fe035f861d3f1c10190989b36c983699409",
        size=2920687712,
        parameters=730128666,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omad",
        "xs",
        "1.0.0",
        "ccda6bbaab466946f1004ff0fa4d33dd1f7edd636a2626cfa87763ff62a61612",
        size=18008378,
        parameters=4487962,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omad",
        "s",
        "1.0.0",
        "039c641f77ea89832e86c0a5ee5684419c0a5f767bd2042b68cc219b3c1bc0f8",
        size=103763587,
        parameters=25924122,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_Z1_TO_102,
    ),
    _checkpoint(
        "pet-omad",
        "l",
        "0.1.0",
        "89c446707f532c2715995993a4de7251aeb0cc91733a9420a9b798e7685d7010",
        size=771691947,
        parameters=192896538,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_OMAT_L,
    ),
    _checkpoint(
        "pet-omatpes",
        "l",
        "0.1.0",
        "879b1045391d88869522605a8b8b3cedeed74668e7062fdd7487548ab7b08004",
        size=771692879,
        parameters=192896538,
        direct_force_head=True,
        direct_stress_head=True,
        elements=_OMAT_L,
    ),
    _checkpoint(
        "pet-omol",
        "s",
        "1.0.0",
        "9a78baeb288751490bb351371fc4df41505b7165b6f74ef2d61125d28fe3d298",
        size=114495843,
        parameters=28606216,
        direct_force_head=True,
        direct_stress_head=False,
        elements=_OMOL,
        reads_charge_and_spin=True,
    ),
    _checkpoint(
        "pet-omol",
        "m",
        "1.0.0",
        "f8c3c3382c70b1e51977d28286fab90b6279e6c0c1a2722abb24a7efb12d210b",
        size=305319363,
        parameters=76302856,
        direct_force_head=True,
        direct_stress_head=False,
        elements=_OMOL,
        reads_charge_and_spin=True,
    ),
    _checkpoint(
        "pet-omol",
        "l",
        "1.0.0",
        "aba2ca84306e9c51abe9172df05fb950507391c5412716c9a81883c320500093",
        size=1031149827,
        parameters=257761288,
        direct_force_head=True,
        direct_stress_head=False,
        elements=_OMOL,
        reads_charge_and_spin=True,
    ),
    _checkpoint(
        "pet-mols",
        "s",
        "1.0.0",
        "3cb54c34398da4150aae6fe0731a4b8896b814d2f451f0568848d6e419e0b0ac",
        size=13833459,
        parameters=2921476,
        direct_force_head=False,
        direct_stress_head=False,
        elements=_MAD1,
    ),
    _checkpoint(
        "pet-mols",
        "s",
        "1.1.0",
        "cf359876ff37fc849f7f94a8780dda5edd0d537cb93cff82a07d475b8770777d",
        size=13833459,
        parameters=2921476,
        direct_force_head=False,
        direct_stress_head=False,
        elements=_MAD1,
    ),
    _checkpoint(
        "pet-spice",
        "s",
        "0.2.0",
        "be8cb3a6df9a77bb3848d126add814e6e5f2eeadef10888a29d9989a0b9ed231",
        size=55978124,
        parameters=13980290,
        direct_force_head=False,
        direct_stress_head=False,
        elements=_SPICE,
    ),
    _checkpoint(
        "pet-spice",
        "l",
        "0.2.0",
        "1cd3c143129dbb8cf43bc6a587084d2cc0e49f2c8ecfd4c2c6c1b99f719eb6f0",
        size=755796557,
        parameters=188926978,
        direct_force_head=False,
        direct_stress_head=False,
        elements=_SPICE,
    ),
)
CHECKPOINTS: dict[tuple[str, str, str], Checkpoint] = {
    (c.model, c.size_name, c.version): c for c in _CHECKPOINTS
}

# upet's choice of size when none is given (upet._models.upet_resolve_model).
SIZE_PREFERENCE = ("s", "m", "xs", "l", "xl")


def sizes_of(model: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(s for (m, s, _) in CHECKPOINTS if m == model))


def versions_of(model: str, size: str) -> tuple[str, ...]:
    """The versions of a model and size, oldest first."""
    versions = [v for (m, s, v) in CHECKPOINTS if (m, s) == (model, size)]
    return tuple(sorted(versions, key=lambda v: tuple(map(int, v.split(".")))))


def checkpoint_for(spec) -> Checkpoint:
    return CHECKPOINTS[(spec.model, spec.size, spec.version)]


# Training data and level of theory, from upet's model documentation
# (https://lab-cosmo.github.io/upet/latest/models.html) and the calculator's
# docstring. Models trained in two stages list both datasets.
_FAMILIES: dict[str, tuple[str, tuple[str, ...], str]] = {
    "pet-mad-1.6": (
        "PET-MAD 1.6: materials, surfaces and molecules.",
        ("OMat24", "MAD-1.6"),
        "r2SCAN",
    ),
    "pet-mad-1.5": (
        "PET-MAD 1.5: materials and molecules.",
        ("OMat24", "MAD-1.5"),
        "r2SCAN",
    ),
    "pet-mad-1": (
        "PET-MAD 1 (legacy): materials and molecules.",
        ("MAD-1.0",),
        "PBEsol",
    ),
    "pet-omat": ("PET-OMat: materials.", ("OMat24",), "PBE/PBE+U"),
    "pet-oam": (
        "PET-OAM: materials discovery, Materials Project compatible.",
        ("OMat24", "sAlex", "MPtrj"),
        "PBE/PBE+U",
    ),
    "pet-omad": (
        "PET-OMAD (legacy): materials and molecules.",
        ("OMat24", "MAD-1.0"),
        "PBEsol",
    ),
    "pet-omatpes": ("PET-OMATPES: materials.", ("OMat24", "MatPES"), "r2SCAN"),
    "pet-omol": (
        "PET-OMol: molecules, metal complexes, electrolytes.",
        ("OMol25",),
        "wB97M-V/def2-TZVPD",
    ),
    "pet-mols": (
        "PET-MOLS: organic molecular crystals.",
        ("CSD subsample",),
        "PBE0+MBD",
    ),
    "pet-spice": (
        "PET-SPICE: molecules and biomolecules.",
        ("SPICE",),
        "wB97M-D3(BJ)/def2-TZVPPD",
    ),
}


def _family(checkpoint: Checkpoint) -> str:
    if checkpoint.model == "pet-mad":
        major_minor = checkpoint.version.rsplit(".", 1)[0]
        return {"1.6": "pet-mad-1.6", "1.5": "pet-mad-1.5"}.get(
            major_minor, "pet-mad-1"
        )
    return checkpoint.model


# Energy, per-atom energies (which sum to it), forces and stress, from
# metatomic's ASE calculator: forces and stress are derivatives of the energy,
# or the direct heads' outputs with force_mode="direct".
UPETSupportedProperties = frozenset(
    {Property.ENERGY, Property.ENERGIES, Property.FORCES, Property.STRESS}
)

# Every checkpoint declares the devices cuda and cpu (metatomic's
# supported_devices), not MPS, and is stored in float32; upet's calculator
# casts the model to float64 on request. CUDA has not been run.
UPETResourceCapabilities = ResourceCapabilities(
    accelerator=["cpu", "cuda"],
    precision={"cpu": ["f32", "f64"], "cuda": ["f32", "f64"]},
)

UPETMetadata = ModelMetadata(
    id=model_kind,
    name="UPET (PET-MAD, PET-OAM, PET-OMat, ...)",
    method_family="mlip",
    implementation="upet",
    description=(
        "Universal interatomic potentials on the Point Edge Transformer (PET) "
        "architecture, published by upet and run through metatomic."
    ),
    references=(
        Reference(
            label="upet repository",
            url="https://github.com/lab-cosmo/upet",
            kind="repo",
        ),
        Reference(
            label="Documentation",
            url="https://lab-cosmo.github.io/upet/latest/",
            kind="docs",
        ),
        Reference(
            label="Checkpoints",
            url=f"https://huggingface.co/{HF_REPO}",
            kind="homepage",
        ),
        Reference(
            label="Pushing the limits of unconstrained machine-learned "
            "interatomic potentials (PET-OAM, PET-OMat, ...)",
            url="https://arxiv.org/abs/2601.16195",
            kind="paper",
        ),
        Reference(
            label="PET-MAD",
            url="https://doi.org/10.1038/s41467-025-65662-7",
            kind="paper",
        ),
        Reference(
            label="PET-MAD 1.5 and 1.6 datasets",
            url="https://arxiv.org/abs/2603.02089",
            kind="paper",
        ),
        Reference(
            label="PET architecture",
            url="https://arxiv.org/abs/2305.19302",
            kind="paper",
        ),
    ),
)


def upet_variant_info(spec) -> VariantInfo:
    """Declared facts about each variant. Local weights (no model) are the
    user's own checkpoint, about which nothing is known in advance, so they
    declare no elements and read neither charge nor spin. The tested profile
    loads the pinned file; the latest profile the file of the same name at the
    repository's head, unverified, as upet itself downloads it."""
    if spec.model is None:
        return VariantInfo(description="A local metatrain checkpoint.")
    checkpoint = checkpoint_for(spec)
    description, training_data, level_of_theory = _FAMILIES[_family(checkpoint)]
    if spec.environment_profile == "latest":
        source = (
            f"{checkpoint_url(checkpoint.filename, 'main')} (newest file, "
            "unpinned; downloaded with huggingface_hub, as upet does)"
        )
    else:
        source = f"{checkpoint_url(checkpoint.filename)} (sha256 {checkpoint.sha256})"
    return VariantInfo(
        description=description,
        training_data=training_data,
        level_of_theory=level_of_theory,
        checkpoint=source,
        parameters=checkpoint.parameters,
        elements=checkpoint.elements,
        # PET-OMol requests the total charge and spin multiplicity as inputs.
        reads_charge=checkpoint.reads_charge_and_spin,
        reads_spin=checkpoint.reads_charge_and_spin,
    )
