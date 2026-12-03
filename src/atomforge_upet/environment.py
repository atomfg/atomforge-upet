from atomforge_core.env.env import EnvironmentSpec
from atomforge_core.env.factory import DependencySummary, EnvironmentFactory

from atomforge_upet.spec import UPET

# upet brings metatrain, metatomic and torch; they are listed so that the
# versions in provenance are pinned explicitly. The tested pins are the
# versions of the screening spike (dev/plugin-spikes/upet in the atomfg
# workspace), except numpy, which the CPU torch index mirrors up to 2.5.4.
# metatomic-torch 0.1.19 caps torch below 2.15. numpy is listed because
# ModelResult holds numpy arrays. The executor imports filelock (the
# checkpoint cache's lock) and huggingface_hub (the latest profile's download)
# itself, so both are listed rather than left to torch and upet; the CPU torch
# index mirrors filelock up to 4.2.4.
TESTED_REQUIREMENTS = (
    "upet==0.3.1",
    "metatrain==2026.4.1",
    "metatomic-torch==0.1.19",
    "metatomic-ase==0.1.4",
    "torch==2.14.1",
    "numpy==2.5.4",
    "ase==3.30.0",
    "filelock==4.2.4",
    "huggingface-hub==2.5.0",
)
LATEST_REQUIREMENTS = (
    "upet>=0.3.1",
    "metatrain>=2026.4.1",
    "metatomic-torch>=0.1.19",
    "metatomic-ase>=0.1.4",
    "torch>=2.14.1",
    "numpy>=2.5.4",
    "ase>=3.30.0",
    "filelock>=4.2.4",
    "huggingface-hub>=2.5.0",
)

# The screening spike ran upet on Python 3.12. The cap on latest:
# metatomic-torch (0.1.19) caps torch below 2.15, and torch 2.14 has no wheels
# for CPython 3.15. Lift it when a metatomic-torch release allows a torch with
# 3.15 wheels.
TESTED_PYTHON = "==3.12.*"
LATEST_PYTHON = ">=3.12,<3.15"

ENVIRONMENT_PROFILES = {
    "tested": EnvironmentSpec(
        name="upet", python=TESTED_PYTHON, requirements=TESTED_REQUIREMENTS
    ),
    "latest": EnvironmentSpec(
        name="upet", python=LATEST_PYTHON, requirements=LATEST_REQUIREMENTS
    ),
}


class UPETEnvironmentFactory(EnvironmentFactory[UPET]):
    dependency_summary = DependencySummary(
        possible_requirements=TESTED_REQUIREMENTS + LATEST_REQUIREMENTS,
        possible_python=(TESTED_PYTHON, LATEST_PYTHON),
    )

    def build(self, spec: UPET) -> EnvironmentSpec:
        return ENVIRONMENT_PROFILES[spec.environment_profile]
