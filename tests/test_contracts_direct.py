"""The atomforge-testing contracts for the upet kind with direct forces
(force_mode="direct"). In a module of its own because references are named
<kind>-<variant>-<structure>, without the settings, and pytest keeps them in a
directory named after the module: direct forces get their own references in
tests/test_contracts_direct/. See test_contracts.py for the case.
"""

from atomforge_testing import ModelPhysics, ModelPluginContract
from test_contracts import case


def direct_spec(model_cls):
    return model_cls(model="pet-mad", size="xs", version="1.6.0", force_mode="direct")


class TestUPETDirect(ModelPluginContract):
    # As above, and forces and stress come from separate output heads
    # (metatomic's non_conservative_force/_stress outputs), not from the
    # energy. Named to its own variant, so --atomforge-all-variants does not
    # try the checkpoints without direct heads (the spec rejects
    # force_mode="direct" for them); test_values.py checks the direct heads of
    # every checkpoint that has them.
    manifest_case = case(
        direct_spec,
        ModelPhysics(conservative_forces=False, rotation_invariant=False),
        variants=("pet-mad-xs-1.6.0",),
    )
