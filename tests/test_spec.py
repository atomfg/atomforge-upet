"""Host-side tests of the spec and the definitions."""

import json
from pathlib import Path

import pytest
from atomforge_core.elements import SYMBOLS
from atomforge_core.model.weights import LocalWeights
from pydantic import ValidationError

from atomforge_upet.definitions import (
    CHECKPOINTS,
    HF_REPO,
    REVISION,
    checkpoint_for,
    checkpoint_url,
    upet_variant_info,
)
from atomforge_upet.spec import UPET


def test_one_variant_per_checkpoint():
    names = [variant.variant_name for variant in UPET.variants()]
    assert len(names) == len(set(names)) == len(CHECKPOINTS) == 30
    assert {checkpoint_for(v).filename for v in UPET.variants()} == {
        c.filename for c in CHECKPOINTS.values()
    }


def test_variant_names_follow_upet_file_names():
    for variant in UPET.variants():
        model, size, version = variant.model, variant.size, variant.version
        assert checkpoint_for(variant).filename == f"{model}-{size}-v{version}.ckpt"
        assert variant.variant_name == f"{model}-{size}-{version}"


def test_matbench_discovery_key_is_a_variant():
    spec = UPET(model="pet-oam", size="xl", version="1.0.0")
    assert spec.variant_name == "pet-oam-xl-1.0.0"
    assert checkpoint_for(spec).sha256.startswith("c3a67cd0")


def test_pins_are_sha256_at_a_commit():
    assert len(REVISION) == 40
    int(REVISION, 16)
    for checkpoint in CHECKPOINTS.values():
        assert len(checkpoint.sha256) == 64
        int(checkpoint.sha256, 16)


def test_checkpoint_url_is_at_the_pinned_revision():
    url = checkpoint_url("pet-mad-s-v1.6.0.ckpt")
    assert url == (
        f"https://huggingface.co/{HF_REPO}/resolve/{REVISION}/models/"
        "pet-mad-s-v1.6.0.ckpt"
    )


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({}, "pet-mad-s-1.6.0"),
        ({"model": "pet-oam"}, "pet-oam-l-0.1.1"),
        ({"model": "pet-omat"}, "pet-omat-s-1.0.0"),
        ({"model": "pet-omatpes"}, "pet-omatpes-l-0.1.0"),
        ({"model": "pet-mad", "size": "xs"}, "pet-mad-xs-1.6.0"),
        ({"model": "pet-mad", "version": "1.0.2"}, "pet-mad-s-1.0.2"),
    ],
)
def test_size_and_version_resolve_as_upet_does(given, expected):
    assert UPET(**given).variant_name == expected


def test_resolved_and_explicit_specs_are_equal():
    assert UPET(model="pet-oam") == UPET(model="pet-oam", size="l", version="0.1.1")


def test_missing_checkpoint_is_rejected():
    with pytest.raises(ValidationError, match="no checkpoint pet-oam-s"):
        UPET(model="pet-oam", size="s")


def test_direct_forces_need_both_direct_heads():
    UPET(model="pet-mad", size="s", version="1.1.0", force_mode="direct")
    for key, checkpoint in CHECKPOINTS.items():
        if not checkpoint.direct_heads:
            model, size, version = key
            with pytest.raises(ValidationError, match="has no direct"):
                UPET(model=model, size=size, version=version, force_mode="direct")


def test_direct_error_names_the_missing_head():
    with pytest.raises(ValidationError, match="no direct stress head;"):
        UPET(model="pet-omol", force_mode="direct")
    with pytest.raises(ValidationError, match="no direct force or stress head;"):
        UPET(model="pet-spice", force_mode="direct")


VALUES = json.loads((Path(__file__).parent / "upet_values.json").read_text())


@pytest.mark.parametrize("key", list(CHECKPOINTS), ids="-".join)
def test_checkpoint_facts_match_the_loaded_capabilities(key):
    """definitions.py's per-checkpoint facts against the capabilities of the
    loaded checkpoints, as upet_values.py recorded them."""
    checkpoint = CHECKPOINTS[key]
    caps = VALUES["models"]["-".join(key)]["capabilities"]
    outputs = set(caps["outputs"])
    assert checkpoint.elements == {SYMBOLS[z] for z in caps["atomic_types"]}
    assert checkpoint.direct_force_head == bool(
        {"non_conservative_force", "non_conservative_forces"} & outputs
    )
    assert checkpoint.direct_stress_head == ("non_conservative_stress" in outputs)
    assert checkpoint.reads_charge_and_spin == (
        {"charge", "spin_multiplicity"} <= set(caps["requested_inputs"])
    )


def test_force_mode_is_a_setting():
    assert "force_mode" in UPET.setting_fields()
    assert UPET.variant_fields() == ("model", "size", "version")
    direct = UPET(force_mode="direct")
    assert direct.variant_id == UPET().variant_id
    assert direct.scientific_payload() != UPET().scientific_payload()


def test_latest_names_the_head_of_the_repository():
    spec = UPET(environment_profile="latest")
    info = upet_variant_info(spec)
    assert "/resolve/main/models/pet-mad-s-v1.6.0.ckpt" in info.checkpoint
    assert REVISION not in info.checkpoint
    assert REVISION in upet_variant_info(UPET()).checkpoint


def test_every_variant_has_its_own_checkpoint_and_elements():
    infos = [upet_variant_info(variant) for variant in UPET.variants()]
    assert len({info.checkpoint for info in infos}) == len(CHECKPOINTS)
    assert all(info.elements for info in infos)


@pytest.fixture
def weights(tmp_path):
    path = tmp_path / "fine-tuned.ckpt"
    path.write_bytes(b"not a real checkpoint")
    return LocalWeights(path)


def test_local_weights_bring_the_variant_fields_to_none(weights):
    spec = UPET(weights=weights)
    assert (spec.model, spec.size, spec.version) == (None, None, None)
    assert spec.variant_id == f"upet/default+local:{weights.short_sha256}"


def test_variant_fields_with_local_weights_are_ignored_with_a_warning(weights):
    with pytest.warns(UserWarning, match="ignored"):
        spec = UPET(model="pet-oam", size="xl", weights=weights)
    assert spec.model is None


def test_neither_model_nor_weights_is_rejected():
    with pytest.raises(ValidationError, match="model, or local weights"):
        UPET(model=None)
