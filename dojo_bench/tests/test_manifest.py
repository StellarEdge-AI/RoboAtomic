"""Tests for the self-contained 718-setting RoboAtomic manifest."""
from dojo_bench.manifest import iter_cases, load_manifest, validate_manifest


def test_manifest_valid_718_settings():
    data = load_manifest()
    assert validate_manifest(data) == []
    assert data["counts"] == {
        "verb_switch": 140,
        "contact_primitives": 80,
        "spatial": 240,
        "long_dual": 150,
        "visual_stress": 108,
        "total": 718,
    }


def test_manifest_suite_filtering():
    data = load_manifest()
    assert len(iter_cases(data, "all")) == 718
    assert len(iter_cases(data, "core")) == 220
    assert len(iter_cases(data, "verb_switch")) == 140
    assert len(iter_cases(data, "contact_primitives")) == 80
    assert len(iter_cases(data, "spatial")) == 240
    assert len(iter_cases(data, "long_dual")) == 150
    assert len(iter_cases(data, "visual_stress")) == 108
    assert len(iter_cases(data, "spatial", substr="charger")) == 24
