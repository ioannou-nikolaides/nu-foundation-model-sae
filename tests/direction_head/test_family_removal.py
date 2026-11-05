import numpy as np

from experiments.direction_head.remove_latent_families import (
    build_family_sets,
    decile_composition,
    firing_rate_deciles,
    sample_decile_matched_controls,
)


def test_decile_matched_controls_preserve_composition_and_exclude_targets():
    firing = np.linspace(0.0, 1.0, 100)
    deciles = firing_rate_deciles(firing, n_bins=10)
    target = [1, 11, 21, 31, 41]
    excluded = {2, 12, 22}

    controls = sample_decile_matched_controls(
        target,
        deciles,
        excluded,
        n_controls=8,
        rng=np.random.default_rng(7),
    )

    target_comp = decile_composition(target, deciles)
    for control in controls:
        assert len(control) == len(target)
        assert not (set(control) & set(target))
        assert not (set(control) & excluded)
        assert len(control) == len(set(control))
        assert decile_composition(control, deciles) == target_comp


def test_family_sets_apply_clean_exclusions_and_profile_firing_core():
    scores = {
        195: {"ams": 0.70, "chms": -0.39, "cts": -0.1, "pattern_label": "aux"},
        640: {"ams": -0.99, "chms": 1.00, "cts": 0.9, "pattern_label": "clean"},
        800: {"ams": -0.90, "chms": 0.10, "cts": 0.2, "pattern_label": "clean"},
        973: {"ams": -0.86, "chms": 0.92, "cts": 0.8, "pattern_label": "charge"},
        1006: {"ams": -0.83, "chms": 0.53, "cts": 0.5, "pattern_label": "clean"},
        10: {"ams": 0.90, "chms": -0.5, "cts": 0.0, "pattern_label": "aux"},
        11: {"ams": 0.95, "chms": -0.4, "cts": 0.0, "pattern_label": "aux"},
        12: {"ams": 0.00, "chms": 0.90, "cts": 0.0, "pattern_label": "charge"},
    }
    profile_firing = {640: 0.10, 800: 0.04, 973: 0.50}

    families, excluded, info = build_family_sets(scores, profile_firing, {
        "family_definitions": {
            "explicit_excluded_latents": [973],
            "aux_pair_extra_latents": [11],
        }
    })
    by_name = {family["name"]: family for family in families}

    assert excluded[973].startswith("explicit")
    assert 12 in excluded
    assert info["raw_clean_family_count"] == 3
    assert by_name["clean_family"]["latents"] == [640, 800]
    assert by_name["clean_core"]["latents"] == [640]
    assert by_name["aux_family"]["latents"] == [10, 11]
    assert by_name["aux_pair"]["latents"] == [11, 195]
