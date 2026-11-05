import csv

import numpy as np

from experiments.atlas.replicate_brightness_support import (
    SUMMARY_HEADER,
    is_v_shape,
    select_brightness_support_candidates,
    vload_verdict,
    write_summary_csv,
)


def test_vload_verdict_requires_all_four_criteria():
    base = {
        "dense": True,
        "charge_monotonic": True,
        "non_selective": True,
        "damages_both": True,
    }
    verdict, failed = vload_verdict(base)
    assert verdict == "V-load"
    assert failed == []

    for key in base:
        criteria = dict(base)
        criteria[key] = False
        verdict, failed = vload_verdict(criteria)
        assert verdict == "not-V-load"
        assert failed == [key]


def test_v_shape_rule():
    assert is_v_shape({
        "0.0": {"delta_pos_clean": 2.0},
        "1.0": {"delta_pos_clean": 0.1},
        "2.0": {"delta_pos_clean": 2.5},
    })
    assert not is_v_shape({
        "0.0": {"delta_pos_clean": 0.1},
        "1.0": {"delta_pos_clean": 0.4},
        "2.0": {"delta_pos_clean": 2.5},
    })
    assert not is_v_shape({
        "0.0": {"delta_pos_clean": 2.0},
        "1.0": {"delta_pos_clean": 0.8},
        "2.0": {"delta_pos_clean": 2.5},
    })


def test_candidate_selection_dense_chms_top3_plus_geometric():
    rows = [
        {"latent": 0, "charge_monotonic_score": 0.90},
        {"latent": 1, "charge_monotonic_score": 0.86},
        {"latent": 2, "charge_monotonic_score": 0.85},
        {"latent": 3, "charge_monotonic_score": 0.92},
        {"latent": 4, "charge_monotonic_score": 0.84},
        {"latent": 5, "charge_monotonic_score": 0.10},
    ]
    firing_rates = np.array([0.35, 0.40, 0.10, 0.31, 0.80, 0.01])
    decoder_norms = np.array([0.20, 0.50, 0.90, 0.30, 1.00, 0.70])
    density_excluded = {2}

    out = select_brightness_support_candidates(
        rows,
        firing_rates,
        decoder_norms,
        density_excluded,
        geom_latent=5,
    )

    assert out["pool_size"] == 4
    assert [r["latent"] for r in out["kept_candidates"]] == [2, 1, 3]
    assert out["candidate_latents"] == [5, 2, 1, 3]


def test_summary_csv_writer_documents_header(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary_csv(path, [])

    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == SUMMARY_HEADER
