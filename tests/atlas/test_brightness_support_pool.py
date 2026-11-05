import csv

import numpy as np

from experiments.atlas.brightness_support_pool import (
    SUMMARY_HEADER,
    build_support_coordinate_summary,
    support_coordinate_equals,
    write_summary_csv,
)


def test_support_coordinate_selection_picks_max_and_reports_second_and_gap():
    rows = [
        {"latent": 10, "delta_pos_clean": np.float64(2.25), "delta_neg_aux": 0.0},
        {"latent": 20, "delta_pos_clean": np.float64(5.50), "delta_neg_aux": 0.0},
        {"latent": 30, "delta_pos_clean": np.float64(4.00), "delta_neg_aux": 0.0},
    ]

    out = build_support_coordinate_summary(rows, reported_support_coordinate=20)

    assert out["support_coordinate"] == 20
    assert out["second_best"] == 30
    assert out["gap_to_second_best"] == np.float64(1.50)


def test_support_coordinate_equals_true_when_unchanged_and_false_when_overturned():
    unchanged = build_support_coordinate_summary(
        [{"latent": 119, "delta_pos_clean": 7.0}, {"latent": 12, "delta_pos_clean": 1.0}],
        reported_support_coordinate=119,
    )
    overturned = build_support_coordinate_summary(
        [{"latent": 119, "delta_pos_clean": 7.0}, {"latent": 12, "delta_pos_clean": 8.0}],
        reported_support_coordinate=119,
    )

    assert support_coordinate_equals(119, 119)
    assert not support_coordinate_equals(12, 119)
    assert unchanged["support_coordinate_equals"]
    assert not overturned["support_coordinate_equals"]


def test_n_pool_members_above_1deg_counts_correctly():
    rows = [
        {"latent": 1, "delta_pos_clean": np.float64(1.01)},
        {"latent": 2, "delta_pos_clean": np.float64(1.00)},
        {"latent": 3, "delta_pos_clean": np.float64(0.99)},
        {"latent": 4, "delta_pos_clean": np.float64(2.00)},
    ]

    out = build_support_coordinate_summary(rows, reported_support_coordinate=4)

    assert out["n_pool_members_above_1deg"] == 2


def test_summary_csv_header_matches_documented_list(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary_csv(path, [])

    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == SUMMARY_HEADER
    assert header == [
        "display_seed",
        "latent",
        "chms",
        "firing_rate",
        "in_density_excluded",
        "cosine_to_seed1_973",
        "delta_pos_clean",
        "delta_neg_aux",
        "is_support_coordinate",
        "was_in_candidates",
    ]
