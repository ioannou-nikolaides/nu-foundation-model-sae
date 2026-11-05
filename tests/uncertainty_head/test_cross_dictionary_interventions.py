import csv

import numpy as np

from experiments.uncertainty_head import replicate_interventions as m


def test_replicates_rule_requires_same_sign_and_large_abs_z():
    assert m.intervention_replicates(0.4, 0.3, 2.0)
    assert m.intervention_replicates(-0.4, -0.3, -2.5)
    assert not m.intervention_replicates(-0.4, 0.3, -20.0)
    assert not m.intervention_replicates(0.4, 0.3, 1.99)
    assert not m.intervention_replicates(np.nan, 0.3, 3.0)


def test_clean_core_minus_support_coordinate_removes_only_present_support_coordinates():
    latents, support_coordinate_in_core = m.clean_core_minus_support_coordinate([144, 617, 980], [661, 144])
    assert latents == [617, 980]
    assert support_coordinate_in_core is True

    latents, support_coordinate_in_core = m.clean_core_minus_support_coordinate([174, 418, 640, 751, 761], [973])
    assert latents == [174, 418, 640, 751, 761]
    assert support_coordinate_in_core is False


def test_missing_auxiliary_row_serializes_as_missing_not_zero():
    row = m.missing_summary_row(3, "zero_zaux", "auxiliary_dominated", 2654, -0.0590)
    assert row["display_seed"] == 3
    assert row["n_latents"] == "missing"
    assert row["latents"] == "missing"
    assert row["M1"] == "missing"
    assert row["M2"] == "missing"
    assert row["M3"] == "missing"
    assert row["control_M1_mean"] == "missing"
    assert row["M1_z"] == "missing"
    assert row["same_sign"] == "missing"
    assert row["replicates"] == "missing"
    assert row["M1"] != 0.0


def test_summary_csv_header_matches_documented_list(tmp_path):
    path = tmp_path / "summary.csv"
    m.write_summary_csv(path, [])
    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
    assert header == [
        "display_seed",
        "intervention",
        "class",
        "n_latents",
        "latents",
        "n_events",
        "M1",
        "M2",
        "M3",
        "control_M1_mean",
        "control_M1_median",
        "control_M1_std",
        "M1_z",
        "seed1_M1",
        "same_sign",
        "replicates",
    ]
