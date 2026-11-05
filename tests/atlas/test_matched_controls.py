import numpy as np

from nu_foundation_model_sae.concept_validation.matching import matched_indices, quantile_codes


def test_quantile_codes_marks_nonfinite_values() -> None:
    codes = quantile_codes(np.array([0.0, 1.0, np.nan, 2.0]), bins=2)

    assert codes[2] == -1
    assert set(codes[[0, 1, 3]].tolist()) <= {0, 1}


def test_matched_indices_balances_classes_within_control_bins() -> None:
    labels = np.array([True, False, True, False, True, False, True, False])
    metrics = {"n_pulses": np.array([1, 1, 2, 2, 10, 10, 11, 11], dtype=float)}

    idx = matched_indices(
        labels=labels,
        metrics=metrics,
        control_fields=["n_pulses"],
        bins=2,
        min_per_class=1,
        random_seed=0,
    )

    assert len(idx) == 8
    assert labels[idx].sum() == 4
    assert (~labels[idx]).sum() == 4


def test_matched_indices_returns_empty_when_bins_lack_both_classes() -> None:
    labels = np.array([True, True, False, False])
    metrics = {"n_pulses": np.array([1, 1, 10, 10], dtype=float)}

    idx = matched_indices(labels, metrics, ["n_pulses"], bins=2, min_per_class=1, random_seed=0)

    assert idx.tolist() == []
