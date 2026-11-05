import csv

import numpy as np

from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays


def test_validate_feature_arrays_writes_expected_outputs(tmp_path) -> None:
    rng = np.random.default_rng(0)
    n_events = 120
    z = rng.normal(0, 0.05, size=(n_events, 8)).astype(np.float32)
    f_aux = np.concatenate([np.zeros(30), np.ones(30) * 0.9, np.linspace(0.1, 0.7, 60)])
    q_aux = f_aux.copy()
    z[:, 3] += (f_aux < 0.05) * 2.0
    metrics = {
        "f_aux": f_aux,
        "q_aux": q_aux,
        "n_pulses": np.tile(np.array([64, 127]), n_events // 2).astype(float),
        "total_charge": np.linspace(1.0, 2.0, n_events),
        "zenith": np.linspace(0.1, 2.5, n_events),
        "azimuth": np.linspace(0.0, 6.0, n_events),
        "n_aux": np.round(f_aux * 100),
        "n_non_aux": 100 - np.round(f_aux * 100),
    }
    cfg = {
        "experiment_name": "synthetic_feature_validation",
        "latent_id": 3,
        "concept_name": "clean_dominated",
        "positive_class": {"name": "clean", "cuts": {"f_aux_max": 0.05, "q_aux_max": 0.05}},
        "negative_class": {"name": "auxiliary_dominated", "cuts": {"f_aux_min": 0.80, "q_aux_min": 0.80}},
        "controls": {
            "match_on": ["n_pulses"],
            "optional_match_on": [],
            "quantile_bins": 2,
            "min_per_class_per_bin": 1,
            "random_seed": 0,
        },
        "artifact_checks": {
            "variables": ["f_aux", "q_aux", "n_pulses", "angular_error"],
            "prespecified_length_checks": [127],
            "n_pulses_bins": [[0, 64], [65, 127]],
        },
        "top_event_inspection": {"top_k": [5]},
        "bootstrap": {"enabled": True, "n_bootstrap": 10, "random_seed": 0},
        "causal_ablation": {"enabled": True, "latent_id": 3, "replacement": "zero"},
        "thresholds": {"min_survival_auroc": 0.75},
        "plots": {"enabled": False},
    }

    result = validate_feature_arrays(z=z, metrics=metrics, cfg=cfg, out_dir=tmp_path)

    assert result["latent_id"] == 3
    assert result["interpretation_label"] in {
        "robust clean/readout-dominated candidate feature",
        "sequence-length or preprocessing artifact",
        "inconclusive",
    }
    assert (tmp_path / "summary.md").exists()
    assert (tmp_path / "association.csv").exists()
    assert (tmp_path / "prespecified_length_checks.csv").exists()
    assert (tmp_path / "bootstrap_confidence_intervals.csv").exists()
    with (tmp_path / "artifact_variable_checks.csv").open() as f:
        rows = list(csv.DictReader(f))
    angular_error = [row for row in rows if row["variable"] == "angular_error"][0]
    assert angular_error["available"] == "False"
