import csv

import numpy as np
import torch

from experiments.uncertainty_head.replicate_dose_response import (
    PUBLISHED_CRITERION_M1,
    SUMMARY_HEADER,
    _intervention_metrics,
    criterion_seed1_reproduction,
    monotonicity_verdict,
    predict_u_mlp_from_z,
    seed_replicates_uncertainty_head_monotonicity,
    write_summary_csv,
)


def test_monotonicity_detects_decreasing_vshape_and_increasing():
    s = [0.0, 0.5, 0.8, 1.25, 2.0]

    dec = monotonicity_verdict(s, [5.0, 4.0, 3.0, 2.0, 1.0])
    assert dec["monotone"] is True
    assert dec["monotonicity_spearman"] == -1.0
    assert dec["sign_matches_seed1"] is True

    vshape = monotonicity_verdict(s, [2.0, 0.5, 0.1, 0.6, 2.5])
    assert vshape["monotone"] is False

    inc = monotonicity_verdict(s, [1.0, 2.0, 3.0, 4.0, 5.0])
    assert inc["monotone"] is True
    assert inc["monotonicity_spearman"] == 1.0
    assert inc["sign_matches_seed1"] is False


def test_seed_replicates_only_when_both_classes_monotone_negative():
    good = {
        "clean_bright": {"monotone": True, "sign_matches_seed1": True},
        "clean_dim": {"monotone": True, "sign_matches_seed1": True},
    }
    assert seed_replicates_uncertainty_head_monotonicity(good) is True

    for cls in ("clean_bright", "clean_dim"):
        bad = {key: dict(value) for key, value in good.items()}
        bad[cls]["sign_matches_seed1"] = False
        assert seed_replicates_uncertainty_head_monotonicity(bad) is False

        bad = {key: dict(value) for key, value in good.items()}
        bad[cls]["monotone"] = False
        assert seed_replicates_uncertainty_head_monotonicity(bad) is False


def test_criterion_comparison_passes_within_tolerance_and_fails_outside():
    rows = [
        {
            "class": cls_name,
            "s": s,
            "M1": value,
            "n_events": 472 if cls_name == "clean_bright" else 246,
        }
        for (cls_name, s), value in PUBLISHED_CRITERION_M1.items()
    ]
    assert criterion_seed1_reproduction(rows)["passed"] is True

    rows[0]["M1"] = 0.25
    criterion = criterion_seed1_reproduction(rows)
    assert criterion["passed"] is False
    assert criterion["checks"][0]["passed"] is False


def test_summary_csv_writer_documents_header(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary_csv(path, [])

    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == SUMMARY_HEADER


def test_intervention_metrics_pinned_on_synthetic_fixture():
    baseline = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    intervened = np.array([5.0, 4.0, 2.0, 3.0, 1.0, 0.0], dtype=np.float32)
    delta = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    mask = np.ones(6, dtype=bool)

    metrics = _intervention_metrics(baseline, intervened, delta, delta, mask)

    assert metrics["n_events"] == 6
    assert metrics["M1"] == 0.0
    assert metrics["M2"] == -1.0
    assert np.isclose(metrics["M3"], -1.9428571428571428)


def test_pred_reconstruction_algebra_identity_when_frames_match():
    class TinySAE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = torch.nn.Linear(3, 3, bias=False)
            self.pre_bias = torch.nn.Parameter(torch.tensor([0.5, -1.0, 2.0]))
            with torch.no_grad():
                self.decoder.weight.copy_(torch.eye(3))

    sae = TinySAE()
    z = torch.tensor([[1.0, 2.0, 3.0], [0.25, 0.5, 0.75]])
    mu = torch.tensor([10.0, 20.0, 30.0])
    sigma = torch.tensor([2.0, 4.0, 8.0])
    head_frame = {"mu": mu.clone(), "sigma": sigma.clone()}
    mlp = torch.nn.Linear(3, 1, bias=False)
    with torch.no_grad():
        mlp.weight.fill_(1.0)

    _pred, h_norm = predict_u_mlp_from_z(
        sae,
        z,
        mu,
        sigma,
        head_frame,
        mlp,
        torch.device("cpu"),
        batch_size=1,
        return_h_norm=True,
    )

    recon = z.numpy() + sae.pre_bias.detach().numpy()
    np.testing.assert_array_equal(h_norm, recon.astype(np.float32))
