"""The uncertainty-head intervention pass rule tests z in the direction of the prediction."""
import math

from experiments.uncertainty_head.train_and_intervene_uncertainty_head import _intervention_pass, _intervention_z_ok


def test_negative_prediction_passes_with_negative_z():
    # zero z_aux on the reference dictionary: M1=-0.059, z=-16.5, predicted error reduction.
    out = _intervention_pass(-0.059, -16.5, "negative", 0.02, 2.0)
    assert out["z_ok"] and out["sign_ok"] and out["pass"]


def test_negative_prediction_fails_with_positive_z():
    assert not _intervention_z_ok(3.0, "negative", 2.0)


def test_positive_prediction_is_one_sided():
    assert _intervention_z_ok(2.5, "positive", 2.0)
    assert not _intervention_z_ok(-2.5, "positive", 2.0)


def test_no_prediction_is_two_sided():
    assert _intervention_z_ok(-9.5, None, 2.0)
    assert _intervention_z_ok(-3.0, "monotone", 2.0)
    assert not _intervention_z_ok(1.4, None, 2.0)


def test_non_finite_z_fails():
    assert not _intervention_z_ok(math.nan, None, 2.0)
