"""Numerical sanity checks for the angular-error helper."""

import math
import torch

from nu_foundation_model_sae.fidelity import angular_error_deg


def test_identical_vectors_have_zero_error():
    a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    err = angular_error_deg(a, a)
    assert torch.allclose(err, torch.zeros(2), atol=1e-3)


def test_opposite_vectors_have_180_degree_error():
    a = torch.tensor([[1.0, 0.0, 0.0]])
    b = -a
    err = angular_error_deg(a, b)
    assert math.isclose(float(err), 180.0, abs_tol=1e-2)


def test_orthogonal_vectors_have_90_degree_error():
    a = torch.tensor([[1.0, 0.0, 0.0]])
    b = torch.tensor([[0.0, 1.0, 0.0]])
    err = angular_error_deg(a, b)
    assert math.isclose(float(err), 90.0, abs_tol=1e-2)


def test_unnormalized_inputs_are_normalized():
    a = torch.tensor([[2.0, 0.0, 0.0]])     # not unit
    b = torch.tensor([[0.0, 5.0, 0.0]])
    err = angular_error_deg(a, b)
    assert math.isclose(float(err), 90.0, abs_tol=1e-2)
