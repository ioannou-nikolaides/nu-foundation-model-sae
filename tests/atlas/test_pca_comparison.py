"""Smoke tests for the PCA baseline core (no backbone / no cluster data)."""

from __future__ import annotations

import numpy as np

from nu_foundation_model_sae.concept_validation.pca_baseline import (
    fit_pca_streaming, orient_signs, reconstruction_r2, spearman_corr,
)


def _planted_activations(n=4000, d=16, seed=0):
    """A dominant variance axis correlated with a binary concept + a charge axis."""
    rng = np.random.default_rng(seed)
    concept = rng.integers(0, 2, size=n).astype(bool)
    charge = rng.normal(size=n)
    base = rng.normal(scale=0.3, size=(n, d))
    base[:, 0] += 3.0 * concept                      # big axis ~ concept
    base[:, 1] += 2.0 * charge                        # second axis ~ charge
    mu = base.mean(0)
    sigma = base.std(0).clip(1e-4)
    return base.astype(np.float32), mu, sigma, concept, charge


def test_fit_orders_variance_and_reconstructs():
    acts, mu, sigma, _c, _q = _planted_activations()
    model = fit_pca_streaming(acts, mu, sigma, layer=8, norm_source="sae_train")
    # eigenvalues descending, ratios sum to 1
    assert np.all(np.diff(model.explained_variance) <= 1e-5)
    assert abs(float(model.explained_variance_ratio.sum()) - 1.0) < 1e-4
    # full-rank reconstruction is near-perfect; and reconstruction R^2 at m must
    # equal the cumulative explained-variance ratio (mean-centered normalized frame)
    x_norm = model.normalize(acts)
    rows = reconstruction_r2(model, x_norm, [1, 8, 16])
    r2 = {r["m"]: r["recon_r2"] for r in rows}
    assert r2[16] > 0.999
    for r in rows:
        assert abs(r["recon_r2"] - r["cum_explained_var_ratio"]) < 1e-4


def test_orient_signs_and_concept_separation():
    acts, mu, sigma, concept, _q = _planted_activations()
    model = fit_pca_streaming(acts, mu, sigma, layer=8, norm_source="sae_train")
    S = model.score(model.normalize(acts))
    signs = orient_signs(S, concept, ~concept)
    Ss = S * signs
    # after orientation the positive class scores higher on the top concept PC
    seps = Ss[concept].mean(0) - Ss[~concept].mean(0)
    assert seps.max() > 0.5
    assert np.all(seps >= -1e-6)  # every component oriented so pos>=neg


def test_spearman_matches_sign():
    x = np.arange(100.0)
    assert spearman_corr(x, x) > 0.999
    assert spearman_corr(x, -x) < -0.999
