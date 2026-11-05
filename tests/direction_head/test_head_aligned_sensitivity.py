"""Smoke tests for the latent-sensitivity stats helpers (no backbone)."""

from __future__ import annotations

import numpy as np

from nu_foundation_model_sae.concept_validation import latent_sensitivity as ls


def test_summary_and_frac():
    delta = np.array([0.0, 0.5, 2.0, 6.0, 10.0])
    sigma = np.array([0.1, 0.2, 1.0, 3.0, 8.0])
    st = ls.summary_stats(delta, sigma)
    assert st["frac_delta_gt_1deg"] == 0.6      # 2,6,10
    assert st["frac_delta_gt_5deg"] == 0.4      # 6,10
    assert st["max_delta_deg"] == 10.0
    assert st["median_delta_deg"] == 2.0


def test_enrichment_localized():
    # high-sensitivity events all sit in the "condition" region -> enrichment = 1/P(high)
    n = 1000
    high = np.zeros(n, bool); high[:50] = True          # P(high)=0.05
    cond = np.zeros(n, bool); cond[:100] = True          # first 100
    e = ls.enrichment(high, cond)                         # P(high|cond)=0.5 -> 10x
    assert abs(e - 10.0) < 1e-6
    # unlocalized: high spread uniformly -> enrichment ~1
    high2 = np.zeros(n, bool); high2[::20] = True
    assert abs(ls.enrichment(high2, cond) - 1.0) < 0.3


def test_binned_profile_monotone():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, size=5000)
    codes = np.clip((x // 2).astype(int), 0, 4)
    edges = np.array([0.0, 2, 4, 6, 8, 10])
    delta = x * 0.5 + rng.normal(0, 0.1, size=5000)      # increases with x
    rows = ls.binned_profile(delta, delta, codes, edges, hi_thr=4.0)
    means = [r["mean_delta"] for r in rows]
    assert means == sorted(means)                         # monotonic increasing
    assert rows[-1]["high_sensitivity_fraction"] > rows[0]["high_sensitivity_fraction"]
