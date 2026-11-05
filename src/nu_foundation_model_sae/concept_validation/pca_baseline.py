"""PCA baseline for the SAE concept-validation comparison.

This module provides the linear-variance control against which the SAE concept
claims are judged. It deliberately mirrors the SAE pipeline's frame and metrics:

  * PCA is fit in the **same normalized activation frame** as the SAE — the CLS
    activation is z-scored with the SAE checkpoint's ``mu``/``sigma`` before any
    eigendecomposition, so a PCA component and an SAE latent are directly
    comparable directions in the same space.
  * Component scores use the SAE isolation metrics (AUROC, top-1% enrichment,
    matched-control AUROC) via the exact functions in ``run_isolation`` so the
    numbers are apples-to-apples with the reported SAE latents.
  * Ablation removes a single component's contribution in the normalized frame
    (``x - s_j v_j``) and re-injects it at the same hook site the SAE causal
    pipeline patches, so ``Δ angular error`` is measured identically.

Signs of PCA components are arbitrary; every concept orients each component's
sign on ``concept_dev`` (positive class scores higher) and freezes that sign for
``concept_test``/``causal_test`` — no test-set leakage into sign, threshold, or
component selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- fit


@dataclass
class PCAModel:
    """A fitted PCA in the SAE-normalized frame.

    ``components[j]`` is the unit eigenvector v_j (row-major, variance-ordered);
    ``mean`` is the per-dim mean of the normalized training activations (≈0 by
    construction when ``mu``/``sigma`` come from the same split, kept explicit
    for correctness on other splits); ``mu``/``sigma`` are the normalization used
    to enter the frame and are needed to un-normalize during ablation.
    """

    mean: np.ndarray                 # (D,)
    components: np.ndarray           # (D, D) row j = v_j
    explained_variance: np.ndarray   # (D,) eigenvalues, descending
    explained_variance_ratio: np.ndarray  # (D,)
    mu: np.ndarray                   # (D,) SAE normalization mean
    sigma: np.ndarray                # (D,) SAE normalization std
    n_train: int
    layer: int
    norm_source: str                 # "sae_checkpoint" | "sae_train"

    @property
    def cumulative_explained_variance_ratio(self) -> np.ndarray:
        return np.cumsum(self.explained_variance_ratio)

    def normalize(self, x_raw: np.ndarray) -> np.ndarray:
        return (x_raw - self.mu[None, :]) / self.sigma[None, :]

    def score(self, x_norm: np.ndarray) -> np.ndarray:
        """Signed component scores s_j(e) = v_j^T (x_norm - mean). Shape (N, D)."""
        return (x_norm - self.mean[None, :]) @ self.components.T

    def reconstruct_norm(self, x_norm: np.ndarray, m: int) -> np.ndarray:
        """Reconstruct normalized activations from the top-``m`` components."""
        s = (x_norm - self.mean[None, :]) @ self.components[:m].T
        return self.mean[None, :] + s @ self.components[:m]


def fit_pca_streaming(
    acts_raw: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    layer: int,
    norm_source: str,
    chunk: int = 65536,
    n_components: Optional[int] = None,
) -> PCAModel:
    """Fit full PCA on normalized activations via a streamed covariance.

    A ``D×D`` gram matrix and a length-``D`` sum are accumulated in chunks (D is
    small, 256), then the covariance is eigendecomposed. This is more stable and
    memory-light than materializing all normalized activations, per the design
    note. ``acts_raw`` is the raw CLS activation (N, D); it is normalized with
    ``mu``/``sigma`` inside so the PCA frame matches the SAE exactly.
    """
    acts_raw = np.asarray(acts_raw, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64).reshape(-1)
    sigma = np.asarray(sigma, dtype=np.float64).reshape(-1)
    n, d = acts_raw.shape
    gram = np.zeros((d, d), dtype=np.float64)
    ssum = np.zeros(d, dtype=np.float64)
    for start in range(0, n, chunk):
        xb = (acts_raw[start:start + chunk] - mu[None, :]) / sigma[None, :]
        gram += xb.T @ xb
        ssum += xb.sum(axis=0)
    mean = ssum / n
    # Covariance of the normalized data (unbiased): (Σ xx^T - n mean mean^T)/(n-1)
    cov = (gram - n * np.outer(mean, mean)) / (n - 1)
    cov = 0.5 * (cov + cov.T)  # symmetrize against round-off
    evals, evecs = np.linalg.eigh(cov)      # ascending
    order = np.argsort(evals)[::-1]
    evals = evals[order]
    components = evecs[:, order].T          # row j = v_j
    evals = np.clip(evals, 0.0, None)
    ratio = evals / max(evals.sum(), 1e-12)
    if n_components is not None:
        components = components[:n_components]
        evals = evals[:n_components]
        ratio = ratio[:n_components]
    return PCAModel(
        mean=mean.astype(np.float32),
        components=components.astype(np.float32),
        explained_variance=evals.astype(np.float32),
        explained_variance_ratio=ratio.astype(np.float32),
        mu=mu.astype(np.float32),
        sigma=sigma.astype(np.float32),
        n_train=int(n),
        layer=int(layer),
        norm_source=norm_source,
    )


def save_pca_model(path, model: PCAModel) -> None:
    np.savez(
        path,
        mean=model.mean,
        components=model.components,
        explained_variance=model.explained_variance,
        explained_variance_ratio=model.explained_variance_ratio,
        cumulative_explained_variance_ratio=model.cumulative_explained_variance_ratio,
        mu=model.mu,
        sigma=model.sigma,
        n_train=model.n_train,
        layer=model.layer,
        norm_source=model.norm_source,
    )


def load_pca_model(path) -> PCAModel:
    blob = np.load(path, allow_pickle=True)
    return PCAModel(
        mean=blob["mean"],
        components=blob["components"],
        explained_variance=blob["explained_variance"],
        explained_variance_ratio=blob["explained_variance_ratio"],
        mu=blob["mu"],
        sigma=blob["sigma"],
        n_train=int(blob["n_train"]),
        layer=int(blob["layer"]),
        norm_source=str(blob["norm_source"]),
    )


# ---------------------------------------------------------------- sign & metrics


def orient_signs(scores_dev: np.ndarray, positive: np.ndarray, negative: np.ndarray) -> np.ndarray:
    """Per-component sign so the positive class scores higher, fit on dev only.

    ``scores_dev`` is (N, C). Returns (C,) of ±1. Components with no separation
    default to +1.
    """
    pos_mean = scores_dev[positive].mean(axis=0)
    neg_mean = scores_dev[negative].mean(axis=0)
    signs = np.where(pos_mean >= neg_mean, 1.0, -1.0).astype(np.float32)
    return signs


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman rho with average ranks; NaN-safe on the shared finite support."""
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 3:
        return float("nan")
    ra = _rankdata(a[finite])
    rb = _rankdata(b[finite])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1)
    _u, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    for g in np.flatnonzero(counts > 1):
        idx = np.flatnonzero(inv == g)
        ranks[idx] = ranks[idx].mean()
    return ranks


# -------------------------------------------------------------- reconstruction


def reconstruction_r2(model: PCAModel, x_norm: np.ndarray, m_values: Sequence[int]) -> List[Dict[str, float]]:
    """Per-``m`` reconstruction R² of normalized CLS on a held-out split.

    R² = 1 - ||X - X̂_m||²_F / ||X - mean||²_F, i.e. fraction of normalized-frame
    variance captured by the top-``m`` components. ``m=D`` gives ≈1.
    """
    x_norm = np.asarray(x_norm, dtype=np.float64)
    xc = x_norm - model.mean[None, :]
    denom = float((xc ** 2).sum())
    s_full = xc @ model.components.T  # (N, D)
    rows: List[Dict[str, float]] = []
    for m in m_values:
        m = int(min(m, model.components.shape[0]))
        recon_c = s_full[:, :m] @ model.components[:m]
        resid = xc - recon_c
        r2 = 1.0 - float((resid ** 2).sum()) / max(denom, 1e-12)
        rows.append({"m": m, "recon_r2": r2, "cum_explained_var_ratio":
                     float(model.cumulative_explained_variance_ratio[m - 1])})
    return rows
