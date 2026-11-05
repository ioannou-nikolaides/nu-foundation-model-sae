"""Metrics for ranking SAE latents against concept labels."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np


def auroc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    """Compute AUROC for a single score vector without sklearn."""
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    _unique, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        idx = np.flatnonzero(inverse == group)
        ranks[idx] = ranks[idx].mean()
    rank_sum_pos = ranks[labels].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def top_mask(scores: np.ndarray, q: float) -> np.ndarray:
    """Mask the top q fraction of events by score."""
    n_top = max(1, int(math.ceil(len(scores) * q)))
    idx = np.argpartition(scores, -n_top)[-n_top:]
    mask = np.zeros(len(scores), dtype=bool)
    mask[idx] = True
    return mask


def enrichment_at_top(scores: np.ndarray, positive: np.ndarray, q: float) -> tuple[float, float]:
    """Return `(positive_rate_in_top_q, enrichment_over_base_rate)`."""
    top = top_mask(scores, q)
    base = float(positive.mean())
    rate = float(positive[top].mean())
    return rate, rate / max(base, 1e-12)


def activation_quantiles(scores: np.ndarray, quantiles: Iterable[float] = (0, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0)) -> dict[str, float]:
    finite = scores[np.isfinite(scores)]
    if finite.size == 0:
        return {f"q{int(q * 100):02d}": float("nan") for q in quantiles}
    return {f"q{int(q * 100):02d}": float(np.quantile(finite, q)) for q in quantiles}


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 2:
        return float("nan")
    x_f = x[finite]
    y_f = y[finite]
    if float(np.std(x_f)) == 0.0 or float(np.std(y_f)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x_f, y_f)[0, 1])


def association_metrics(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    quantiles: Iterable[float] = (0.01, 0.05, 0.10),
) -> dict[str, float | int | bool | dict[str, float]]:
    """Compute binary association metrics for one latent score vector."""
    binary = positive | negative
    labels = positive[binary]
    binary_scores = scores[binary]
    mean_positive = float(scores[positive].mean()) if positive.any() else float("nan")
    mean_negative = float(scores[negative].mean()) if negative.any() else float("nan")
    row: dict[str, float | int | bool | dict[str, float]] = {
        "n_events": int(len(scores)),
        "n_positive": int(positive.sum()),
        "n_negative": int(negative.sum()),
        "base_positive_rate": float(positive.mean()),
        "mean_positive": mean_positive,
        "mean_negative": mean_negative,
        "delta": mean_positive - mean_negative,
        "auroc": auroc_from_scores(labels, binary_scores),
        "firing_rate": float((scores > 0).mean()),
        "positive_direction": bool(mean_positive > mean_negative),
        "positive_quantiles": activation_quantiles(scores[positive]),
        "negative_quantiles": activation_quantiles(scores[negative]),
    }
    for q in quantiles:
        rate, enrichment = enrichment_at_top(scores, positive, float(q))
        pct = int(round(float(q) * 100))
        row[f"top{pct}_positive_rate"] = rate
        row[f"top{pct}_enrichment"] = enrichment
    return row


def bootstrap_confidence_intervals(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    n_bootstrap: int,
    random_seed: int,
    quantiles: Iterable[float] = (0.01, 0.05, 0.10),
    ci: tuple[float, float] = (0.025, 0.975),
) -> list[dict[str, float | str]]:
    """Bootstrap CIs for association metrics on the positive/negative subset."""
    binary_idx = np.flatnonzero(positive | negative)
    if binary_idx.size == 0 or n_bootstrap <= 0:
        return []
    rng = np.random.default_rng(random_seed)
    values: dict[str, list[float]] = {"auroc": [], "delta": []}
    for q in quantiles:
        values[f"top{int(round(float(q) * 100))}_enrichment"] = []

    for _ in range(n_bootstrap):
        sample = rng.choice(binary_idx, size=binary_idx.size, replace=True)
        sample_positive = positive[sample]
        sample_negative = negative[sample]
        if sample_positive.sum() == 0 or sample_negative.sum() == 0:
            continue
        row = association_metrics(scores[sample], sample_positive, sample_negative, quantiles)
        for key in values:
            values[key].append(float(row[key]))

    rows = []
    for key, vals in values.items():
        arr = np.asarray(vals, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            rows.append({"metric": key, "mean": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")})
        else:
            rows.append({
                "metric": key,
                "mean": float(finite.mean()),
                "ci_low": float(np.quantile(finite, ci[0])),
                "ci_high": float(np.quantile(finite, ci[1])),
            })
    return rows
