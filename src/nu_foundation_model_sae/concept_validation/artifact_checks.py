"""Checks for candidate-feature artifacts and confounds."""

from __future__ import annotations

from typing import Any

import numpy as np

from .metrics import association_metrics, pearson_corr


def variable_relationship_rows(scores: np.ndarray, metrics: dict[str, np.ndarray], variables: list[str]) -> list[dict[str, Any]]:
    rows = []
    for variable in variables:
        if variable not in metrics:
            rows.append({
                "variable": variable,
                "available": False,
                "n_finite": 0,
                "pearson_corr": float("nan"),
                "mean_in_top1": float("nan"),
                "mean_all": float("nan"),
            })
            continue
        values = metrics[variable]
        finite = np.isfinite(values) & np.isfinite(scores)
        top_n = max(1, int(np.ceil(0.01 * len(scores))))
        top_idx = np.argpartition(scores, -top_n)[-top_n:]
        rows.append({
            "variable": variable,
            "available": True,
            "n_finite": int(finite.sum()),
            "pearson_corr": pearson_corr(scores, values),
            "mean_in_top1": float(np.nanmean(values[top_idx])),
            "mean_all": float(np.nanmean(values)),
        })
    return rows


def prespecified_value_rows(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    metric_values: np.ndarray,
    prespecified_values: list[int | float],
    metric_name: str,
) -> list[dict[str, Any]]:
    rows = []
    for value in prespecified_values:
        mask = metric_values == value
        row = association_metrics(scores[mask], positive[mask], negative[mask]) if mask.any() else {}
        rows.append({
            "subset": f"{metric_name}={value:g}",
            "n_events": int(mask.sum()),
            "n_positive": int(positive[mask].sum()),
            "n_negative": int(negative[mask].sum()),
            "auroc": float(row.get("auroc", float("nan"))),
            "delta": float(row.get("delta", float("nan"))),
            "top1_enrichment": float(row.get("top1_enrichment", float("nan"))),
            "positive_direction": bool(row.get("positive_direction", False)),
        })
    return rows


def binned_rows(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    metric_values: np.ndarray,
    bins: list[list[int | float]],
    metric_name: str,
) -> list[dict[str, Any]]:
    rows = []
    for low, high in bins:
        mask = (metric_values >= low) & (metric_values <= high)
        row = association_metrics(scores[mask], positive[mask], negative[mask]) if mask.any() else {}
        rows.append({
            "subset": f"{metric_name}_{low:g}_{high:g}",
            "low": float(low),
            "high": float(high),
            "n_events": int(mask.sum()),
            "n_positive": int(positive[mask].sum()),
            "n_negative": int(negative[mask].sum()),
            "auroc": float(row.get("auroc", float("nan"))),
            "delta": float(row.get("delta", float("nan"))),
            "top1_enrichment": float(row.get("top1_enrichment", float("nan"))),
            "positive_direction": bool(row.get("positive_direction", False)),
        })
    return rows


def top_event_rows(
    scores: np.ndarray,
    metrics: dict[str, np.ndarray],
    latent_id: int,
    top_k: int,
    variables: list[str],
) -> list[dict[str, Any]]:
    n = min(top_k, len(scores))
    order = np.argsort(scores)[::-1][:n]
    rows = []
    for rank, idx in enumerate(order, start=1):
        row: dict[str, Any] = {
            "rank": rank,
            "event_idx": int(idx),
            "latent": int(latent_id),
            "activation": float(scores[idx]),
        }
        for variable in variables:
            row[variable] = float(metrics[variable][idx]) if variable in metrics else float("nan")
        rows.append(row)
    return rows
