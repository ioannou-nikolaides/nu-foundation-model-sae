"""Matched-control sampling for concept validation."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .metrics import association_metrics


def quantile_codes(values: np.ndarray, bins: int) -> np.ndarray:
    finite = np.isfinite(values)
    codes = np.full(values.shape, -1, dtype=np.int64)
    if finite.sum() == 0:
        return codes
    qs = np.unique(np.quantile(values[finite], np.linspace(0, 1, bins + 1)))
    if len(qs) <= 2:
        codes[finite] = 0
    else:
        codes[finite] = np.digitize(values[finite], qs[1:-1], right=True)
    return codes


def matched_indices(
    labels: np.ndarray,
    metrics: Dict[str, np.ndarray],
    control_fields: Sequence[str],
    bins: int,
    min_per_class: int,
    random_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_seed)
    codes = [quantile_codes(metrics[field], bins) for field in control_fields]
    keys = np.stack(codes, axis=1)
    selected = []
    for key in sorted({tuple(row) for row in keys.tolist()}):
        if any(v < 0 for v in key):
            continue
        in_bin = np.all(keys == np.array(key)[None, :], axis=1)
        pos = np.flatnonzero(in_bin & labels)
        neg = np.flatnonzero(in_bin & ~labels)
        n = min(len(pos), len(neg))
        if n < min_per_class:
            continue
        selected.append(rng.choice(pos, size=n, replace=False))
        selected.append(rng.choice(neg, size=n, replace=False))
    if not selected:
        return np.array([], dtype=np.int64)
    return np.concatenate(selected)


def matching_schemes(required: Sequence[str], optional: Sequence[str]) -> dict[str, list[str]]:
    schemes = {"required": list(required)}
    for field in optional:
        schemes[f"required_plus_{field}"] = list(required) + [field]
    if optional:
        schemes["required_plus_all_optional"] = list(required) + list(optional)
    return schemes


def matched_control_rows(
    scores: np.ndarray,
    positive: np.ndarray,
    negative: np.ndarray,
    metrics: Dict[str, np.ndarray],
    schemes: dict[str, Sequence[str]],
    bins: int,
    min_per_class: int,
    random_seed: int,
    min_auroc: float,
    quantiles: Sequence[float] = (0.01, 0.05, 0.10),
) -> list[dict[str, float | int | str | bool]]:
    binary = positive | negative
    labels = positive[binary]
    rows = []
    for name, fields in schemes.items():
        available = [field for field in fields if field in metrics]
        missing = [field for field in fields if field not in metrics]
        if not available or missing:
            rows.append({
                "scheme": name,
                "fields": ",".join(fields),
                "missing_fields": ",".join(missing),
                "n_matched_events": 0,
                "n_matched_pairs": 0,
                "auroc": float("nan"),
                "delta": float("nan"),
                "survives": False,
            })
            continue
        idx = matched_indices(
            labels=labels,
            metrics={key: value[binary] for key, value in metrics.items()},
            control_fields=available,
            bins=bins,
            min_per_class=min_per_class,
            random_seed=random_seed,
        )
        if len(idx) == 0:
            row = {"auroc": float("nan"), "delta": float("nan")}
        else:
            row = association_metrics(scores[binary][idx], labels[idx], ~labels[idx], quantiles)
        auroc = float(row["auroc"])
        rows.append({
            "scheme": name,
            "fields": ",".join(available),
            "missing_fields": "",
            "n_matched_events": int(len(idx)),
            "n_matched_pairs": int(len(idx) // 2),
            "auroc": auroc,
            "delta": float(row["delta"]),
            "survives": bool(np.isfinite(auroc) and auroc >= min_auroc),
        })
    return rows
