"""Plotting helpers for concept-validation reports."""

from __future__ import annotations

from pathlib import Path


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def scatter_artifact_plots(
    out_dir: Path,
    scores: np.ndarray,
    metrics: dict[str, np.ndarray],
    variables: list[str],
    latent_id: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for variable in variables:
        if variable not in metrics:
            continue
        x = metrics[variable]
        finite = np.isfinite(x) & np.isfinite(scores)
        if finite.sum() == 0:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.scatter(x[finite], scores[finite], s=3, alpha=0.2)
        ax.set_xlabel(variable)
        ax.set_ylabel(f"z_{latent_id}")
        ax.set_title(f"Latent {latent_id}: activation vs {variable}")
        fig.tight_layout()
        fig.savefig(out_dir / f"latent_{latent_id}_vs_{variable}.png", dpi=160)
        plt.close(fig)


def top_event_histograms(
    out_dir: Path,
    scores: np.ndarray,
    metrics: dict[str, np.ndarray],
    variables: list[str],
    latent_id: int,
    top_k: int,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = min(top_k, len(scores))
    top_idx = np.argsort(scores)[::-1][:n]
    for variable in variables:
        if variable not in metrics:
            continue
        values = metrics[variable]
        finite_all = values[np.isfinite(values)]
        finite_top = values[top_idx][np.isfinite(values[top_idx])]
        if finite_all.size == 0 or finite_top.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(finite_all, bins=50, alpha=0.35, density=True, label="all")
        ax.hist(finite_top, bins=50, alpha=0.65, density=True, label=f"top {n}")
        ax.set_xlabel(variable)
        ax.set_ylabel("density")
        ax.set_title(f"Latent {latent_id}: top-event {variable}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"latent_{latent_id}_top{n}_{variable}_hist.png", dpi=160)
        plt.close(fig)
