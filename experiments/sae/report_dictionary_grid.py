#!/usr/bin/env python
"""Evaluate the expansion and sparsity grid (Table 2) on concept-independent intrinsic metrics.

Reads the single results.csv written by train_dictionary and produces:
  - a ranked markdown comparison table over the 3x3 (expansion, k) grid
  - 3x3 heatmaps of the key intrinsic metrics
  - a short interpretation flagging the most specialized / least redundant configuration

Metric families (all concept-independent; see eval.py):
  reconstruction : val_r2_raw, val_r2_norm, fid_recovered      (saturated -> report only)
  density        : frac_dense_gt_10pct, frac_dense_gt_50pct    (lower = more specialized)
  utilization    : effective_alive_latents, alive_gt_1pct, dead_latents
  geometry       : decoder_cos_max_mean/_p95, frac_decoder_cos_gt_0p9 (lower = less splitting)
  shrinkage      : l2_ratio                                    (closer to 1 = less shrinkage)

    python -m experiments.sae.report_dictionary_grid \
        --root $NFM_ARTIFACT_ROOT/reproduced/<grid output dir>
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRICS = [
    ("val_r2_raw", "R²(raw)", "max"),
    ("val_r2_norm", "R²(norm)", "max"),
    ("fid_recovered", "fidelity", "max"),
    ("frac_dense_gt_10pct", "dense>10%", "min"),
    ("frac_dense_gt_50pct", "dense>50%", "min"),
    ("effective_alive_latents", "eff_alive", "max"),
    ("alive_gt_1pct", "alive>1%", "max"),
    ("dead_latents", "dead", "min"),
    ("decoder_cos_max_mean", "dec_cos_mean", "min"),
    ("decoder_cos_max_p95", "dec_cos_p95", "min"),
    ("frac_decoder_cos_gt_0p9", "dec_cos>0.9", "min"),
    ("l2_ratio", "l2_ratio", "near1"),
]


def _find_results(root: Path) -> Path:
    hits = sorted(root.rglob("results.csv"))
    if not hits:
        raise SystemExit(f"No results.csv under {root}")
    # prefer the shallowest (train_dictionary writes one at the run root)
    return min(hits, key=lambda p: len(p.parts))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="Grid output dir.")
    args = ap.parse_args()

    csv_path = _find_results(args.root)
    df = pd.read_csv(csv_path)
    df = df.sort_values(["expansion", "k"]).reset_index(drop=True)
    print(f"Loaded {len(df)} runs from {csv_path}\n")

    expansions = sorted(df["expansion"].unique())
    ks = sorted(df["k"].unique())

    # ---- markdown comparison table ----
    cols = ["expansion", "k", "hidden_dim"] + [m for m, _, _ in METRICS]
    have = [c for c in cols if c in df.columns]
    lines = ["# Expansion x k Grid: Intrinsic Metric Comparison", ""]
    lines.append(f"Source: `{csv_path}`")
    lines.append("")
    header = "| " + " | ".join(have) + " |"
    sep = "|" + "|".join(["---"] * len(have)) + "|"
    lines += [header, sep]
    for _, r in df.iterrows():
        vals = []
        for c in have:
            v = r[c]
            if isinstance(v, float):
                vals.append(f"{v:.4f}" if abs(v) < 100 else f"{v:.1f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    lines.append("")

    # deltas relative to the expansion=2, k=16 configuration
    ref = df[(df["expansion"] == 2.0) & (df["k"] == 16)]
    if len(ref):
        ref = ref.iloc[0]
        lines.append("## Change vs expansion=2, k=16")
        lines.append("")
        lines += ["| config | Δdense>10% | Δeff_alive | Δdec_cos_p95 | ΔR²(raw) | Δfid |",
                  "|---|---|---|---|---|---|"]
        for _, r in df.iterrows():
            if r["expansion"] == 2.0 and r["k"] == 16:
                continue
            def d(c):
                return r[c] - ref[c] if c in df.columns else float("nan")
            lines.append(
                f"| exp={r['expansion']:g}, k={int(r['k'])} | "
                f"{d('frac_dense_gt_10pct'):+.3f} | {d('effective_alive_latents'):+.1f} | "
                f"{d('decoder_cos_max_p95'):+.3f} | {d('val_r2_raw'):+.4f} | "
                f"{d('fid_recovered'):+.4f} |"
            )
        lines.append("")

    md_path = args.root / "intrinsic_metric_comparison.md"
    md_path.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nWrote {md_path}")

    # ---- heatmaps ----
    plot_metrics = [
        ("frac_dense_gt_10pct", "frac dense >10% (lower better)"),
        ("frac_dense_gt_50pct", "frac dense >50% (lower better)"),
        ("effective_alive_latents", "effective alive latents (higher better)"),
        ("decoder_cos_max_p95", "decoder cos p95 (lower better)"),
        ("frac_decoder_cos_gt_0p9", "frac dec cos >0.9 (lower better)"),
        ("val_r2_raw", "R² raw (higher better)"),
        ("fid_recovered", "fidelity recovered (higher better)"),
        ("dead_latents", "dead latents (lower better)"),
        ("l2_ratio", "L2 ratio (near 1 better)"),
    ]
    plot_metrics = [(m, t) for m, t in plot_metrics if m in df.columns]
    ncol = 3
    nrow = int(np.ceil(len(plot_metrics) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3.4 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (m, title) in zip(axes, plot_metrics):
        grid = np.full((len(expansions), len(ks)), np.nan)
        for i, e in enumerate(expansions):
            for j, kk in enumerate(ks):
                sub = df[(df["expansion"] == e) & (df["k"] == kk)]
                if len(sub):
                    grid[i, j] = sub.iloc[0][m]
        im = ax.imshow(grid, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"k={k}" for k in ks])
        ax.set_yticks(range(len(expansions)))
        ax.set_yticklabels([f"x{e:g}" for e in expansions])
        ax.set_title(title, fontsize=9)
        for i in range(len(expansions)):
            for j in range(len(ks)):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.3g}", ha="center", va="center",
                            color="white", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in axes[len(plot_metrics):]:
        ax.axis("off")
    fig.tight_layout()
    fig_path = args.root / "intrinsic_metric_heatmaps.png"
    fig.savefig(fig_path, dpi=130)
    print(f"Wrote {fig_path}")


if __name__ == "__main__":
    main()
