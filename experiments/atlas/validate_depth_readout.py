#!/usr/bin/env python
"""Association step and matched-control validation for detector-geometry read-outs (Appendix B.4).

Ranks SAE latents by association with a detector-geometry contrast (default:
outer vs inner events by charge-weighted radius ``r_c``), with matched controls
on kinematic / charge / auxiliary confounds that must not define the concept.
Also used for the detector-depth read-out (z_depth, layer 2) via the depth contrast configs.

Geometry features require per-pulse sensor positions, which the activation cache
does not store, so this runs a single backbone pass that emits event-aligned
activations + auxiliary metrics + geometry metrics together.

Outputs: candidate_latents.csv, control tables, top-event tables, plots/ and summary.md.
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from polarbert.icecube_dataset import IceCubeDataset

from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry, GEOMETRY_KEYS, batch_geometry_metrics, percentile_masks,
)
from nu_foundation_model_sae.concept_validation.metrics import auroc_from_scores, pearson_corr
from nu_foundation_model_sae.concept_validation.matching import matched_indices
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split

from experiments.atlas.validate_readouts import (
    encode_sae, load_sae, resolve_device, resolve_output_dir, top_mask,
)

# Confound variables a geometry feature must be independent of (controls + artifact
# checks). These never define the concept.
CONFOUND_VARS = ["n_pulses", "total_charge", "f_aux", "q_aux", "zenith", "azimuth"]


@torch.no_grad()
def collect_activations_aux_geometry(
    model: torch.nn.Module,
    data_dir: Path,
    layer: int,
    n_batches: int | None,
    batch_size: int,
    device: torch.device,
    geo: DetectorGeometry,
    start: int = 0,
    end: int | None = None,
) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
    """Single backbone pass -> CLS activations + auxiliary metrics + geometry metrics.

    Events confined to ``[start, end)``; ``n_batches=None`` exhausts the window
    once. The three metric families are computed from the same raw batch, so they
    stay event-aligned with the activations.
    """
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    exhaust = n_batches is None
    loader = iter(dataset)
    activations: List[torch.Tensor] = []
    metrics: Dict[str, List[np.ndarray]] = {}
    total = max(1, len(dataset)) if exhaust else n_batches

    batch_idx = 0
    while True:
        if exhaust:
            try:
                (x, lengths), (y, _c) = next(loader)
            except StopIteration:
                break
        else:
            if batch_idx >= n_batches:
                break
            try:
                (x, lengths), (y, _c) = next(loader)
            except StopIteration:
                loader = iter(dataset)
                (x, lengths), (y, _c) = next(loader)

        batch_metrics = batch_auxiliary_metrics(x, lengths, y)
        batch_metrics.update(batch_geometry_metrics(x, lengths, geo))
        for key, value in batch_metrics.items():
            metrics.setdefault(key, []).append(value)

        inp = (
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(lengths, dtype=torch.long, device=device),
        )
        with ActivationCache(model) as cache:
            _ = model(inp)
            cls_stack = cache.residual_stack(token_idx=0).cpu()
        if layer < 0 or layer >= cls_stack.shape[0]:
            raise ValueError(f"Layer {layer} out of range for stack shape {tuple(cls_stack.shape)}")
        activations.append(cls_stack[layer])

        batch_idx += 1
        if batch_idx % max(1, total // 10) == 0:
            print(f"Collected {batch_idx}/{total} activation batches [{start},{end})")

    return torch.cat(activations, dim=0).float(), {k: np.concatenate(v) for k, v in metrics.items()}


def build_concept_masks(metrics: Dict[str, np.ndarray], concept: Dict[str, Any]) -> Tuple[str, str, np.ndarray, np.ndarray]:
    """Percentile contrast on a geometry variable (config-driven, no hard-coded cuts)."""
    variable = concept["variable"]
    pos_cfg = concept["positive"]
    neg_cfg = concept["negative"]
    values = metrics[variable]
    positive, negative = percentile_masks(
        values,
        positive_percentile_min=pos_cfg.get("percentile_min"),
        negative_percentile_max=neg_cfg.get("percentile_max"),
    )
    return str(pos_cfg.get("name", "positive")), str(neg_cfg.get("name", "negative")), positive, negative


def rank_latents(
    z: np.ndarray,
    metrics: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    concept = cfg["concept"]
    ranking = cfg["ranking"]
    controls_cfg = cfg.get("controls", {})
    variable = concept["variable"]
    positive_name, negative_name, positive, negative = build_concept_masks(metrics, concept)
    binary = positive | negative
    labels = positive[binary]
    base_positive_rate = float(positive.mean())
    quantiles = [float(q) for q in ranking.get("enrichment_quantiles", [0.01, 0.05, 0.10])]
    artifact_vars = [v for v in cfg.get("artifact_checks", {}).get("variables", CONFOUND_VARS) if v in metrics]

    rows: List[Dict[str, Any]] = []
    for latent in range(z.shape[1]):
        scores = z[:, latent]
        binary_scores = scores[binary]
        mean_pos = float(scores[positive].mean()) if positive.any() else float("nan")
        mean_neg = float(scores[negative].mean()) if negative.any() else float("nan")
        row: Dict[str, Any] = {
            "latent": latent,
            "concept_variable": variable,
            "positive_name": positive_name,
            "negative_name": negative_name,
            "n_events": int(len(scores)),
            "n_positive": int(positive.sum()),
            "n_negative": int(negative.sum()),
            "base_positive_rate": base_positive_rate,
            "mean_positive": mean_pos,
            "mean_negative": mean_neg,
            "delta": mean_pos - mean_neg,
            "firing_rate": float((scores > 0).mean()),
            "auroc": auroc_from_scores(labels, binary_scores),
        }
        for q in quantiles:
            m = top_mask(scores, q)
            rate = float(positive[m].mean())
            pct = int(round(q * 100))
            row[f"top{pct}_positive_rate"] = rate
            row[f"top{pct}_enrichment"] = rate / max(base_positive_rate, 1e-12)
        # Artifact correlations: |corr| with confounds, and corr with the concept var.
        row["corr_concept_var"] = pearson_corr(scores, metrics[variable])
        max_abs = 0.0
        worst = ""
        for v in artifact_vars:
            c = pearson_corr(scores, metrics[v])
            row[f"corr_{v}"] = c
            if math.isfinite(c) and abs(c) > max_abs:
                max_abs, worst = abs(c), v
        row["max_abs_confound_corr"] = max_abs
        row["max_abs_confound_var"] = worst
        rows.append(row)

    # Matched controls: compute matched indices once per spec, apply to all latents.
    controls: List[Dict[str, Any]] = []
    if controls_cfg.get("enabled", False):
        specs = controls_cfg.get("specs", {})
        bins = int(controls_cfg.get("quantile_bins", 8))
        min_per_class = int(controls_cfg.get("min_per_class_per_bin", 5))
        seed = int(controls_cfg.get("random_seed", 123))
        binary_metrics = {k: v[binary] for k, v in metrics.items()}
        for name, fields in specs.items():
            available = [f for f in fields if f in metrics]
            idx_binary = (matched_indices(labels, binary_metrics, available, bins, min_per_class, seed)
                          if available else np.array([], dtype=np.int64))
            for row in rows:
                latent = int(row["latent"])
                if len(idx_binary) == 0:
                    c_auroc = c_delta = float("nan")
                else:
                    s = z[binary, latent][idx_binary]
                    y = labels[idx_binary]
                    c_auroc = auroc_from_scores(y, s)
                    c_delta = float(s[y].mean() - s[~y].mean())
                controls.append({
                    "latent": latent, "control": name, "fields": ",".join(fields),
                    "n_matched": int(len(idx_binary)), "auroc": c_auroc, "delta": c_delta,
                })
        by_latent: Dict[int, List[Dict[str, Any]]] = {}
        for c in controls:
            by_latent.setdefault(int(c["latent"]), []).append(c)
        min_control_auroc = float(ranking.get("min_control_auroc", 0.60))
        for row in rows:
            vals = [c["auroc"] for c in by_latent.get(int(row["latent"]), []) if math.isfinite(c["auroc"])]
            row["min_control_auroc"] = min(vals) if vals else float("nan")
            row["survives_controls"] = bool(vals and min(vals) >= min_control_auroc)
    else:
        for row in rows:
            row["min_control_auroc"] = float("nan")
            row["survives_controls"] = False

    min_raw_auroc = float(ranking.get("min_raw_auroc", 0.70))
    min_top1_enrichment = float(ranking.get("min_top1_enrichment", 2.0))
    for row in rows:
        row["candidate_geometry_feature"] = bool(
            row["auroc"] >= min_raw_auroc
            and row.get("top1_enrichment", 0.0) >= min_top1_enrichment
            and row["survives_controls"]
        )
    rows.sort(key=lambda r: (r["candidate_geometry_feature"], r["auroc"], r["delta"]), reverse=True)
    return rows, controls


def top_event_rows(z: np.ndarray, metrics: Dict[str, np.ndarray], latent: int, n: int) -> List[Dict[str, Any]]:
    scores = z[:, latent]
    n = min(n, len(scores))
    order = np.argsort(scores)[::-1][:n]
    extra = GEOMETRY_KEYS + ["f_aux", "q_aux", "n_pulses", "total_charge", "zenith", "azimuth"]
    out = []
    for rank, idx in enumerate(order, start=1):
        row = {"rank": rank, "event_idx": int(idx), "latent": latent, "activation": float(scores[idx])}
        for key in extra:
            if key in metrics:
                row[key] = float(metrics[key][idx])
        out.append(row)
    return out


def make_plots(out_dir: Path, z: np.ndarray, metrics: Dict[str, np.ndarray],
               rows: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    plots_cfg = cfg.get("plots", {})
    if not plots_cfg.get("enabled", True):
        return
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    n_latents = min(int(plots_cfg.get("top_latents", 8)), len(rows))
    scatter_keys = plots_cfg.get("scatter_vars", ["r_c", "z_c", "total_charge", "n_pulses", "zenith"])
    for row in rows[:n_latents]:
        latent = int(row["latent"])
        scores = z[:, latent]
        for key in scatter_keys:
            if key not in metrics:
                continue
            xv = metrics[key]
            finite = np.isfinite(xv) & np.isfinite(scores)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(xv[finite], scores[finite], s=3, alpha=0.2)
            ax.set_xlabel(key)
            ax.set_ylabel(f"z_{latent}")
            ax.set_title(f"Latent {latent}: activation vs {key}")
            fig.tight_layout()
            fig.savefig(plot_dir / f"latent_{latent}_vs_{key}.png", dpi=150)
            plt.close(fig)
        # x_c vs y_c top-event occupancy
        if "x_c" in metrics and "y_c" in metrics:
            top = top_mask(scores, float(plots_cfg.get("top_event_quantile", 0.01)))
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.scatter(metrics["x_c"], metrics["y_c"], s=2, alpha=0.05, color="grey", label="all")
            ax.scatter(metrics["x_c"][top], metrics["y_c"][top], s=8, alpha=0.6, color="red", label="top")
            ax.set_xlabel("x_c"); ax.set_ylabel("y_c"); ax.set_aspect("equal")
            ax.set_title(f"Latent {latent}: top-event x_c-y_c map"); ax.legend()
            fig.tight_layout()
            fig.savefig(plot_dir / f"latent_{latent}_xc_yc_map.png", dpi=150)
            plt.close(fig)


def write_summary(out_dir: Path, rows: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    top = rows[: int(cfg["ranking"].get("top_latents", 20))]
    candidates = [r for r in rows if r["candidate_geometry_feature"]]
    concept_name = cfg.get("concept_name", "Detector-Geometry")
    variable = cfg["concept"]["variable"]
    lines = [
        f"# {concept_name} Association and Matched-Control Validation",
        "",
        "Terminology: all hits here are candidate read-outs, not validated read-outs.",
        "",
        f"Concept variable: `{variable}` (percentile contrast)",
        f"Events: {rows[0]['n_events'] if rows else 0}",
        f"Positive class ({rows[0].get('positive_name','?') if rows else '?'}): {rows[0]['n_positive'] if rows else 0}",
        f"Negative class ({rows[0].get('negative_name','?') if rows else '?'}): {rows[0]['n_negative'] if rows else 0}",
        f"Candidate features passing thresholds: {len(candidates)}",
        "",
        "## Top Latents",
        "",
        "| latent | AUROC | Delta | top1 enrich | firing | min ctrl AUROC | survives | max|conf corr| (var) |",
        "|---:|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for r in top:
        lines.append(
            f"| {r['latent']} | {r['auroc']:.3f} | {r['delta']:.4g} | "
            f"{r.get('top1_enrichment', float('nan')):.2f} | {r['firing_rate']:.3f} | "
            f"{r['min_control_auroc']:.3f} | {r['survives_controls']} | "
            f"{r['max_abs_confound_corr']:.2f} ({r['max_abs_confound_var']}) |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- Candidates passing association + matched controls are **candidate inner/outer "
        "detector-geometry read-outs**, not validated read-outs.",
        "- A high `max|confound corr|` (n_pulses, total_charge, f_aux, q_aux, zenith, azimuth) "
        "flags a possible confound: label as a *confounded geometry candidate*.",
        "- Confirm with the geometry response profile and, finally, a causal removal test in the "
        "corresponding detector region before any geometry claim.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sae-checkpoint", type=Path, default=None)
    parser.add_argument("--sensor-geometry", type=Path, default=None)
    parser.add_argument("--n-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--layer", type=int, default=None,
                        help="Residual-stack layer to collect/encode (overrides config; "
                             "pair with a matching per-layer SAE checkpoint).")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)
    if args.sensor_geometry is not None:
        cfg.setdefault("paths", {})["sensor_geometry"] = str(args.sensor_geometry)
    if args.n_batches is not None:
        cfg.setdefault("activations", {})["n_batches"] = args.n_batches
    if args.batch_size is not None:
        cfg.setdefault("activations", {})["data_batch_size"] = args.batch_size
    if args.split is not None:
        cfg.setdefault("activations", {})["split"] = args.split
    if args.layer is not None:
        cfg.setdefault("activations", {})["layer"] = args.layer
    if args.no_plots:
        cfg.setdefault("plots", {})["enabled"] = False

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}\nOutput: {out_dir}")

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    layer = int(cfg["activations"].get("layer", sae_ckpt.get("layer", 8)))
    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
    print(f"Detector geometry: {geo.n_sensors} sensors, {geo.n_strings} strings, "
          f"z_split={geo.z_split:.1f}, r_split={geo.r_split:.1f}, "
          f"deepcore_doms={int(geo.deepcore_mask.sum())}")

    backbone = load_polarbert_model(
        checkpoint=Path(cfg["paths"]["checkpoint"]), config=cfg, device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    batch_size = int(cfg["activations"]["data_batch_size"])
    split_name = cfg["activations"].get("split")
    if split_name:
        win_start, win_end = resolve_split(split_name)
        n_batches = None
        print(f"Concept split {split_name!r} window [{win_start},{win_end}) "
              f"(~{effective_window_size(win_start, win_end, batch_size)} events)")
    else:
        win_start, win_end = 0, None
        n_batches = int(cfg["activations"]["n_batches"])

    acts, metrics = collect_activations_aux_geometry(
        model=backbone, data_dir=Path(cfg["paths"]["data_dir"]), layer=layer,
        n_batches=n_batches, batch_size=batch_size, device=device, geo=geo,
        start=win_start, end=win_end,
    )
    z = encode_sae(sae, acts, mu, sigma, device, batch_size)
    print(f"z shape: {z.shape}")

    # Optional band restriction: keep only events inside the given quantile windows of
    # confound variables, computed before the concept percentiles. This removes the
    # charge/multiplicity confound by construction: a geometry signal that survives within a
    # narrow (total_charge, n_pulses) band cannot be explained by those variables.
    restrict = cfg["concept"].get("restrict")
    if restrict:
        keep = np.ones(z.shape[0], dtype=bool)
        for var, (q_lo, q_hi) in restrict.items():
            vals = metrics[var]
            lo, hi = np.quantile(vals[np.isfinite(vals)], [float(q_lo), float(q_hi)])
            keep &= np.isfinite(vals) & (vals >= lo) & (vals <= hi)
        print(f"Restrict {dict(restrict)} -> {int(keep.sum())}/{len(keep)} events kept")
        z = z[keep]
        metrics = {k: v[keep] for k, v in metrics.items()}

    rows, controls = rank_latents(z, metrics, cfg)

    write_csv(out_dir / "candidate_latents.csv", rows)
    write_csv(out_dir / "matched_controls.csv", controls)
    top_dir = out_dir / "top_events"
    top_dir.mkdir(exist_ok=True)
    for row in rows[: int(cfg["ranking"].get("top_latents", 20))]:
        latent = int(row["latent"])
        write_csv(top_dir / f"latent_{latent}.csv",
                  top_event_rows(z, metrics, latent, int(cfg["ranking"].get("top_events_per_latent", 50))))
    make_plots(out_dir, z, metrics, rows, cfg)
    write_summary(out_dir, rows, cfg)
    write_json(out_dir / "metadata.json", {
        "cfg": cfg, "device": str(device), "sae_checkpoint": str(sae_path),
        "n_events": int(z.shape[0]), "n_latents": int(z.shape[1]),
        "z_split": geo.z_split, "r_split": geo.r_split,
        "n_deepcore_doms": int(geo.deepcore_mask.sum()),
    })
    print(f"Wrote geometry validation outputs to {out_dir}")
    print("Top candidate rows:")
    print(json.dumps(rows[:5], indent=2, default=str))


if __name__ == "__main__":
    main()
