#!/usr/bin/env python
"""Concept association and matched-control validation for SAE latents.

Ranks latents by association (AUROC) with a binary event concept, e.g.
auxiliary-dominated vs clean events, on a named split (discovery split
concept_dev, validation split concept_test), then checks the candidates against
the matched controls (Sec. 2.3, Appendix B.1). Kept separate from SAE
training and evaluation.
Inputs: config YAML (concept, controls, paths), checkpoint, event data.
Outputs: candidate tables, plots, and summary.md in the output directory.
"""

from __future__ import annotations

import argparse
import csv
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

from nu_foundation_model_sae.data import (
    ActivationCache, batch_auxiliary_metrics, raw_charge_from_feature,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.objective import write_rows_csv
from nu_foundation_model_sae.sae import TopKSparseAutoencoder
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def resolve_output_dir(paths: Dict[str, Any], override: Path | None) -> Path:
    out = override if override is not None else Path(paths["output_dir"])
    if paths.get("timestamp_subdir", False) and override is None:
        out = out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


@torch.no_grad()
def collect_activations_and_aux_metrics(
    model: torch.nn.Module,
    data_dir: Path,
    layer: int,
    n_batches: int | None,
    batch_size: int,
    device: torch.device,
    start: int = 0,
    end: int | None = None,
) -> Tuple[torch.Tensor, Dict[str, np.ndarray]]:
    """Collect layer-``layer`` CLS activations + auxiliary metrics over a window.

    Events are confined to ``[start, end)``. ``n_batches=None`` exhausts the
    window once (used when a named split defines the event set); an integer
    reads a fixed number of batches (wrapping around on StopIteration).
    The auxiliary-metric computation is shared with SAE-split materialization
    via :func:`batch_auxiliary_metrics`.
    """
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    exhaust = n_batches is None
    batch_iter = iter(dataset)
    loader = batch_iter
    activations: List[torch.Tensor] = []
    metrics: Dict[str, List[np.ndarray]] = {}
    total = max(1, len(dataset)) if exhaust else n_batches

    batch_idx = 0
    while True:
        if exhaust:
            try:
                (x, lengths), (y, _c) = next(batch_iter)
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

        for key, value in batch_auxiliary_metrics(x, lengths, y).items():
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


def load_sae(path: Path, device: torch.device) -> Tuple[TopKSparseAutoencoder, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)

    row = ckpt.get("row", {})
    input_dim = int(ckpt["mu"].shape[-1])
    hidden_dim = int(ckpt["hidden_dim"])
    k = int(ckpt["k"])
    sae = TopKSparseAutoencoder(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        k=k,
        aux_k=int(row.get("aux_k", 512)),
        aux_coef=float(row.get("aux_coef", 0.0)),
        dead_steps_threshold=int(row.get("dead_steps_threshold", 256)),
        batch_topk=(row.get("sae_mode", "batchtopk") == "batchtopk"),
        encoder_init_decoder=bool(row.get("encoder_init_decoder", True)),
    ).to(device)
    sae.load_state_dict(ckpt["model_state_dict"])
    sae.eval()
    return sae, ckpt["mu"].to(device), ckpt["sigma"].to(device), ckpt


@torch.no_grad()
def encode_sae(model: TopKSparseAutoencoder, acts: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor,
               device: torch.device, batch_size: int) -> np.ndarray:
    parts: List[np.ndarray] = []
    for start in range(0, acts.shape[0], batch_size):
        x = acts[start:start + batch_size].to(device)
        x_norm = (x - mu) / sigma
        _xhat, z, _losses = model(x_norm)
        parts.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def auroc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(bool)
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    unique_scores, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    del unique_scores
    for group in np.flatnonzero(counts > 1):
        idx = np.flatnonzero(inverse == group)
        ranks[idx] = ranks[idx].mean()
    rank_sum_pos = ranks[labels].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def top_mask(scores: np.ndarray, q: float) -> np.ndarray:
    n_top = max(1, int(math.ceil(len(scores) * q)))
    idx = np.argpartition(scores, -n_top)[-n_top:]
    mask = np.zeros(len(scores), dtype=bool)
    mask[idx] = True
    return mask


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
    selected: List[np.ndarray] = []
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


def mask_from_cuts(metrics: Dict[str, np.ndarray], cuts: Dict[str, Any]) -> np.ndarray:
    mask = np.ones_like(metrics["f_aux"], dtype=bool)
    for field in ("f_aux", "q_aux", "n_pulses", "n_aux", "n_non_aux", "total_charge",
                  "zenith", "cos_zenith", "abs_cos_zenith", "azimuth", "delta_psi"):
        if field not in metrics:
            continue
        values = metrics[field]
        if f"{field}_min" in cuts:
            mask &= values > float(cuts[f"{field}_min"])
        if f"{field}_max" in cuts:
            mask &= values < float(cuts[f"{field}_max"])
    return mask


def concept_masks(metrics: Dict[str, np.ndarray], concept: Dict[str, Any]) -> Tuple[str, str, np.ndarray, np.ndarray]:
    """Return positive/negative labels and masks.

    Configs may use `clean_f_aux_max` and `noisy_f_aux_min`, or the
    positive/negative form:

        concept:
          positive: {name: ..., f_aux_min: ...}
          negative: {name: ..., f_aux_max: ...}
    """
    if "positive" in concept and "negative" in concept:
        positive_cfg = concept["positive"]
        negative_cfg = concept["negative"]
        positive_name = str(positive_cfg.get("name", "positive"))
        negative_name = str(negative_cfg.get("name", "negative"))
        return (
            positive_name,
            negative_name,
            mask_from_cuts(metrics, positive_cfg),
            mask_from_cuts(metrics, negative_cfg),
        )

    positive_name = "noisy"
    negative_name = "clean"
    positive = metrics["f_aux"] > float(concept["noisy_f_aux_min"])
    negative = metrics["f_aux"] < float(concept["clean_f_aux_max"])
    return positive_name, negative_name, positive, negative


def rank_latents(
    z: np.ndarray,
    metrics: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    concept = cfg["concept"]
    ranking = cfg["ranking"]
    controls_cfg = cfg.get("controls", {})
    positive_name, negative_name, positive, negative = concept_masks(metrics, concept)
    binary = positive | negative
    labels = positive[binary]
    base_positive_rate = float(positive.mean())
    rows: List[Dict[str, Any]] = []

    quantiles = [float(q) for q in ranking.get("enrichment_quantiles", [0.01, 0.05, 0.10])]
    for latent in range(z.shape[1]):
        scores = z[:, latent]
        binary_scores = scores[binary]
        row: Dict[str, Any] = {
            "latent": latent,
            "positive_name": positive_name,
            "negative_name": negative_name,
            "n_events": len(scores),
            "n_positive": int(positive.sum()),
            "n_negative": int(negative.sum()),
            "base_positive_rate": base_positive_rate,
            "mean_positive": float(scores[positive].mean()) if positive.any() else float("nan"),
            "mean_negative": float(scores[negative].mean()) if negative.any() else float("nan"),
            "firing_rate": float((scores > 0).mean()),
            "strong_noisy_top1_rate": float(
                (metrics["f_aux"][top_mask(scores, 0.01)] > concept.get("strongly_noisy_f_aux_min", 0.80)).mean()
            ),
        }
        row["delta"] = row["mean_positive"] - row["mean_negative"]
        # Aliases kept for the broad auxiliary-vs-clean output names.
        row["n_noisy"] = row["n_positive"]
        row["n_clean"] = row["n_negative"]
        row["base_noisy_rate"] = row["base_positive_rate"]
        row["mean_noisy"] = row["mean_positive"]
        row["mean_clean"] = row["mean_negative"]
        row["auroc"] = auroc_from_scores(labels, binary_scores)
        for q in quantiles:
            m = top_mask(scores, q)
            rate = float(positive[m].mean())
            pct = int(q * 100)
            row[f"top{pct}_positive_rate"] = rate
            row[f"top{pct}_enrichment"] = rate / max(base_positive_rate, 1e-12)
            row[f"top{pct}_noisy_rate"] = row[f"top{pct}_positive_rate"]
        rows.append(row)

    controls: List[Dict[str, Any]] = []
    if controls_cfg.get("enabled", False):
        specs = controls_cfg.get("specs", {})
        bins = int(controls_cfg.get("quantile_bins", 8))
        min_per_class = int(controls_cfg.get("min_per_class_per_bin", 5))
        seed = int(controls_cfg.get("random_seed", 123))
        for name, fields in specs.items():
            idx_binary = matched_indices(labels, {k: v[binary] for k, v in metrics.items()},
                                         fields, bins, min_per_class, seed)
            for row in rows:
                latent = int(row["latent"])
                if len(idx_binary) == 0:
                    control_auroc = float("nan")
                    control_delta = float("nan")
                else:
                    s = z[binary, latent][idx_binary]
                    y = labels[idx_binary]
                    control_auroc = auroc_from_scores(y, s)
                    control_delta = float(s[y].mean() - s[~y].mean())
                controls.append({
                    "latent": latent,
                    "control": name,
                    "fields": ",".join(fields),
                    "n_matched": int(len(idx_binary)),
                    "auroc": control_auroc,
                    "delta": control_delta,
                })

        by_latent: Dict[int, List[Dict[str, Any]]] = {}
        for c in controls:
            by_latent.setdefault(int(c["latent"]), []).append(c)
        min_control_auroc = float(ranking.get("min_control_auroc", 0.65))
        for row in rows:
            vals = [c["auroc"] for c in by_latent.get(int(row["latent"]), []) if math.isfinite(c["auroc"])]
            row["min_control_auroc"] = min(vals) if vals else float("nan")
            row["survives_controls"] = bool(vals and min(vals) >= min_control_auroc)
    else:
        for row in rows:
            row["min_control_auroc"] = float("nan")
            row["survives_controls"] = False

    min_raw_auroc = float(ranking.get("min_raw_auroc", 0.75))
    min_top1_enrichment = float(ranking.get("min_top1_enrichment", 3.0))
    for row in rows:
        row["candidate_auxiliary_noise_feature"] = bool(
            row["auroc"] >= min_raw_auroc
            and row.get("top1_enrichment", 0.0) >= min_top1_enrichment
            and row["survives_controls"]
        )

    rows.sort(key=lambda r: (r["candidate_auxiliary_noise_feature"], r["auroc"], r["delta"]), reverse=True)
    return rows, controls


def top_event_rows(z: np.ndarray, metrics: Dict[str, np.ndarray], latent: int, n: int) -> List[Dict[str, Any]]:
    scores = z[:, latent]
    n = min(n, len(scores))
    order = np.argsort(scores)[::-1][:n]
    rows = []
    for rank, idx in enumerate(order, start=1):
        rows.append({
            "rank": rank,
            "event_idx": int(idx),
            "latent": latent,
            "activation": float(scores[idx]),
            "f_aux": float(metrics["f_aux"][idx]),
            "q_aux": float(metrics["q_aux"][idx]),
            "n_pulses": float(metrics["n_pulses"][idx]),
            "n_aux": float(metrics["n_aux"][idx]),
            "n_non_aux": float(metrics["n_non_aux"][idx]),
            "total_charge": float(metrics["total_charge"][idx]),
            "zenith": float(metrics["zenith"][idx]),
            "cos_zenith": float(metrics["cos_zenith"][idx]),
            "abs_cos_zenith": float(metrics["abs_cos_zenith"][idx]),
            "azimuth": float(metrics["azimuth"][idx]),
        })
    return rows


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def make_plots(out_dir: Path, z: np.ndarray, metrics: Dict[str, np.ndarray], rows: List[Dict[str, Any]],
               cfg: Dict[str, Any]) -> None:
    plots_cfg = cfg.get("plots", {})
    if not plots_cfg.get("enabled", True):
        return
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(exist_ok=True)
    n_latents = min(int(plots_cfg.get("top_latents", 8)), len(rows))
    top_q = float(plots_cfg.get("top_event_quantile", 0.01))

    for row in rows[:n_latents]:
        latent = int(row["latent"])
        scores = z[:, latent]
        top = top_mask(scores, top_q)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(metrics["f_aux"], bins=50, alpha=0.35, density=True, label="all")
        ax.hist(metrics["f_aux"][top], bins=50, alpha=0.65, density=True, label=f"top {top_q:g}")
        ax.set_xlabel("f_aux")
        ax.set_ylabel("density")
        ax.set_title(f"Latent {latent}: f_aux enrichment")
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_dir / f"latent_{latent}_f_aux_hist.png", dpi=160)
        plt.close(fig)

        _default_scatter = ["f_aux", "n_pulses", "total_charge", "zenith"]
        scatter_keys = plots_cfg.get("scatter_vars", _default_scatter)
        for key in scatter_keys:
            if key not in metrics:
                continue
            x = metrics[key]
            finite = np.isfinite(x) & np.isfinite(scores)
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.scatter(x[finite], scores[finite], s=3, alpha=0.2)
            ax.set_xlabel(key)
            ax.set_ylabel(f"z_{latent}")
            ax.set_title(f"Latent {latent}: activation vs {key}")
            fig.tight_layout()
            fig.savefig(plot_dir / f"latent_{latent}_vs_{key}.png", dpi=160)
            plt.close(fig)


def write_summary(out_dir: Path, rows: List[Dict[str, Any]], controls: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    top = rows[: int(cfg["ranking"].get("top_latents", 20))]
    candidates = [r for r in rows if r["candidate_auxiliary_noise_feature"]]
    positive_name = rows[0].get("positive_name", "positive") if rows else "positive"
    negative_name = rows[0].get("negative_name", "negative") if rows else "negative"
    concept_name = cfg.get("concept_name", "Auxiliary/Noise")
    lines = [
        f"# {concept_name} Concept Isolation",
        "",
        "Terminology: all hits here are candidate features, not validated features.",
        "",
        f"Events: {rows[0]['n_events'] if rows else 0}",
        f"Positive class ({positive_name}): {rows[0]['n_positive'] if rows else 0}",
        f"Negative class ({negative_name}): {rows[0]['n_negative'] if rows else 0}",
        f"Base positive rate: {rows[0]['base_positive_rate']:.3f}" if rows else "Base positive rate: n/a",
        f"Candidate features passing configured thresholds: {len(candidates)}",
        "",
        "## Top Latents",
        "",
        "| latent | AUROC | Delta | top1 enrich | top5 enrich | top10 enrich | firing | min control AUROC | survives |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---|",
    ]
    for r in top:
        lines.append(
            f"| {r['latent']} | {r['auroc']:.3f} | {r['delta']:.4g} | "
            f"{r.get('top1_enrichment', float('nan')):.2f} | "
            f"{r.get('top5_enrichment', float('nan')):.2f} | "
            f"{r.get('top10_enrichment', float('nan')):.2f} | "
            f"{r['firing_rate']:.3f} | {r['min_control_auroc']:.3f} | {r['survives_controls']} |"
        )
    lines += [
        "",
        "## Interpretation Stub",
        "",
        "- Check the plots and top-event tables before making any concept claim.",
        "- A feature is still only a candidate unless a later removal/intervention test shows a concept-specific effect.",
        "- If top latents fail matched controls, treat them as possible brightness/charge/direction confounds.",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sae-checkpoint", type=Path, default=None)
    parser.add_argument("--n-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--split", default=None,
                        help="Named event split (e.g. concept_dev/concept_test). "
                             "Overrides n_batches and confines events to its window.")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)
    if args.n_batches is not None:
        cfg.setdefault("activations", {})["n_batches"] = args.n_batches
    if args.batch_size is not None:
        cfg.setdefault("activations", {})["data_batch_size"] = args.batch_size
    if args.split is not None:
        cfg.setdefault("activations", {})["split"] = args.split
    if args.no_plots:
        cfg.setdefault("plots", {})["enabled"] = False
    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}")
    print(f"Output: {out_dir}")

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    layer = int(cfg["activations"].get("layer", sae_ckpt.get("layer", 8)))
    backbone = load_polarbert_model(
        checkpoint=Path(cfg["paths"]["checkpoint"]),
        config=cfg,
        device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    batch_size = int(cfg["activations"]["data_batch_size"])
    split_name = cfg["activations"].get("split")
    if split_name:
        win_start, win_end = resolve_split(split_name)
        n_batches = None  # exhaust the split window
        eff = effective_window_size(win_start, win_end, batch_size)
        print(f"Concept split {split_name!r} window [{win_start},{win_end}) (~{eff} events)")
    else:
        win_start, win_end = 0, None
        n_batches = int(cfg["activations"]["n_batches"])
    acts, metrics = collect_activations_and_aux_metrics(
        model=backbone,
        data_dir=Path(cfg["paths"]["data_dir"]),
        layer=layer,
        n_batches=n_batches,
        batch_size=batch_size,
        device=device,
        start=win_start,
        end=win_end,
    )
    z = encode_sae(sae, acts, mu, sigma, device, int(cfg["activations"]["data_batch_size"]))
    rows, controls = rank_latents(z, metrics, cfg)

    write_rows_csv(out_dir / "latent_rankings.csv", rows)
    write_csv(out_dir / "matched_controls.csv", controls)
    top_latents = rows[: int(cfg["ranking"].get("top_latents", 20))]
    for row in top_latents:
        latent = int(row["latent"])
        write_csv(out_dir / f"top_events_latent_{latent}.csv",
                  top_event_rows(z, metrics, latent, int(cfg["ranking"].get("top_events_per_latent", 50))))
    make_plots(out_dir, z, metrics, rows, cfg)
    write_summary(out_dir, rows, controls, cfg)

    metadata = {
        "cfg": cfg,
        "device": str(device),
        "sae_checkpoint": str(sae_path),
        "n_events": int(z.shape[0]),
        "n_latents": int(z.shape[1]),
        "outputs": [
            "latent_rankings.csv",
            "matched_controls.csv",
            "top_events_latent_<latent>.csv",
            "plots/",
            "summary.md",
        ],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    print(f"Wrote concept validation outputs to {out_dir}")
    print("Top candidate rows:")
    print(json.dumps(rows[:5], indent=2, default=str))


if __name__ == "__main__":
    main()
