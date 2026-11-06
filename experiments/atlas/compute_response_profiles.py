#!/usr/bin/env python
"""Auxiliary-fraction and charge response profiles for SAE latents.

Bins events by f_aux and by total charge Q_tot, computes per-bin activation
statistics and response-pattern scores (clean-threshold, aux-monotonic,
intermediate-regime, charge-stable), and writes plots and a summary. Supports
the response-profile analysis of the atlas (Sec. 3.1, Appendix B.4); no binary
concept association is performed.
Inputs: config YAML, checkpoint, and cached or freshly collected activations.
Outputs: per_bin_stats.csv, response_scores.csv, table CSVs, plots,
summary.md, and metadata.json.
"""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path


import numpy as np
import torch

from experiments.atlas.validate_readouts import (
    collect_activations_and_aux_metrics,
    encode_sae,
    load_sae,
    resolve_device,
    resolve_output_dir,
)
from nu_foundation_model_sae.cache import find_compatible_cache, load_split_cache
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.concept_validation.response_profile import run_response_profile
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


# ── Formatting helpers ───────────────────────────────────────────────────────


def _fmt(v, digits=4) -> str:
    if isinstance(v, float) and math.isfinite(v):
        return f"{v:.{digits}f}"
    return "nan"


def _bin_label(center: float, var_cfg: dict) -> str:
    t = var_cfg.get("transform")
    raw = float(np.expm1(center)) if t == "log1p" else center
    return f"{raw:.3g}"


def _bin_labels(centers: np.ndarray, var_cfg: dict) -> list[str]:
    return [_bin_label(c, var_cfg) for c in centers]


# ── CSV helpers ──────────────────────────────────────────────────────────────


def _flatten_per_bin_stats(result: dict) -> list[dict]:
    rows = []
    for var_name, prof in result["profiles"].items():
        info = result["bin_info"][var_name]
        centers = info["centers"]
        n_bins = info["n_bins"]
        n_events_arr = prof["n_events"]
        mean_arr = prof["mean_act"]       # (n_bins, D)
        std_arr  = prof["std_act"]
        fr_arr   = prof["firing_rate"]
        mpa_arr  = prof["mean_pos_act"]
        for b in range(n_bins):
            n = int(n_events_arr[b])
            for l in range(mean_arr.shape[1]):
                rows.append({
                    "variable":              var_name,
                    "bin_idx":               b,
                    "bin_center_transformed": float(centers[b]),
                    "bin_center_raw":         _bin_label(centers[b], info["cfg"]),
                    "n_events":              n,
                    "latent":                l,
                    "mean_activation":       float(mean_arr[b, l]),
                    "std_activation":        float(std_arr[b, l]),
                    "firing_rate":           float(fr_arr[b, l]),
                    "mean_positive_activation": float(mpa_arr[b, l]),
                })
    return rows


# ── Plot helpers ─────────────────────────────────────────────────────────────


def _plot_1d_pair(out_path: Path, latent_id: int, var_name: str,
                  centers: np.ndarray, var_cfg: dict,
                  mean_act: np.ndarray, firing_rate: np.ndarray,
                  n_events: np.ndarray):
    return None

def _plot_2d_heatmap(out_path: Path, latent_id: int,
                     x_var: str, y_var: str,
                     x_centers: np.ndarray, y_centers: np.ndarray,
                     x_cfg: dict, y_cfg: dict,
                     mean_act: np.ndarray, firing_rate: np.ndarray):
    return None

def _write_latent_profile(
    out_path: Path,
    latent_id: int,
    score_row: dict,
    result: dict,
    local_idx: int,
) -> None:
    label = score_row["pattern_label"]
    bin_info   = result["bin_info"]
    hi_profs   = result["hi_profiles"]

    lines = [
        f"# Latent {latent_id}: Auxiliary/Charge Response Profile",
        "",
        f"**Pattern label**: {label}",
        "",
        "## Pattern Scores",
        "",
        "| score | value |",
        "|---|---:|",
        f"| clean_threshold_score | {_fmt(score_row['clean_threshold_score'])} |",
        f"| aux_monotonic_score (f_aux Spearman) | {_fmt(score_row['aux_monotonic_score'])} |",
        f"| q_aux_monotonic_score | {_fmt(score_row['q_aux_monotonic_score'])} |",
        f"| intermediate_peak_score | {_fmt(score_row['intermediate_peak_score'])} |",
        f"| charge_stability_score | {_fmt(score_row['charge_stability_score'])} |",
        "",
    ]

    for var_name, prof in hi_profs.items():
        info = bin_info[var_name]
        centers = info["centers"]
        n_bins  = info["n_bins"]
        header = f"## Response to {var_name}"
        raw_labels = _bin_labels(centers, info["cfg"])
        lines += [header, "", "| bin | center | n_events | mean_act | median_act | firing_rate | mean_pos_act |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for b in range(n_bins):
            n   = int(prof["n_events"][b])
            ma  = float(prof["mean_act"][b, local_idx])
            med = float(prof["median_act"][b, local_idx]) if "median_act" in prof else float("nan")
            frr = float(prof["firing_rate"][b, local_idx])
            mpa = float(prof["mean_pos_act"][b, local_idx])
            lines.append(
                f"| {b} | {raw_labels[b]} | {n} | {_fmt(ma)} | {_fmt(med)} | {_fmt(frr)} | {_fmt(mpa)} |"
            )
        lines.append("")

    # Qualitative interpretation for specific latents of the reference dictionary
    if latent_id == 508:
        cts = score_row["clean_threshold_score"]
        ams = score_row["aux_monotonic_score"]
        css = score_row["charge_stability_score"]
        lines += [
            "## Interpretation (Latent 508 Specific Questions)",
            "",
            f"1. **Hard threshold at f_aux ≈ 0?** "
            f"clean_threshold_score={_fmt(cts)}; "
            f"aux_monotonic_score={_fmt(ams)} — "
            + ("yes, sharply localized at f_aux=0." if cts > 0.3 and ams < -0.4
               else "moderate threshold effect." if cts > 0.1
               else "no clear threshold."),
            "",
            f"2. **Charge stability?** charge_stability_score={_fmt(css)} — "
            + ("active across most charge deciles." if css >= 0.6
               else "concentrated in specific charge deciles." if css < 0.3
               else "partially stable."),
            "",
            f"3. **Feature type?** Pattern label: {label}.",
            "",
            f"4. **Monotonic in f_aux/q_aux?** "
            f"f_aux Spearman={_fmt(ams)}, q_aux Spearman={_fmt(score_row['q_aux_monotonic_score'])} — "
            + ("strongly negative (clean-monotonic, not monotone in aux direction)."
               if ams < -0.5 else "moderate." if abs(ams) < 0.4 else "positive (aux-monotonic)."),
            "",
        ]
    elif latent_id == 152:
        cts = score_row["clean_threshold_score"]
        css = score_row["charge_stability_score"]
        lines += [
            "## Interpretation (Latent 152 Specific Questions)",
            "",
            f"5. **Low-charge clean-readout subtype?** "
            f"clean_threshold_score={_fmt(cts)}, charge_stability_score={_fmt(css)} — "
            + ("yes, low charge_stability suggests charge-dependent clean response."
               if cts > 0.1 and css < 0.4
               else "charge-stable clean response." if cts > 0.1 and css >= 0.6
               else "weak or absent clean response."),
            "",
        ]
    elif latent_id == 415:
        cts = score_row["clean_threshold_score"]
        ams = score_row["aux_monotonic_score"]
        css = score_row["charge_stability_score"]
        lines += [
            "## Interpretation (Latent 415 Specific Questions)",
            "",
            f"**Is it auxiliary-monotonic?** aux_monotonic_score={_fmt(ams)} — "
            + ("yes, activation increases with f_aux." if ams > 0.5
               else "no clear monotonic trend."),
            "",
            f"**Clean-threshold component?** clean_threshold_score={_fmt(cts)} — "
            + ("positive (also responds to clean events)." if cts > 0.1
               else "no clean-threshold component."),
            "",
            f"**Charge stability?** charge_stability_score={_fmt(css)}.",
            "",
        ]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


# ── Summary ──────────────────────────────────────────────────────────────────


def _write_summary(
    out_path: Path,
    result: dict,
    cfg: dict,
    top_k: int,
) -> None:
    scores = result["score_rows"]
    hi     = result["hi_valid"]
    charge_var = result["charge_var"]

    def topk(key: str, reverse: bool = True) -> list[dict]:
        return sorted(scores, key=lambda r: (math.isfinite(r[key]), r[key]),
                      reverse=reverse)[:top_k]

    by_cts  = topk("clean_threshold_score")
    by_ams  = topk("aux_monotonic_score")
    by_cms  = topk("aux_monotonic_score", reverse=False)  # most negative = clean-monotonic
    by_ips  = topk("intermediate_peak_score")
    by_css  = topk("charge_stability_score")
    by_chmi = topk("charge_monotonic_score")               # charge-increasing
    by_chmd = topk("charge_monotonic_score", reverse=False) # charge-decreasing
    by_chps = topk("charge_peak_score")                     # intermediate-charge-band

    # Pull score for highlighted latents
    by_latent = {r["latent"]: r for r in scores}

    def hi_row(lid: int) -> str:
        r = by_latent.get(lid, {})
        return (f"  latent {lid}: label={r.get('pattern_label','?')}, "
                f"cts={_fmt(r.get('clean_threshold_score', float('nan')))}, "
                f"ams={_fmt(r.get('aux_monotonic_score', float('nan')))}, "
                f"css={_fmt(r.get('charge_stability_score', float('nan')))}")

    # Count pattern labels
    from collections import Counter
    label_counts = Counter(r["pattern_label"] for r in scores)

    lines = [
        f"# Auxiliary/Charge Response Profile: {cfg.get('experiment_name', '')}",
        "",
        f"Total latents: {len(scores)}",
        f"Highlighted latents: {hi}",
        f"Charge reference variable: {charge_var}",
        "",
        "## Pattern Label Distribution",
        "",
        "| label | count |",
        "|---|---:|",
    ]
    for lbl, cnt in label_counts.most_common():
        lines.append(f"| {lbl} | {cnt} |")

    lines += ["", "## Highlighted Latent Profiles", ""]
    for lid in hi:
        lines.append(hi_row(lid))
    lines.append("")

    def table_rows(latents: list[dict], score_key: str) -> list[str]:
        out = ["| latent | score | cts | ams | css | pattern |",
               "|---:|---:|---:|---:|---:|---|"]
        for r in latents:
            out.append(
                f"| {r['latent']} | {_fmt(r[score_key])} | "
                f"{_fmt(r['clean_threshold_score'])} | {_fmt(r['aux_monotonic_score'])} | "
                f"{_fmt(r['charge_stability_score'])} | {r['pattern_label']} |"
            )
        return out

    lines += [
        f"## Top-{top_k} Clean-Threshold Features (by clean_threshold_score)",
        "",
        *table_rows(by_cts, "clean_threshold_score"),
        "",
        f"## Top-{top_k} Auxiliary-Monotonic Features (by aux_monotonic_score)",
        "",
        *table_rows(by_ams, "aux_monotonic_score"),
        "",
        f"## Top-{top_k} Clean-Monotonic Features (lowest aux_monotonic_score)",
        "",
        *table_rows(by_cms, "aux_monotonic_score"),
        "",
        f"## Top-{top_k} Intermediate-Regime Features (by intermediate_peak_score)",
        "",
        *table_rows(by_ips, "intermediate_peak_score"),
        "",
        f"## Top-{top_k} Charge-Stable Clean Features (by charge_stability_score)",
        "",
        *table_rows(by_css, "charge_stability_score"),
        "",
        f"## Top-{top_k} Charge/Energy-Increasing Features (by charge_monotonic_score)",
        "",
        "Fire more strongly at high total_charge (high-energy events). Charge bins are "
        "log-width over ~2.5 decades; score is Spearman(charge bin center, mean activation).",
        "",
        *table_rows(by_chmi, "charge_monotonic_score"),
        "",
        f"## Top-{top_k} Charge/Energy-Decreasing Features (lowest charge_monotonic_score)",
        "",
        *table_rows(by_chmd, "charge_monotonic_score"),
        "",
        f"## Top-{top_k} Intermediate-Charge-Band Features (by charge_peak_score)",
        "",
        "Activation peaks at an intermediate charge level rather than at the extremes — "
        "candidate charge-band-specific features.",
        "",
        *table_rows(by_chps, "charge_peak_score"),
        "",
        "## Summary Answers",
        "",
    ]

    # Auto-summarize the highlighted latents (first two) and landscape counts.
    h0 = hi[0] if len(hi) > 0 else None
    h1 = hi[1] if len(hi) > 1 else None
    r0 = by_latent.get(h0, {}) if h0 is not None else {}
    r1 = by_latent.get(h1, {}) if h1 is not None else {}

    def _shape(lid, r):
        if lid is None:
            return "no highlighted latent"
        return (f"latent {lid}: {r.get('pattern_label','?')} "
                f"(cts={_fmt(r.get('clean_threshold_score', float('nan')))}, "
                f"ams={_fmt(r.get('aux_monotonic_score', float('nan')))}, "
                f"css={_fmt(r.get('charge_stability_score', float('nan')))}, "
                f"charge_monotonic={_fmt(r.get('charge_monotonic_score', float('nan')))})")

    n_clean_thresh = sum(1 for r in scores if r["pattern_label"].startswith("response-profiled clean"))
    n_aux_mono     = sum(1 for r in scores if "auxiliary-monotonic" in r["pattern_label"])
    n_ch_inc = sum(1 for r in scores if r.get("charge_monotonic_score", 0.0) >= 0.85)
    n_ch_dec = sum(1 for r in scores if r.get("charge_monotonic_score", 0.0) <= -0.85)
    lines += [
        "1. **Primary highlighted latent response shape**: " + _shape(h0, r0),
        "",
        "2. **Secondary highlighted latent response shape**: " + _shape(h1, r1),
        "",
        f"3. **Are clean-readout features localized only at f_aux ≈ 0?** "
        f"{n_clean_thresh} latents classified as clean-threshold or clean-stable. "
        "Inspect the per-bin stats table for whether activation drops sharply after f_aux=0.1.",
        "",
        f"4. **True auxiliary-positive features?** "
        f"{n_aux_mono} latents classified as auxiliary-monotonic — activation increases with f_aux.",
        "",
        "5. **Stability across charge regimes?** See top charge-stable features table above. "
        "charge_stability_score = fraction of charge bins where the latent is in the "
        f"top-{top_k} clean-threshold latents.",
        "",
        f"5b. **Charge/energy response axis?** {n_ch_inc} latents are charge-increasing "
        f"(charge_monotonic ≥ +0.85, fire more at high charge), {n_ch_dec} are "
        "charge-decreasing (≤ −0.85). Charge bins are log-width over ~2.5 decades. "
        "See the charge-increasing/decreasing/intermediate tables above.",
        "",
        "6. **Candidates for matched-control validation?** "
        "Top clean-threshold features with high charge_stability_score are the strongest candidates. "
        "Auxiliary-monotonic features may represent auxiliary-processing circuits. "
        "See tables above and tables/ subdirectory.",
        "",
        "## Interpretation Rules",
        "",
        "- These are *response-profiled* labels, not validated features.",
        "- Do not call any feature validated from profiling alone.",
        "- Use this as a map of the SAE latent landscape for targeted follow-up.",
    ]
    out_path.write_text("\n".join(lines) + "\n")


# ── Main ─────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sae-checkpoint", type=Path, default=None)
    parser.add_argument("--n-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--split", default=None,
                        help="Named event split (e.g. concept_dev/concept_test).")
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

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device  = resolve_device(cfg.get("device", "auto"))
    seed    = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}")
    print(f"Output: {out_dir}")

    batch_size = int(cfg["activations"]["data_batch_size"])
    data_dir   = Path(cfg["paths"]["data_dir"])
    checkpoint = Path(cfg["paths"]["checkpoint"])
    sae_path   = Path(cfg["paths"]["sae_checkpoint"])

    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    layer = int(cfg["activations"].get("layer", sae_ckpt.get("layer", 8)))

    split_name = cfg["activations"].get("split")
    if split_name:
        win_start, win_end = resolve_split(split_name)
        n_batches = None
        print(f"Profile split {split_name!r} window [{win_start},{win_end}) "
              f"(~{effective_window_size(win_start, win_end, batch_size)} events)")
    else:
        win_start, win_end = 0, None
        n_batches = int(cfg["activations"]["n_batches"])

    # Use pre-materialized activation cache when available (avoids re-running backbone).
    use_cache = cfg.get("activations", {}).get("use_cache", False)
    cache_root = (cfg.get("activations", {}).get("cache_root")
                  or cfg.get("paths", {}).get("cache_root"))
    acts = None
    metrics = None

    if use_cache and cache_root and split_name:
        cache_file = find_compatible_cache(
            Path(cache_root), data_dir, split_name, [layer], batch_size
        )
        if cache_file is not None:
            print(f"Loading activations from cache: {cache_file}")
            acts_by_layer, _, _, _, aux_metrics, _ = load_split_cache(cache_file, [layer], batch_size, data_dir)
            raw = acts_by_layer[layer]
            acts = raw if isinstance(raw, torch.Tensor) else torch.from_numpy(np.array(raw))
            metrics = {k: np.asarray(v) for k, v in aux_metrics.items()}
        else:
            print("No compatible cache found; falling back to backbone collection.")

    if acts is None:
        backbone = load_polarbert_model(
            checkpoint=checkpoint,
            config=cfg,
            device=device,
            checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
        )
        print("Collecting activations and aux metrics...")
        acts, metrics = collect_activations_and_aux_metrics(
            model=backbone,
            data_dir=data_dir,
            layer=layer,
            n_batches=n_batches,
            batch_size=batch_size,
            device=device,
            start=win_start,
            end=win_end,
        )

    z = encode_sae(sae, acts, mu, sigma, device, batch_size)
    print(f"z shape: {z.shape}")

    print("Running response profile...")
    result = run_response_profile(z, metrics, cfg)

    top_k = int(cfg.get("rank_latents", {}).get("top_k", 20))
    plots_dir     = out_dir / "plots"
    tables_dir    = out_dir / "tables"
    hi_dir        = out_dir / "highlighted_latents"
    plots_dir.mkdir(exist_ok=True)
    tables_dir.mkdir(exist_ok=True)
    hi_dir.mkdir(exist_ok=True)

    # ── per_bin_stats.csv ──────────────────────────────────────────────────
    print("Writing per_bin_stats.csv...")
    write_csv(out_dir / "per_bin_stats.csv", _flatten_per_bin_stats(result))

    # ── response_scores.csv ───────────────────────────────────────────────
    write_csv(out_dir / "response_scores.csv", result["score_rows"])

    # ── table CSVs ────────────────────────────────────────────────────────
    scores = result["score_rows"]

    def top_table(key: str, reverse: bool = True, n: int = top_k) -> list[dict]:
        return sorted(scores, key=lambda r: (math.isfinite(r[key]), r[key]),
                      reverse=reverse)[:n]

    write_csv(tables_dir / "top_clean_threshold_features.csv",
              top_table("clean_threshold_score"))
    write_csv(tables_dir / "top_aux_monotonic_features.csv",
              top_table("aux_monotonic_score"))
    write_csv(tables_dir / "top_clean_monotonic_features.csv",
              top_table("aux_monotonic_score", reverse=False))
    write_csv(tables_dir / "top_intermediate_features.csv",
              top_table("intermediate_peak_score"))
    write_csv(tables_dir / "top_charge_stable_clean_features.csv",
              top_table("charge_stability_score"))
    write_csv(tables_dir / "top_charge_increasing_features.csv",
              top_table("charge_monotonic_score"))
    write_csv(tables_dir / "top_charge_decreasing_features.csv",
              top_table("charge_monotonic_score", reverse=False))
    write_csv(tables_dir / "top_intermediate_charge_features.csv",
              top_table("charge_peak_score"))

    if result["rank_stability"]:
        write_csv(tables_dir / "rank_stability_per_charge_bin.csv",
                  result["rank_stability"])

    # ── plots for highlighted latents ─────────────────────────────────────
    bin_info   = result["bin_info"]
    hi_profs   = result["hi_profiles"]
    hi_valid   = result["hi_valid"]
    by_latent  = {r["latent"]: r for r in scores}

    print(f"Generating plots for highlighted latents: {hi_valid}")
    for local_i, latent_id in enumerate(hi_valid):
        for var_name, prof in hi_profs.items():
            info = bin_info[var_name]
            mean_v = prof["mean_act"][:, local_i]
            fr_v   = prof["firing_rate"][:, local_i]
            n_v    = prof["n_events"]
            _plot_1d_pair(
                plots_dir / f"latent_{latent_id}_{var_name}_response.png",
                latent_id, var_name,
                info["centers"], info["cfg"],
                mean_v, fr_v, n_v,
            )

        # 2-D heatmaps
        for td in result["two_d"]:
            if latent_id not in td["latent_ids"]:
                continue
            ti = td["latent_ids"].index(latent_id)
            xn, yn = td["x_var"], td["y_var"]
            _plot_2d_heatmap(
                plots_dir / f"latent_{latent_id}_{xn}_{yn}_heatmap.png",
                latent_id, xn, yn,
                td["x_centers"], td["y_centers"],
                td["x_cfg"], td["y_cfg"],
                td["mean_act"][ti],
                td["firing_rate"][ti],
            )

        # Per-latent markdown profile
        _write_latent_profile(
            hi_dir / f"latent_{latent_id}_profile.md",
            latent_id,
            by_latent.get(latent_id, {}),
            result,
            local_i,
        )

    # ── summary.md ────────────────────────────────────────────────────────
    print("Writing summary.md...")
    _write_summary(out_dir / "summary.md", result, cfg, top_k)

    # ── metadata.json ─────────────────────────────────────────────────────
    write_json(out_dir / "metadata.json", {
        "cfg":          cfg,
        "device":       str(device),
        "sae_checkpoint": str(sae_path),
        "z_shape":      list(z.shape),
        "highlighted_latents": hi_valid,
    })
    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
