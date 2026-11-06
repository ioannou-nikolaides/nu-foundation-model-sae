#!/usr/bin/env python
"""Error read-out search: does the SAE dictionary contain a latent that
predicts the frozen direction head's own per-event angular error (Delta_psi)?

Supports the uncertainty-head analysis (Sec. 4.3). Delta_psi is a model
output (opening angle between the prediction and the truth), not a physics
label. A latent found here is an error read-out, not a represented concept in
the auxiliary-fraction sense used elsewhere.

Additionally computes a zenith (cos theta_z) response profile, the one axis of
the regression target not covered by the auxiliary/charge response profiles.

Inputs: a config (checkpoint, data, SAE checkpoint, PCA model), a zenith
profile config, and optionally a causal config. Outputs: CSV/JSON files for
ranking, matched-control validation, baselines, and (conditionally) removal
tests, written to the configured output directory.

Thin orchestration over existing primitives: `rank_latents` (candidate
ranking), `validate_feature_arrays` + `matched_control_rows` (held-out
validation with a custom three-scheme control set), `compute_bins`/
`profile_1d`/`_spearman` (response-profile primitives, reused generically for
Delta_psi and zenith rather than the f_aux-specific `compute_response_scores`),
`ablate_latent` + `select_control_latents` (conditional removal step), and the
density-based control-pool exclusion shared with the family-level removal and
writing analyses.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiments.atlas.validate_readouts import (
    auroc_from_scores,
    encode_sae,
    load_sae,
    matched_indices,
    rank_latents,
    resolve_device,
)
from experiments.direction_head.removal_writing_dose import density_exclusion_set
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays
from nu_foundation_model_sae.concept_validation.interventions import ablate_latent, select_control_latents
from nu_foundation_model_sae.concept_validation.matching import matched_control_rows
from nu_foundation_model_sae.concept_validation.pca_baseline import PCAModel, load_pca_model
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.concept_validation.response_profile import (
    _spearman,
    bin_centers,
    compute_bins,
    profile_1d,
)
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import (
    angular_error_deg,
    build_directional_head,
    collect_fidelity_set,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split

# Paper values used as reproduction checks: z_bc (latent 640) clean-vs-auxiliary-dominated discovery AUROC and
# the mean baseline angular error of the direction head on causal_test.
PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC = 0.913
PUBLISHED_640_TOLERANCE = 0.01
PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG = 58.446  # mean baseline error on the full causal_test window
BASELINE_TOLERANCE_DEG = 1.0


# ---------------------------------------------------------------------------
# Collection
# ---------------------------------------------------------------------------

def _collect_fidelity_aux_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor) -> dict[str, np.ndarray]:
    """Compute f_aux, q_aux, n_pulses, total_charge, etc. with y=None.

    This leaves zenith/azimuth/cos_zenith/abs_cos_zenith as NaN placeholders
    (see `batch_auxiliary_metrics`). This script needs real zenith values
    (control schemes, zenith profile, zenith baseline), so callers must
    overwrite those four fields via `_fill_direction_metrics`."""
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], 512):
        xb = fid_x[start:start + 512].cpu().numpy()
        lb = fid_l[start:start + 512].cpu().numpy()
        for key, value in batch_auxiliary_metrics(xb, lb, y=None).items():
            parts.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


def _fill_direction_metrics(metrics: dict[str, np.ndarray], fid_truths: torch.Tensor) -> None:
    """Recover zenith/azimuth/cos_zenith/abs_cos_zenith (in place) from the
    truth unit vectors. `fid_truths` is built as
    ``[sin(zen)cos(az), sin(zen)sin(az), cos(zen)]`` (fidelity.py), so this
    is an exact inverse."""
    t = fid_truths.cpu().numpy().astype(np.float64)
    cos_zenith = np.clip(t[:, 2], -1.0, 1.0)
    zenith = np.arccos(cos_zenith)
    azimuth = np.arctan2(t[:, 1], t[:, 0]) % (2.0 * np.pi)
    metrics["zenith"] = zenith.astype(np.float32)
    metrics["azimuth"] = azimuth.astype(np.float32)
    metrics["cos_zenith"] = cos_zenith.astype(np.float32)
    metrics["abs_cos_zenith"] = np.abs(cos_zenith).astype(np.float32)


@torch.no_grad()
def collect_fid_cls(backbone: torch.nn.Module, fid_x: torch.Tensor, fid_l: torch.Tensor, layer: int, device: torch.device, batch_size: int) -> torch.Tensor:
    """Raw (pre-SAE) CLS activation for exactly the fidelity-set events."""
    acts: list[torch.Tensor] = []
    for start in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[start:start + batch_size].to(device)
        lb = fid_l[start:start + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            cls_stack = cache.residual_stack(token_idx=0).cpu()
        acts.append(cls_stack[layer])
    return torch.cat(acts, dim=0).float()


def collect_split(cfg: dict[str, Any], backbone, head, sae, mu, sigma, layer: int, split: str, batch_size: int, device: torch.device) -> dict[str, Any]:
    start, end = resolve_split(split)
    n_events = effective_window_size(start, end, batch_size)
    print(f"Collecting {split} [{start},{end}) (~{n_events} events)...")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(head, Path(cfg["paths"]["data_dir"]), n_events, batch_size, device, start=start, end=end)
    delta_psi = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()
    metrics = _collect_fidelity_aux_metrics(fid_x, fid_l)
    _fill_direction_metrics(metrics, fid_truths)
    metrics["delta_psi"] = delta_psi
    cls_raw = collect_fid_cls(backbone, fid_x, fid_l, layer, device, batch_size)
    z = encode_sae(sae, cls_raw, mu, sigma, device, batch_size)
    return {
        "fid_x": fid_x, "fid_l": fid_l, "fid_truths": fid_truths, "fid_base": fid_base,
        "delta_psi": delta_psi, "metrics": metrics, "cls_raw": cls_raw.numpy(), "z": z,
        "n_events": int(fid_x.shape[0]),
    }


def print_delta_psi_distribution(name: str, delta_psi: np.ndarray) -> dict[str, float]:
    stats = {
        "split": name, "n": int(delta_psi.size),
        "mean": float(np.mean(delta_psi)), "median": float(np.median(delta_psi)),
        "p25": float(np.percentile(delta_psi, 25)), "p75": float(np.percentile(delta_psi, 75)),
    }
    print(f"  {name}: n={stats['n']} mean={stats['mean']:.3f} median={stats['median']:.3f} P25={stats['p25']:.3f} P75={stats['p75']:.3f}")
    return stats


# ---------------------------------------------------------------------------
# Monotonicity / band profile (generic, reused for Delta_psi and cos_zenith)
# ---------------------------------------------------------------------------

def profile_scores(z: np.ndarray, values: np.ndarray, var_cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Monotonicity (Spearman bin-center vs mean-activation) and a mid-vs-edge
    "band/peak" score, generalizing the response-profile computation to an
    arbitrary profiled variable (the response-profile module hardcodes
    f_aux/q_aux/charge)."""
    codes, edges = compute_bins(var_cfg, values)
    n_bins = len(edges) - 1
    prof = profile_1d(z, codes, n_bins)
    centers = bin_centers(edges)
    mono = np.array([_spearman(centers, prof["mean_act"][:, j]) for j in range(z.shape[1])])
    if n_bins >= 5:
        mid = prof["mean_act"][2:n_bins - 2]
        edge_rows = np.stack([prof["mean_act"][0], prof["mean_act"][-1]])
        band = np.nanmax(mid, axis=0) - np.nanmax(edge_rows, axis=0)
    else:
        band = np.zeros(z.shape[1])
    return mono, band, {"centers": centers, "mean_act": prof["mean_act"], "n_events": prof["n_events"]}


# ---------------------------------------------------------------------------
# Linear-probe baselines (logistic probes and PCA baseline)
# ---------------------------------------------------------------------------

def logistic_auroc(x_dev: np.ndarray, y_dev: np.ndarray, x_test: np.ndarray, y_test: np.ndarray, seed: int = 123) -> dict[str, float]:
    scaler = StandardScaler().fit(x_dev)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(scaler.transform(x_dev), y_dev)
    p_dev = clf.predict_proba(scaler.transform(x_dev))[:, 1]
    p_test = clf.predict_proba(scaler.transform(x_test))[:, 1]
    return {
        "n_features": int(x_dev.shape[1]), "n_dev": int(x_dev.shape[0]), "n_test": int(x_test.shape[0]),
        "dev_auroc": float(roc_auc_score(y_dev, p_dev)), "test_auroc": float(roc_auc_score(y_test, p_test)),
    }


def pca_best_component_auroc(model: PCAModel, cls_dev: np.ndarray, cls_test: np.ndarray, pos_dev: np.ndarray, neg_dev: np.ndarray, pos_test: np.ndarray, neg_test: np.ndarray) -> dict[str, Any]:
    x_norm_dev = model.normalize(cls_dev.astype(np.float64))
    x_norm_test = model.normalize(cls_test.astype(np.float64))
    scores_dev = model.score(x_norm_dev)
    scores_test = model.score(x_norm_test)
    binary_dev = pos_dev | neg_dev
    labels_dev = pos_dev[binary_dev]
    pos_mean = scores_dev[pos_dev].mean(axis=0)
    neg_mean = scores_dev[neg_dev].mean(axis=0)
    signs = np.where(pos_mean >= neg_mean, 1.0, -1.0)
    scores_dev_signed = scores_dev * signs[None, :]
    scores_test_signed = scores_test * signs[None, :]
    dev_aurocs = np.array([auroc_from_scores(labels_dev, scores_dev_signed[binary_dev, j]) for j in range(scores_dev.shape[1])])
    best = int(np.nanargmax(dev_aurocs))
    binary_test = pos_test | neg_test
    labels_test = pos_test[binary_test]
    test_auroc = auroc_from_scores(labels_test, scores_test_signed[binary_test, best])
    return {"component": best, "sign": float(signs[best]), "dev_auroc": float(dev_aurocs[best]), "test_auroc": float(test_auroc)}


# ---------------------------------------------------------------------------
# Removal test (conditional)
# ---------------------------------------------------------------------------

def _z_score(target: float, controls: list[float]) -> float:
    arr = np.asarray(controls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    std = float(arr.std(ddof=0))
    if std <= 0:
        return float("inf") if target > float(arr.mean()) else float("nan")
    return (target - float(arr.mean())) / std


def causal_zero_latent(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal, latent: int, pos_cuts, neg_cuts, pos_name: str, neg_name: str, excluded_controls: set[int], n_controls: int, device, batch_size, out_path: Path) -> dict[str, Any]:
    masks = {pos_name: mask_from_cuts(fid_aux, pos_cuts), neg_name: mask_from_cuts(fid_aux, neg_cuts), "all_events": np.ones(fid_x.shape[0], dtype=bool)}
    baseline_err = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()

    def rows_for(delta, shift, kind, lat):
        out = []
        for subset, mask in masks.items():
            vals = delta[mask]
            out.append({"ablated_latent": int(lat), "ablation_type": kind, "subset": subset, "n_events": int(mask.sum()),
                        "mean_baseline_ang_err": float(np.mean(baseline_err[mask])) if mask.any() else float("nan"),
                        "mean_delta_ang_err": float(np.mean(vals)) if vals.size else float("nan"),
                        "mean_prediction_shift": float(np.mean(shift[mask])) if mask.any() else float("nan")})
        return out

    rows: list[dict[str, Any]] = []
    delta_t, shift_t = ablate_latent(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, latent, "zero", device, batch_size)
    rows.extend(rows_for(delta_t, shift_t, "target", latent))

    control_ids = select_control_latents(z_causal, latent, n_controls, "matched_firing_rate", exclude=sorted(excluded_controls))
    ctrl_pos, ctrl_diff = [], []
    for cid in control_ids:
        delta_c, shift_c = ablate_latent(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, int(cid), "zero", device, batch_size)
        rows.extend(rows_for(delta_c, shift_c, "control", cid))
        pos_v = float(np.mean(delta_c[masks[pos_name]]))
        neg_v = float(np.mean(delta_c[masks[neg_name]]))
        ctrl_pos.append(pos_v)
        ctrl_diff.append(pos_v - neg_v)

    target_pos = float(np.mean(delta_t[masks[pos_name]]))
    target_neg = float(np.mean(delta_t[masks[neg_name]]))
    target_diff = target_pos - target_neg
    z_pos = _z_score(target_pos, ctrl_pos)
    z_diff = _z_score(target_diff, ctrl_diff)
    concept_causal = bool(target_pos >= 0.05 and z_pos >= 2.0 and target_diff > 0 and z_diff >= 2.0)
    verdict = "concept-causal" if concept_causal else ("anti-selective-or-null" if (target_diff <= 0 or target_pos < target_neg) else "null")
    summary = {"ablated_latent": int(latent), "target_delta_positive": target_pos, "target_delta_negative": target_neg,
               "target_selectivity_delta": target_diff, "z_positive_vs_controls": z_pos, "z_selectivity_vs_controls": z_diff,
               "status": verdict, "concept_causal": concept_causal, "control_latents": " ".join(map(str, control_ids))}
    rows.append({"ablated_latent": int(latent), "ablation_type": "summary", "subset": "summary", **{k: v for k, v in summary.items() if k not in ("ablated_latent",)}})
    write_csv(out_path, rows)
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--zenith-config", type=Path, required=True)
    parser.add_argument("--causal-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-lineage-sanity", action="store_true",
                        help="Skip the seed-1-specific latent-640 AUROC check so this "
                             "code path can be reused on other dictionary seeds. The "
                             "backbone baseline check is seed-independent and always runs.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    zcfg = load_config(args.zenith_config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    layer = int(cfg["activations"].get("layer", 8))
    seed = int(cfg["activations"].get("random_seed", 123))
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "isolation").mkdir(exist_ok=True)
    (out_dir / "validation").mkdir(exist_ok=True)
    (out_dir / "causal").mkdir(exist_ok=True)

    print(f"Device: {device}\nOutput: {out_dir}")
    np.random.seed(seed)
    torch.manual_seed(seed)

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found; this run requires the fine-tuned directional head.")

    # Collect all three splits (Delta_psi, auxiliary metrics, raw CLS, SAE z).
    splits: dict[str, dict[str, Any]] = {}
    for split in ("concept_dev", "concept_test", "causal_test"):
        np.random.seed(seed)
        splits[split] = collect_split(cfg, backbone, head, sae, mu, sigma, layer, split, batch_size, device)

    print("\n=== Delta_psi distribution per split ===")
    dist_rows = [print_delta_psi_distribution(s, splits[s]["delta_psi"]) for s in splits]
    write_csv(out_dir / "delta_psi_distribution.csv", dist_rows)

    # Check 1: reproduce the z_bc (latent 640) clean-vs-auxiliary-dominated AUROC through this code path.
    z_dev, metrics_dev = splits["concept_dev"]["z"], splits["concept_dev"]["metrics"]
    if args.skip_lineage_sanity:
        print("\n[check 1] SKIPPED (--skip-lineage-sanity): the latent-640 check is specific to the seed-1 reference dictionary; "
              "running on a different dictionary.")
    else:
        clean_mask = mask_from_cuts(metrics_dev, {"f_aux_max": 0.05, "q_aux_max": 0.05})
        auxiliary_dominated_mask = mask_from_cuts(metrics_dev, {"f_aux_min": 0.80, "q_aux_min": 0.80})
        binary = clean_mask | auxiliary_dominated_mask
        auroc_640 = auroc_from_scores(clean_mask[binary], z_dev[binary, 640])
        ok1 = abs(auroc_640 - PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC) <= PUBLISHED_640_TOLERANCE
        print(f"\n[check 1] 640 clean-vs-auxiliary-dominated dev AUROC: observed={auroc_640:.4f} paper={PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC:.3f} ok={ok1}")
        if not ok1:
            raise SystemExit("Check 1 failed: activations/normalization/AUROC path does not reproduce the reported latent-640 number.")

    # Check 2: causal_test Delta_psi mean matches the backbone baseline (~58.4 deg).
    causal_mean = float(np.mean(splits["causal_test"]["delta_psi"]))
    ok2 = abs(causal_mean - PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG) <= BASELINE_TOLERANCE_DEG
    print(f"[check 2] causal_test Delta_psi mean: observed={causal_mean:.3f} paper={PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG:.3f} ok={ok2}")
    if not ok2:
        raise SystemExit("Check 2 failed: causal_test baseline angular error does not match the backbone baseline; the head or data path differs.")

    # High-/low-error contrast: percentiles from concept_dev only.
    contrast_cfg = cfg["contrast"]
    p_hi = float(contrast_cfg.get("high_percentile", 75))
    p_lo = float(contrast_cfg.get("low_percentile", 25))
    p75 = float(np.percentile(splits["concept_dev"]["delta_psi"], p_hi))
    p25 = float(np.percentile(splits["concept_dev"]["delta_psi"], p_lo))
    print(f"\n=== High/low-error thresholds (concept_dev only): P{p_hi:.0f}={p75:.3f} deg, P{p_lo:.0f}={p25:.3f} deg ===")
    pos_cuts = {"delta_psi_min": p75}
    neg_cuts = {"delta_psi_max": p25}
    pos_name, neg_name = "high_error", "low_error"

    count_rows = []
    for split_name in ("concept_dev", "concept_test"):
        m = splits[split_name]["metrics"]
        pos_mask = mask_from_cuts(m, pos_cuts)
        neg_mask = mask_from_cuts(m, neg_cuts)
        count_rows.append({"split": split_name, "n_high_error": int(pos_mask.sum()), "n_low_error": int(neg_mask.sum()), "n_total": int(pos_mask.size)})
        print(f"  {split_name}: high_error(>P{p_hi:.0f})={int(pos_mask.sum())}, low_error(<P{p_lo:.0f})={int(neg_mask.sum())}")
    write_csv(out_dir / "c1_class_counts.csv", count_rows)

    # Check 3: delta_psi is never a matching field; percentiles come from concept_dev only.
    control_specs = {
        "required": ["n_pulses", "total_charge", "zenith"],
        "required_plus_aux": ["n_pulses", "total_charge", "zenith", "f_aux", "q_aux"],
        "required_plus_azimuth": ["n_pulses", "total_charge", "zenith", "azimuth"],
    }
    for name, fields in control_specs.items():
        assert "delta_psi" not in fields, f"Scheme {name!r} must not match on delta_psi (the target variable)."
    print("[check 3] delta_psi absent from all control schemes: OK. Percentiles computed from concept_dev only (see above).")

    # Candidate ranking on concept_dev.
    print("\n=== Candidate ranking (concept_dev) ===")
    iso_cfg = {
        "concept_name": "error_predictive",
        "concept": {"positive": {"name": pos_name, **pos_cuts}, "negative": {"name": neg_name, **neg_cuts}, "strongly_noisy_f_aux_min": 0.80},
        "ranking": {
            "top_latents": 20, "top_events_per_latent": 50, "enrichment_quantiles": [0.01, 0.05, 0.10],
            "min_raw_auroc": float(cfg["isolation"]["min_raw_auroc"]), "min_control_auroc": float(cfg["isolation"]["min_control_auroc"]),
            "min_top1_enrichment": float(cfg["isolation"].get("min_top1_enrichment", 3.0)),
        },
        "controls": {"enabled": True, "specs": control_specs, "quantile_bins": 8, "min_per_class_per_bin": 5, "random_seed": 123},
    }
    iso_rows, iso_controls = rank_latents(splits["concept_dev"]["z"], metrics_dev, iso_cfg)
    write_csv(out_dir / "isolation" / "latent_rankings.csv", iso_rows)
    write_csv(out_dir / "isolation" / "matched_controls.csv", iso_controls)
    for name in control_specs:
        n_pairs = next((int(c["n_matched"]) // 2 for c in iso_controls if c["control"] == name), 0)
        underpowered = " ** UNDERPOWERED (<100 pairs) **" if n_pairs < 100 else ""
        print(f"  scheme {name!r}: {n_pairs} matched pairs{underpowered}")

    top_candidates = [r for r in iso_rows if r.get("candidate_auxiliary_noise_feature")]
    print(f"  Candidates surviving the matched controls (dev AUROC>={cfg['isolation']['min_raw_auroc']}, min_ctrl>={cfg['isolation']['min_control_auroc']}): "
          f"{[int(r['latent']) for r in top_candidates]}")

    # Delta_psi decile profile.
    print("\n=== Delta_psi decile profile (concept_dev) ===")
    mono_p1, band_p1, _ = profile_scores(splits["concept_dev"]["z"], splits["concept_dev"]["delta_psi"], {"n_bins": 10, "binning": "quantile"})
    p1_rows = [{"latent": j, "delta_psi_monotonic_score": float(mono_p1[j]), "delta_psi_band_score": float(band_p1[j])} for j in range(mono_p1.size)]
    write_csv(out_dir / "profile_delta_psi_deciles.csv", p1_rows)
    order = np.argsort(-np.abs(np.nan_to_num(mono_p1)))
    top3_p1 = [int(j) for j in order[:3]]
    print(f"  Top-3 by |monotonicity|: {top3_p1} (scores: {[round(float(mono_p1[j]), 3) for j in top3_p1]})")

    # Zenith (cos theta_z) profile, discovery split only.
    print("\n=== Zenith profile (concept_dev) ===")
    zenith_var_cfg = zcfg["profile"]
    mono_p2, band_p2, _ = profile_scores(splits["concept_dev"]["z"], metrics_dev["cos_zenith"], zenith_var_cfg)
    p2_rows = [{"latent": j, "cos_zenith_monotonic_score": float(mono_p2[j]), "cos_zenith_band_score": float(band_p2[j])} for j in range(mono_p2.size)]
    write_csv(out_dir / "profile_zenith_bins.csv", p2_rows)
    mono_thr = float(zcfg.get("thresholds", {}).get("monotonic_abs", 0.85))
    band_thr = float(zcfg.get("thresholds", {}).get("band_score", 0.02))
    mono_flagged = [int(j) for j in np.flatnonzero(np.abs(np.nan_to_num(mono_p2)) >= mono_thr)]
    band_flagged = [int(j) for j in np.argsort(-band_p2)[:10] if band_p2[j] >= band_thr]
    print(f"  |monotonic|>={mono_thr}: {len(mono_flagged)} latents. Top monotonic-score latents: {mono_flagged[:10]}")
    print(f"  Horizon-localized (band_score>={band_thr}), top candidates: {band_flagged}")

    # Matched-control validation on concept_test.
    print("\n=== Matched-control validation (concept_test) ===")
    # Validate the configured named latents together with the ranking
    # candidates that survived the matched controls: the named latents are
    # always checked even if they do not rank highly, and the ranking step's
    # own candidates are never excluded.
    prespecified_watchlist = [int(x) for x in cfg["watchlist"]] + top3_p1
    watchlist = sorted(dict.fromkeys(prespecified_watchlist + [int(r["latent"]) for r in top_candidates]))
    print(f"  Validating {len(watchlist)} latents: prespecified named latents {sorted(dict.fromkeys(prespecified_watchlist))} "
          f"+ ranking candidates {[int(r['latent']) for r in top_candidates]}")
    z_test, metrics_test = splits["concept_test"]["z"], splits["concept_test"]["metrics"]
    pos_test = mask_from_cuts(metrics_test, pos_cuts)
    neg_test = mask_from_cuts(metrics_test, neg_cuts)
    quantiles = [0.01, 0.05, 0.10]
    validation_summaries: list[dict[str, Any]] = []
    candidate_latents: list[int] = []
    for latent in watchlist:
        latent_dir = out_dir / "validation" / f"latent_{latent}"
        vcfg = {
            "experiment_name": f"error_predictive_latent_{latent}", "latent_id": latent, "concept_name": "error_predictive",
            "positive_class": {"name": pos_name, "cuts": pos_cuts}, "negative_class": {"name": neg_name, "cuts": neg_cuts},
            "controls": {"match_on": control_specs["required"], "optional_match_on": [], "random_seed": 123, "quantile_bins": 8, "min_per_class_per_bin": 5},
            "artifact_checks": {"variables": ["f_aux", "q_aux", "n_pulses", "total_charge", "zenith", "azimuth", "delta_psi"], "prespecified_length_checks": [127], "n_pulses_bins": [[0, 32], [33, 64], [65, 96], [97, 127]]},
            "top_event_inspection": {"top_k": [50, 100]}, "bootstrap": {"enabled": True, "n_bootstrap": 1000, "random_seed": 123},
            "causal_ablation": {"enabled": False}, "thresholds": {"min_survival_auroc": float(cfg["isolation"]["min_control_auroc"])},
            "plots": {"enabled": False}, "paths": cfg["paths"],
        }
        result = validate_feature_arrays(z_test, metrics_test, vcfg, latent_dir, model_components=None)
        assoc = result["association"]
        custom_rows = matched_control_rows(z_test[:, latent], pos_test, neg_test, metrics_test, control_specs, bins=8, min_per_class=5, random_seed=123, min_auroc=float(cfg["isolation"]["min_control_auroc"]), quantiles=quantiles)
        write_csv(latent_dir / "matched_controls_custom.csv", custom_rows)
        evaluable = [r for r in custom_rows if int(r["n_matched_pairs"]) > 0]
        for r in evaluable:
            if int(r["n_matched_pairs"]) < 50:
                print(f"    latent {latent} scheme {r['scheme']!r}: only {r['n_matched_pairs']} pairs -- underpowered.")
        all_survive = bool(evaluable) and all(bool(r["survives"]) for r in evaluable)
        min_ctrl = min((float(r["auroc"]) for r in evaluable if np.isfinite(float(r["auroc"]))), default=float("nan"))
        summary = {
            "latent": latent, "dev_auroc": next((float(r["auroc"]) for r in iso_rows if int(r["latent"]) == latent), float("nan")),
            "test_auroc": float(assoc["auroc"]), "firing_rate": float(assoc["firing_rate"]),
            "min_control_auroc": min_ctrl, "n_evaluable_schemes": len(evaluable),
            "evaluable_schemes": ",".join(r["scheme"] for r in evaluable),
            "all_evaluable_schemes_survive": all_survive,
            "is_candidate": bool(all_survive and float(assoc["auroc"]) >= float(cfg["isolation"]["min_raw_auroc"])),
        }
        validation_summaries.append(summary)
        print(f"  latent {latent}: test AUROC={summary['test_auroc']:.3f}, min_ctrl={min_ctrl:.3f}, all_survive={all_survive}, candidate={summary['is_candidate']}")
        if summary["is_candidate"]:
            candidate_latents.append(latent)
    write_csv(out_dir / "watchlist_summary.csv", validation_summaries)

    # Linear-probe baselines.
    print("\n=== Baselines (fit concept_dev, AUROC on concept_test) ===")
    pos_dev, neg_dev = mask_from_cuts(metrics_dev, pos_cuts), mask_from_cuts(metrics_dev, neg_cuts)
    binary_dev, binary_test = pos_dev | neg_dev, pos_test | neg_test
    y_dev, y_test = pos_dev[binary_dev].astype(int), pos_test[binary_test].astype(int)

    b1 = logistic_auroc(splits["concept_dev"]["cls_raw"][binary_dev], y_dev, splits["concept_test"]["cls_raw"][binary_test], y_test)
    b2 = logistic_auroc(z_dev[binary_dev], y_dev, z_test[binary_test], y_test)
    confound_fields = ["n_pulses", "total_charge", "f_aux", "q_aux", "cos_zenith"]
    x_conf_dev = np.stack([metrics_dev[f][binary_dev] for f in confound_fields], axis=1)
    x_conf_test = np.stack([metrics_test[f][binary_test] for f in confound_fields], axis=1)
    b4 = logistic_auroc(x_conf_dev, y_dev, x_conf_test, y_test)

    pca_path = Path(cfg["paths"]["pca_model"])
    pca_model = load_pca_model(pca_path)
    b3 = pca_best_component_auroc(pca_model, splits["concept_dev"]["cls_raw"], splits["concept_test"]["cls_raw"], pos_dev, neg_dev, pos_test, neg_test)

    baseline_rows = [
        {"baseline": "B1_cls_256d_logistic", **b1},
        {"baseline": "B2_sae_1024d_logistic", **b2},
        {"baseline": "B3_pca_best_component", **b3},
        {"baseline": "B4_confounds_5d_logistic", **b4},
    ]
    write_csv(out_dir / "baselines.csv", baseline_rows)
    for row in baseline_rows:
        print(f"  {row['baseline']}: dev={row['dev_auroc']:.3f} test={row['test_auroc']:.3f}")

    # Conditional removal step.
    causal_summary_rows: list[dict[str, Any]] = []
    # Only latents that passed held-out validation (all evaluable control
    # schemes survive and the test AUROC clears the threshold) qualify; a
    # concept_dev-only ranking candidate is not promoted on that basis alone.
    all_candidates = sorted(set(candidate_latents))
    if not all_candidates:
        print("\n=== Causal step SKIPPED: no latent survived held-out validation under all evaluable control schemes. ===")
        write_json(out_dir / "causal" / "skipped.json", {"reason": "no_surviving_candidate"})
    elif args.causal_config is None:
        print(f"\n=== Causal step SKIPPED: candidates {all_candidates} survived but --causal-config not passed. ===")
    else:
        print(f"\n=== Causal step: candidates {all_candidates} survived held-out validation -- running single-latent removal on causal_test ===")
        ccfg = load_config(args.causal_config)
        causal_cfg = ccfg["causal_ablation"]
        fid_x, fid_l = splits["causal_test"]["fid_x"], splits["causal_test"]["fid_l"]
        fid_truths, fid_base = splits["causal_test"]["fid_truths"], splits["causal_test"]["fid_base"]
        fid_aux = splits["causal_test"]["metrics"]
        z_causal = splits["causal_test"]["z"]
        density_excluded = density_exclusion_set(z_causal, float(causal_cfg.get("density_firing_rate_threshold", 0.30)), float(causal_cfg.get("density_top_decile_frac", 0.90)))
        print(f"  Density-based control exclusion: {len(density_excluded)} latents excluded.")
        n_controls = int(causal_cfg.get("n_controls", 20))
        for latent in all_candidates:
            exclude = density_excluded | {latent}
            summary = causal_zero_latent(backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal, latent, pos_cuts, neg_cuts, pos_name, neg_name, exclude, n_controls, device, batch_size, out_dir / "causal" / f"causal_ablation_latent_{latent}.csv")
            causal_summary_rows.append({"latent": latent, **summary})
            print(f"    latent {latent}: Δ+={summary['target_delta_positive']:.4f} z={summary['z_positive_vs_controls']:.2f} -> {summary['status']}")
        write_csv(out_dir / "causal" / "causal_summary.csv", causal_summary_rows)

    write_json(out_dir / "metadata.json", {
        "cfg": cfg, "zenith_cfg": zcfg, "causal_config": str(args.causal_config) if args.causal_config else None,
        "p75_delta_psi": p75, "p25_delta_psi": p25, "watchlist": watchlist, "top3_p1": top3_p1,
        "isolation_candidates": [int(r["latent"]) for r in top_candidates], "causal_candidates": all_candidates,
    })
    print(json.dumps({"out_dir": str(out_dir), "n_isolation_candidates": len(top_candidates), "n_causal_candidates": len(all_candidates)}, indent=2))


if __name__ == "__main__":
    main()
