#!/usr/bin/env python
"""Brightness association WITHIN a fixed event-quality class (clean or auxiliary-dominated).

Clean events are bright and auxiliary-dominated events are dim, so a latent that
separates clean from auxiliary-dominated events cannot be told apart from a
plain brightness detector. This script breaks that degeneracy by contrasting
high- vs low-charge (Q_tot) events *within* one quality class (`f_aux`/`q_aux`
held in a narrow band), so `f_aux`/`q_aux` cannot drive the separation, and
`total_charge` is never used as a matching/control variable (it is the
target). It supports the brightness-associated read-outs (z_bc, z_bs; Sec. 3.1,
Appendix B.1).

Thin orchestration over the association, matched-control validation, and
single-latent removal primitives shared with
`replicate_readouts_across_dictionaries.py` and `remove_latent_families.py`. New code here is
limited to: the class/threshold resolution (with an
event-count-driven adjustment), the matched-control schemes
that exclude `total_charge`, the explicitly listed extra candidates and the
band-vs-extremes AUROC variant for mid-charge-band latents, and the removal
control-pool exclusion of known charge-tracking dense latents.
Inputs: config YAML, optional causal config, SAE and backbone checkpoints.
Outputs: event-count tables, candidate and validation tables, removal summaries.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.direction_head.remove_latent_families import _load_response_scores
from experiments.atlas.validate_readouts import (
    auroc_from_scores,
    encode_sae,
    load_sae,
    matched_indices,
    rank_latents,
    resolve_device,
)
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays
from nu_foundation_model_sae.concept_validation.interventions import ablate_latent, select_control_latents
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import (
    angular_error_deg,
    build_directional_head,
    collect_fidelity_set,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split

PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC = 0.913
PUBLISHED_640_TOLERANCE = 0.01


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _collect_fidelity_aux_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], 512):
        xb = fid_x[start:start + 512].cpu().numpy()
        lb = fid_l[start:start + 512].cpu().numpy()
        for key, value in batch_auxiliary_metrics(xb, lb, y=None).items():
            parts.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


@torch.no_grad()
def collect_fid_latents(
    backbone: torch.nn.Module,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    sae: Any,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    layer: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    """SAE latents for exactly the fidelity-set events used in the removal test (so
    firing-rate control matching uses the same event set as the removal)."""
    acts: list[torch.Tensor] = []
    for start in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[start:start + batch_size].to(device)
        lb = fid_l[start:start + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            cls_stack = cache.residual_stack(token_idx=0).cpu()
        acts.append(cls_stack[layer])
    return encode_sae(sae, torch.cat(acts, dim=0).float(), mu, sigma, device, batch_size)


def sanity_check_reproduction(z_dev: np.ndarray, metrics_dev: dict[str, np.ndarray]) -> dict[str, Any]:
    """Reproduce the paper's z_bc (latent 640) clean-vs-auxiliary-dominated dev AUROC (0.913) through
    this exact activation/normalization/AUROC code path before trusting any new
    number from this run."""
    clean = mask_from_cuts(metrics_dev, {"f_aux_max": 0.05, "q_aux_max": 0.05})
    auxiliary_dominated = mask_from_cuts(metrics_dev, {"f_aux_min": 0.80, "q_aux_min": 0.80})
    binary = clean | auxiliary_dominated
    labels = clean[binary]
    auroc = auroc_from_scores(labels, z_dev[binary, 640])
    ok = abs(auroc - PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC) <= PUBLISHED_640_TOLERANCE
    result = {"latent": 640, "observed_auroc": float(auroc), "published_auroc": PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC, "ok": bool(ok)}
    print(f"[sanity] 640 clean-vs-strong-aux dev AUROC: observed={auroc:.4f} published={PUBLISHED_640_CLEAN_VS_AUX_DEV_AUROC:.3f} ok={ok}")
    if not ok:
        raise SystemExit(f"Sanity check failed: activations/normalization/AUROC path does not reproduce the published 640 number ({result}).")
    return result


def resolve_class_thresholds(
    metrics_dev: dict[str, np.ndarray],
    metrics_test: dict[str, np.ndarray],
    quality_cuts: dict[str, float],
    direction: str,
    primary_threshold: float,
    fallback_percentile: float,
    min_dev: int,
    min_test: int,
    name: str,
) -> dict[str, Any]:
    """Resolve one class's charge cut, adjusting along the log-charge scale
    (percentile of Q_tot within the class, computed on concept_dev only) if the
    literal threshold is underpowered. Never conditions the *choice* of
    threshold on concept_test; only reports concept_test counts for the
    resulting (dev-only-chosen) threshold."""
    if direction not in ("min", "max"):
        raise ValueError(f"direction must be 'min' or 'max', got {direction!r}")
    field_key = "total_charge_min" if direction == "min" else "total_charge_max"
    quality_mask_dev = mask_from_cuts(metrics_dev, quality_cuts)

    def counts(thr: float) -> tuple[int, int, np.ndarray, np.ndarray]:
        cuts = dict(quality_cuts)
        cuts[field_key] = thr
        m_dev = mask_from_cuts(metrics_dev, cuts)
        m_test = mask_from_cuts(metrics_test, cuts)
        return int(m_dev.sum()), int(m_test.sum()), m_dev, m_test

    threshold = float(primary_threshold)
    n_dev, n_test, m_dev, m_test = counts(threshold)
    adjusted = False
    if n_dev < min_dev:
        q_within_class = metrics_dev["total_charge"][quality_mask_dev]
        if q_within_class.size == 0:
            raise SystemExit(f"Class {name!r}: quality cuts select 0 concept_dev events; cannot resolve a charge threshold.")
        threshold = float(np.percentile(q_within_class, fallback_percentile))
        n_dev, n_test, m_dev, m_test = counts(threshold)
        adjusted = True

    final_cuts = dict(quality_cuts)
    final_cuts[field_key] = threshold
    return {
        "name": name,
        "cuts": final_cuts,
        "direction": direction,
        "primary_threshold": float(primary_threshold),
        "fallback_percentile": float(fallback_percentile),
        "final_threshold": threshold,
        "adjusted": adjusted,
        "n_dev": n_dev,
        "n_test": n_test,
        "min_dev": min_dev,
        "min_test": min_test,
        "dev_mask": m_dev,
        "test_mask": m_test,
        "underpowered_dev": n_dev < min_dev,
        "underpowered_test": n_test < min_test,
    }


def print_class_guard(metrics: dict[str, np.ndarray], mask: np.ndarray, label: str) -> dict[str, float]:
    if not mask.any():
        print(f"[guard] {label}: 0 events")
        return {}
    out = {
        "f_aux_min": float(metrics["f_aux"][mask].min()), "f_aux_max": float(metrics["f_aux"][mask].max()),
        "q_aux_min": float(metrics["q_aux"][mask].min()), "q_aux_max": float(metrics["q_aux"][mask].max()),
        "total_charge_min": float(metrics["total_charge"][mask].min()), "total_charge_max": float(metrics["total_charge"][mask].max()),
    }
    print(
        f"[guard] {label}: n={int(mask.sum())}, f_aux=[{out['f_aux_min']:.4f},{out['f_aux_max']:.4f}], "
        f"q_aux=[{out['q_aux_min']:.4f},{out['q_aux_max']:.4f}], "
        f"total_charge=[{out['total_charge_min']:.2f},{out['total_charge_max']:.2f}]"
    )
    return out


def weak_control_auroc(
    z: np.ndarray,
    metrics: dict[str, np.ndarray],
    positive: np.ndarray,
    negative: np.ndarray,
    latent: int,
    fields: list[str],
    bins: int,
    min_per_class: int,
    seed: int,
) -> tuple[float, int]:
    """Matched-control AUROC on `fields` only, reported as supplementary,
    weaker evidence (does not participate in the survives_controls criterion)."""
    binary = positive | negative
    labels = positive[binary]
    idx = matched_indices(labels, {k: v[binary] for k, v in metrics.items()}, fields, bins, min_per_class, seed)
    if len(idx) == 0:
        return float("nan"), 0
    s = z[binary, latent][idx]
    y = labels[idx]
    return auroc_from_scores(y, s), len(idx) // 2


def band_vs_extremes_auroc(
    z: np.ndarray,
    metrics: dict[str, np.ndarray],
    quality_cuts: dict[str, float],
    band_lo: float,
    band_hi: float,
    extremes_mask: np.ndarray,
    latent: int,
) -> tuple[float, int, int]:
    quality_mask = mask_from_cuts(metrics, quality_cuts)
    band_mask = quality_mask & (metrics["total_charge"] >= band_lo) & (metrics["total_charge"] <= band_hi)
    binary = band_mask | extremes_mask
    labels = band_mask[binary]
    if labels.sum() == 0 or (~labels).sum() == 0:
        return float("nan"), int(band_mask.sum()), int(extremes_mask.sum())
    auroc = auroc_from_scores(labels, z[binary, latent])
    return auroc, int(band_mask.sum()), int(extremes_mask.sum())


# ---------------------------------------------------------------------------
# Causal removal (single latent, with control-pool exclusion)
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


def _control_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "max": float("nan")}
    return {"mean": float(finite.mean()), "median": float(np.median(finite)), "std": float(finite.std(ddof=0)), "max": float(finite.max())}


def causal_single_latent(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_truths: torch.Tensor,
    fid_base: torch.Tensor,
    fid_aux_metrics: dict[str, np.ndarray],
    z_causal: np.ndarray,
    latent: int,
    pos_cuts: dict[str, float],
    neg_cuts: dict[str, float],
    pos_name: str,
    neg_name: str,
    excluded_controls: set[int],
    n_controls: int,
    device: torch.device,
    batch_size: int,
    out_path: Path,
) -> dict[str, Any]:
    masks = {
        pos_name: mask_from_cuts(fid_aux_metrics, pos_cuts),
        neg_name: mask_from_cuts(fid_aux_metrics, neg_cuts),
        "all_events": np.ones(fid_x.shape[0], dtype=bool),
    }
    baseline_err = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()

    def rows_for(delta: np.ndarray, shift: np.ndarray, ablation_type: str, ablated_latent: int) -> list[dict[str, Any]]:
        out = []
        for subset, mask in masks.items():
            vals = delta[mask]
            out.append({
                "ablated_latent": int(ablated_latent),
                "ablation_type": ablation_type,
                "subset": subset,
                "n_events": int(mask.sum()),
                "mean_baseline_ang_err": float(np.mean(baseline_err[mask])) if mask.any() else float("nan"),
                "mean_ablated_ang_err": float(np.mean(baseline_err[mask] + vals)) if mask.any() else float("nan"),
                "mean_delta_ang_err": float(np.mean(vals)) if vals.size else float("nan"),
                "mean_prediction_shift": float(np.mean(shift[mask])) if mask.any() else float("nan"),
            })
        return out

    rows: list[dict[str, Any]] = []
    delta_t, shift_t = ablate_latent(
        backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, latent, "zero", device, batch_size,
    )
    rows.extend(rows_for(delta_t, shift_t, "target", latent))

    control_ids = select_control_latents(z_causal, latent, n_controls, "matched_firing_rate", exclude=sorted(excluded_controls))
    ctrl_pos: list[float] = []
    ctrl_diff: list[float] = []
    for cid in control_ids:
        delta_c, shift_c = ablate_latent(
            backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, int(cid), "zero", device, batch_size,
        )
        rows.extend(rows_for(delta_c, shift_c, "control", int(cid)))
        ctrl_pos.append(float(np.mean(delta_c[masks[pos_name]])))
        ctrl_diff.append(float(np.mean(delta_c[masks[pos_name]])) - float(np.mean(delta_c[masks[neg_name]])))

    target_pos = float(np.mean(delta_t[masks[pos_name]]))
    target_neg = float(np.mean(delta_t[masks[neg_name]]))
    target_diff = target_pos - target_neg
    z_pos = _z_score(target_pos, ctrl_pos)
    z_diff = _z_score(target_diff, ctrl_diff)
    concept_causal = bool(target_pos >= 0.05 and z_pos >= 2.0 and target_diff > 0 and z_diff >= 2.0)
    if concept_causal:
        verdict = "concept-causal"
    elif target_diff <= 0 or target_pos < target_neg:
        verdict = "anti-selective-or-null"
    else:
        verdict = "null"
    summary = {
        "ablated_latent": int(latent),
        "ablation_type": "summary",
        "subset": "summary",
        "n_events": int(fid_x.shape[0]),
        "target_delta_positive": target_pos,
        "target_delta_negative": target_neg,
        "target_selectivity_delta": target_diff,
        "z_positive_vs_controls": z_pos,
        "z_selectivity_vs_controls": z_diff,
        "control_positive_mean": _control_stats(ctrl_pos)["mean"],
        "control_positive_median": _control_stats(ctrl_pos)["median"],
        "control_positive_std": _control_stats(ctrl_pos)["std"],
        "control_positive_max": _control_stats(ctrl_pos)["max"],
        "status": verdict,
        "concept_causal": concept_causal,
        "control_latents": " ".join(map(str, control_ids)),
        "excluded_from_control_pool": " ".join(map(str, sorted(excluded_controls))),
    }
    rows.append(summary)
    write_csv(out_path, rows)
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--causal-config", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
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

    contrast = cfg["contrast"]
    print(f"Device: {device}")
    print(f"Output: {out_dir}")
    print(f"Contrast: {contrast['name']}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))

    # Cache root is under NFM_ARTIFACT_ROOT, not this run's own output_dir.
    cache_root = Path(cfg["paths"]["cache_root"])
    data_dir = Path(cfg["paths"]["data_dir"])

    split_tensors: dict[str, tuple[torch.Tensor, dict[str, np.ndarray]]] = {}
    for split in ("concept_dev", "concept_test"):
        print(f"Loading/collecting {split} L{layer} activations...")
        acts_by_layer, _directions, _charges, _lengths, aux_metrics, _meta = collect_or_load_split(
            model=backbone, data_dir=data_dir, split_name=split, layers=[layer],
            batch_size=batch_size, device=device, output_root=cache_root, use_cache=bool(cfg["activations"].get("use_cache", True)),
            random_seed=seed,
        )
        split_tensors[split] = (acts_by_layer[layer].float(), aux_metrics)

    z_dev = encode_sae(sae, split_tensors["concept_dev"][0], mu, sigma, device, batch_size)
    z_test = encode_sae(sae, split_tensors["concept_test"][0], mu, sigma, device, batch_size)
    metrics_dev = split_tensors["concept_dev"][1]
    metrics_test = split_tensors["concept_test"][1]

    # --- Check: reproduce a paper value through this code path ---
    sanity = sanity_check_reproduction(z_dev, metrics_dev)

    # --- Check: no total_charge in any matching scheme ---
    iso_specs = cfg["isolation"]["controls"]["specs"]
    for scheme_name, fields in iso_specs.items():
        assert "total_charge" not in fields, f"Isolation scheme {scheme_name!r} must not match on total_charge (the target variable)."
    weak_fields = cfg["isolation"]["controls"].get("weak_unmatched_n_pulses", [])
    assert "total_charge" not in weak_fields
    val_match_on = cfg["validation"]["match_on"]
    val_optional = cfg["validation"]["optional_match_on"]
    assert "total_charge" not in val_match_on and "total_charge" not in val_optional, \
        "Validation matching must not include total_charge (the target variable)."

    # --- Event-count table + threshold resolution ---
    quality_cuts = contrast["quality_cuts"]
    pos_cfg = contrast["positive"]
    neg_cfg = contrast["negative"]
    pos_class = resolve_class_thresholds(
        metrics_dev, metrics_test, quality_cuts, pos_cfg["direction"], pos_cfg["primary_threshold"],
        pos_cfg["fallback_percentile"], int(contrast["min_dev_count"]), int(contrast["min_test_count"]), pos_cfg["name"],
    )
    neg_class = resolve_class_thresholds(
        metrics_dev, metrics_test, quality_cuts, neg_cfg["direction"], neg_cfg["primary_threshold"],
        neg_cfg["fallback_percentile"], int(contrast["min_dev_count"]), int(contrast["min_test_count"]), neg_cfg["name"],
    )
    print("\n=== Event counts (mandatory) ===")
    for cls in (pos_class, neg_class):
        print(
            f"  {cls['name']}: threshold={cls['final_threshold']:.2f} (adjusted={cls['adjusted']}, "
            f"primary={cls['primary_threshold']:.2f}, fallback_pctl={cls['fallback_percentile']:.0f}) "
            f"-> dev n={cls['n_dev']} (min {cls['min_dev']}), test n={cls['n_test']} (min {cls['min_test']})"
        )
    underpowered_dev_floor = int(contrast.get("underpowered_dev_floor", contrast["min_dev_count"]))
    descriptive_only = bool(pos_class["n_dev"] < underpowered_dev_floor)
    if descriptive_only:
        print(
            f"  ** {pos_class['name']} has only {pos_class['n_dev']} concept_dev events even after "
            f"percentile adjustment (< {underpowered_dev_floor}) -> running as DESCRIPTIVE-ONLY "
            f"(isolation ranking reported, no held-out validation criterion enforcement, no causal ablation). **"
        )
    write_csv(out_dir / "event_counts.csv", [
        {"class": c["name"], "direction": c["direction"], "primary_threshold": c["primary_threshold"],
         "final_threshold": c["final_threshold"], "adjusted": c["adjusted"], "n_dev": c["n_dev"],
         "n_test": c["n_test"], "min_dev": c["min_dev"], "min_test": c["min_test"],
         "underpowered_dev": c["underpowered_dev"], "underpowered_test": c["underpowered_test"]}
        for c in (pos_class, neg_class)
    ] + [{"class": "descriptive_only_flag", "direction": "", "primary_threshold": "", "final_threshold": "",
          "adjusted": "", "n_dev": pos_class["n_dev"], "n_test": "", "min_dev": underpowered_dev_floor,
          "min_test": "", "underpowered_dev": descriptive_only, "underpowered_test": ""}])

    # --- Check: class subset + min/max guard ---
    print("\n=== Class definition guard ===")
    guard_rows = []
    for name, mask in (("positive", pos_class["dev_mask"]), ("negative", neg_class["dev_mask"])):
        guard_rows.append({"class": f"{contrast['name']}_{name}", **print_class_guard(metrics_dev, mask, f"{contrast['name']}.{name} (concept_dev)")})
    parent_cuts = quality_cuts
    parent_mask_dev = mask_from_cuts(metrics_dev, parent_cuts)
    for cls in (pos_class, neg_class):
        outside_parent = int((cls["dev_mask"] & ~parent_mask_dev).sum())
        if outside_parent != 0:
            raise SystemExit(f"Class {cls['name']!r} has {outside_parent} concept_dev events outside the published parent quality class {parent_cuts} -- configuration error.")
        print(f"  {cls['name']} subset-of-parent-class check: OK (0 events outside {parent_cuts})")
    write_json(out_dir / "sanity_checks.json", {"reproduction": sanity, "class_guard": guard_rows, "descriptive_only": descriptive_only})

    # --- association step on concept_dev ---
    print("\n=== isolation (concept_dev) ===")
    iso_cfg = {
        "concept_name": contrast["name"],
        "concept": {
            "positive": {"name": pos_class["name"], **pos_class["cuts"]},
            "negative": {"name": neg_class["name"], **neg_class["cuts"]},
            "strongly_noisy_f_aux_min": 0.80,
        },
        "ranking": cfg["isolation"]["ranking"],
        "controls": {
            "enabled": True,
            "specs": iso_specs,
            "quantile_bins": int(cfg["isolation"]["controls"]["quantile_bins"]),
            "min_per_class_per_bin": int(cfg["isolation"]["controls"]["min_per_class_per_bin"]),
            "random_seed": int(cfg["isolation"]["controls"]["random_seed"]),
        },
    }
    iso_rows, iso_controls = rank_latents(z_dev, metrics_dev, iso_cfg)
    write_csv(out_dir / "isolation" / "latent_rankings.csv", iso_rows)
    write_csv(out_dir / "isolation" / "matched_controls.csv", iso_controls)

    required_pairs = next((int(c["n_matched"]) // 2 for c in iso_controls if c["control"] == "required"), 0)
    print(f"  'required' scheme (n_pulses+zenith) matched pairs: {required_pairs}")
    weak_needed = required_pairs < int(cfg["isolation"]["controls"].get("weak_pair_floor", 100))
    if weak_needed:
        print(f"  ** 'required' pairs < {cfg['isolation']['controls'].get('weak_pair_floor', 100)}; also computing the weaker zenith+azimuth-only (unmatched on n_pulses) scheme for top candidates. **")

    top_candidates = [r for r in iso_rows if r.get("candidate_auxiliary_noise_feature")]
    watchlist = [int(x) for x in cfg["validation"]["watchlist"]]
    weak_check_latents = sorted({int(r["latent"]) for r in iso_rows[:10]} | set(watchlist))
    weak_rows = []
    if weak_fields:
        for latent in weak_check_latents:
            weak_auroc, weak_pairs = weak_control_auroc(
                z_dev, metrics_dev, pos_class["dev_mask"], neg_class["dev_mask"], latent, list(weak_fields),
                int(cfg["isolation"]["controls"]["quantile_bins"]), int(cfg["isolation"]["controls"]["min_per_class_per_bin"]),
                int(cfg["isolation"]["controls"]["random_seed"]),
            )
            weak_rows.append({"latent": latent, "scheme": "zenith_azimuth_unmatched_n_pulses", "auroc": weak_auroc, "n_pairs": weak_pairs,
                               "note": "weaker: does not match on n_pulses, supplementary only"})
    write_csv(out_dir / "isolation" / "weak_unmatched_scheme.csv", weak_rows)

    print(f"  Control-surviving candidates (dev AUROC>=0.75, min_control_auroc>=0.65, top1 enrich>=3x): "
          f"{[int(r['latent']) for r in top_candidates]}")

    # --- validation on concept_test (candidates + extra latents) ---
    print("\n=== feature validation (concept_test) ===")
    candidate_latents = sorted({int(r["latent"]) for r in top_candidates} | set(watchlist))
    val_controls = {
        "match_on": val_match_on, "optional_match_on": val_optional,
        "random_seed": int(cfg["validation"]["random_seed"]),
        "quantile_bins": int(cfg["validation"]["quantile_bins"]),
        "min_per_class_per_bin": int(cfg["validation"]["min_per_class_per_bin"]),
    }
    artifact_checks = {
        "variables": ["f_aux", "q_aux", "n_pulses", "total_charge", "zenith", "azimuth", "n_aux", "n_non_aux"],
        "prespecified_length_checks": [127],
        "n_pulses_bins": [[0, 32], [33, 64], [65, 96], [97, 127]],
    }
    band_cfg = contrast.get("band")
    band_lo = band_hi = None
    if band_cfg:
        parent_mask_dev_band = mask_from_cuts(metrics_dev, quality_cuts)
        q_within = metrics_dev["total_charge"][parent_mask_dev_band]
        band_lo = float(np.percentile(q_within, float(band_cfg["lo_percentile"])))
        band_hi = float(np.percentile(q_within, float(band_cfg["hi_percentile"])))
        print(f"  Mid-charge band (from concept_dev percentiles {band_cfg['lo_percentile']}/{band_cfg['hi_percentile']}): [{band_lo:.2f},{band_hi:.2f}]")
    extremes_mask_test = pos_class["test_mask"] | neg_class["test_mask"]
    band_variant_rows: list[dict[str, Any]] = []

    for latent in candidate_latents:
        latent_dir = out_dir / "validation" / f"latent_{latent}"
        vcfg = {
            "experiment_name": f"{contrast['name']}_latent_{latent}",
            "latent_id": latent,
            "concept_name": contrast["name"],
            "positive_class": {"name": pos_class["name"], "cuts": pos_class["cuts"]},
            "negative_class": {"name": neg_class["name"], "cuts": neg_class["cuts"]},
            "controls": val_controls,
            "artifact_checks": artifact_checks,
            "top_event_inspection": {"top_k": [50, 100]},
            "bootstrap": {"enabled": True, "n_bootstrap": 1000, "random_seed": 123},
            "causal_ablation": {"enabled": False},
            "thresholds": {"min_survival_auroc": float(cfg["validation"]["min_survival_auroc"])},
            "plots": {"enabled": False},
            "paths": cfg["paths"],
        }
        result = validate_feature_arrays(z_test, metrics_test, vcfg, latent_dir, model_components=None)
        assoc = result["association"]
        print(f"  latent {latent}: test AUROC={float(assoc['auroc']):.3f}, firing_rate={float(assoc['firing_rate']):.3f}")

        if band_lo is not None and latent in {int(x) for x in contrast.get("band_check_latents", cfg["validation"]["watchlist"])}:
            if float(assoc["auroc"]) < float(cfg["validation"].get("band_auroc_threshold", 0.60)):
                band_auroc, n_band, n_extremes = band_vs_extremes_auroc(
                    z_test, metrics_test, quality_cuts, band_lo, band_hi, extremes_mask_test, latent,
                )
                band_variant_rows.append({
                    "latent": latent, "high_vs_low_auroc": float(assoc["auroc"]), "band_vs_extremes_auroc": band_auroc,
                    "n_band_events": n_band, "n_extremes_events": n_extremes,
                    "note": "band-vs-extremes computed because high-vs-low AUROC was near chance",
                })
                print(f"    latent {latent} near-chance on high-vs-low; band-vs-extremes AUROC={band_auroc:.3f} (n_band={n_band}, n_extremes={n_extremes})")
    write_csv(out_dir / "band_vs_extremes_variant.csv", band_variant_rows)

    # --- causal removal ---
    causal_summary_rows: list[dict[str, Any]] = []
    if args.causal_config is None:
        print("\n=== causal ablation SKIPPED (no --causal-config passed) ===")
    elif descriptive_only:
        print(
            f"\n=== causal ablation SKIPPED for {contrast['name']} -- positive class "
            f"{pos_class['name']} has only {pos_class['n_dev']} concept_dev events (< {underpowered_dev_floor}), "
            "run is descriptive-only per the underpowered-class protocol. ==="
        )
        write_json(out_dir / "causal" / "skipped.json", {
            "reason": "descriptive_only", "positive_class": pos_class["name"], "n_dev": pos_class["n_dev"],
            "underpowered_dev_floor": underpowered_dev_floor,
        })
    else:
        print("\n=== causal ablation (causal_test) ===")
        ccfg = load_config(args.causal_config)
        causal_ablation_cfg = ccfg["causal_ablation"]
        head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
        if head is None:
            raise SystemExit("No directional head found; causal ablation unavailable.")

        c_start, c_end = resolve_split(causal_ablation_cfg.get("split", "causal_test"))
        split_events = effective_window_size(c_start, c_end, batch_size)
        n_fidelity = int(causal_ablation_cfg.get("n_fidelity_events") or split_events)
        n_fidelity = min(n_fidelity, split_events)
        np.random.seed(seed)
        print(f"  Collecting {n_fidelity} fidelity events from causal_test [{c_start},{c_end})...")
        fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(head, data_dir, n_fidelity, batch_size, device, start=c_start, end=c_end)
        fid_aux = _collect_fidelity_aux_metrics(fid_x, fid_l)

        pos_mask_causal = mask_from_cuts(fid_aux, pos_class["cuts"])
        neg_mask_causal = mask_from_cuts(fid_aux, neg_class["cuts"])
        print(f"  causal_test class counts: {pos_class['name']}={int(pos_mask_causal.sum())}, {neg_class['name']}={int(neg_mask_causal.sum())}")

        # Same fidelity-set events as the removal test, so firing-rate control
        # matching reflects the population actually being intervened on.
        z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)

        exclusion_cfg = causal_ablation_cfg.get("exclusion", {})
        response_scores = _load_response_scores(Path(cfg["paths"]["response_scores"]))
        chms_min = float(exclusion_cfg.get("charge_tracking_chms_min", 0.85))
        ams_floor = float(exclusion_cfg.get("charge_tracking_ams_floor", -0.85))
        explicit_excluded = {int(x) for x in exclusion_cfg.get("explicit_excluded_latents", [973])}
        excluded_controls = set(explicit_excluded)
        for latent, row in response_scores.items():
            if row["chms"] >= chms_min and row["ams"] > ams_floor:
                excluded_controls.add(latent)
        print(f"  Control-pool exclusion: {len(excluded_controls)} charge-tracking dense latents excluded (chms>={chms_min} & ams>{ams_floor}, plus explicit {sorted(explicit_excluded)}).")

        extra_targets = [int(x) for x in causal_ablation_cfg.get("extra_targets", [])]
        top_n = int(causal_ablation_cfg.get("n_top_isolation_targets", 2))
        top_iso_targets = [int(r["latent"]) for r in top_candidates[:top_n] if int(r["latent"]) not in extra_targets]
        targets = sorted(dict.fromkeys(top_iso_targets + extra_targets))
        print(f"  Causal targets: {targets} (top isolation candidates: {top_iso_targets}, extra: {extra_targets})")

        n_controls = int(causal_ablation_cfg.get("control_latents", {}).get("n", 20))
        for latent in targets:
            summary = causal_single_latent(
                backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal,
                latent, pos_class["cuts"], neg_class["cuts"], pos_class["name"], neg_class["name"],
                excluded_controls, n_controls, device, batch_size,
                out_dir / "causal" / f"causal_ablation_latent_{latent}.csv",
            )
            causal_summary_rows.append({"latent": latent, **summary})
            print(f"    latent {latent}: Δ+={summary['target_delta_positive']:.4f}, z+={summary['z_positive_vs_controls']:.2f}, verdict={summary['status']}")
        write_csv(out_dir / "causal" / "causal_summary.csv", causal_summary_rows)

    write_json(out_dir / "metadata.json", {
        "cfg": cfg, "causal_config": str(args.causal_config) if args.causal_config else None,
        "descriptive_only": descriptive_only, "pos_class": {k: v for k, v in pos_class.items() if k not in ("dev_mask", "test_mask")},
        "neg_class": {k: v for k, v in neg_class.items() if k not in ("dev_mask", "test_mask")},
    })
    print(json.dumps({"out_dir": str(out_dir), "descriptive_only": descriptive_only, "n_isolation_candidates": len(top_candidates), "n_causal_targets": len(causal_summary_rows)}, indent=2))


if __name__ == "__main__":
    main()
