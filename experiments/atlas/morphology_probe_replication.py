#!/usr/bin/env python
"""Zenith and horizon contrasts: single-latent isolation and causal tests.

FRAMING: cos(theta_z) is the model's REGRESSION TARGET, not "represented
physics" in the sense of a learned abstraction. A latent correlating with it is expected to some degree since the head
must recover it; the interesting question is whether any SINGLE SAE latent
carries a causally load-bearing, sign-consistent piece of that computation, not
whether zenith is "represented" at all.

Two contrasts on truth cos(theta_z):
  up vs down:          cos_zenith <= -0.2 (up)   vs  cos_zenith >= +0.2 (down)
  horizon vs vertical: |cos_zenith| <= 0.1 (horizon) vs |cos_zenith| >= 0.6 (vertical)
Precut-passing events only. Matching schemes: {n_pulses,total_charge,f_aux,q_aux,
azimuth} ("base"), plus (when the morphology probe comparison ran) a second scheme adding {linearity,t_extent}
("with_morphology"). Layers: L8 (reference dictionary) and L3 (direction is already linearly
decodable at L3 in the geometry probe ceiling).

Frozen isolation criteria (identical to the other contrasts):
  dev AUROC>=0.70 AND min matched-control AUROC>=0.65 AND top-1% enrichment>=3x

Causal step (conditional on validation) has TWO parts for each validated latent:
  1. Zero-ablation, frozen criteria (unchanged): 0.05 deg floor AND z>=2sigma vs 20
     matched (density-excluded) controls on |Delta_psi| -- identical machinery to
     the other contrasts (causal_zero_latent).
  2. Extended metric (specific to this contrast; the criteria of the other
     contrasts are unchanged): the SIGNED shift in predicted cos(theta_hat_z) under (a)
     zeroing and (b) writing the donor class's typical (median nonzero,
     concept_dev-only) activation into the OPPOSITE class's events ("steering").
     Reported with its OWN control distribution (same 20 density-excluded,
     firing-rate-matched latents). The headline observable is SIGN CONSISTENCY:
     does an up-typical write pull cos(theta_hat_z) up on recipient (down/horizon)
     events, relative to the matched-control write distribution?

This file adds the signed observable alongside the unchanged zero-ablation test.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from experiments.uncertainty_head.compare_error_readouts import causal_zero_latent
from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device
from experiments.direction_head.removal_writing_dose import density_exclusion_set
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry, batch_geometry_metrics,
)
from nu_foundation_model_sae.concept_validation.interventions import (
    _make_patch_hook, select_control_latents,
)
from nu_foundation_model_sae.concept_validation.matching import matched_control_rows
from nu_foundation_model_sae.concept_validation.metrics import association_metrics
from nu_foundation_model_sae.concept_validation.morphology import batch_morphology_metrics
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import (
    angular_error_deg, build_directional_head, collect_fidelity_set,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split

BASE_SCHEME = ["n_pulses", "total_charge", "f_aux", "q_aux", "azimuth"]
CONTROL_SCHEMES: Dict[str, List[str]] = {
    "base": BASE_SCHEME,
    "with_morphology": BASE_SCHEME + ["linearity", "t_extent"],
}
CONTRASTS: Dict[str, Dict[str, Any]] = {
    "b1_up_vs_down": {
        "positive": {"name": "up", "cos_zenith_max": -0.2},
        "negative": {"name": "down", "cos_zenith_min": 0.2},
    },
    "b2_horizon_vs_vertical": {
        "positive": {"name": "horizon", "abs_cos_zenith_max": 0.1},
        "negative": {"name": "vertical", "abs_cos_zenith_min": 0.6},
    },
}


# ---------------------------------------------------------------------------
# Collection (mirrors morphology_probe_comparison.py's collect_split/collect_multi_cls)
# ---------------------------------------------------------------------------

def _fill_direction_metrics(metrics: Dict[str, np.ndarray], fid_truths: torch.Tensor) -> None:
    t = fid_truths.cpu().numpy().astype(np.float64)
    cos_z = np.clip(t[:, 2], -1.0, 1.0)
    metrics["zenith"] = np.arccos(cos_z).astype(np.float32)
    metrics["azimuth"] = (np.arctan2(t[:, 1], t[:, 0]) % (2 * np.pi)).astype(np.float32)
    metrics["cos_zenith"] = cos_z.astype(np.float32)
    metrics["abs_cos_zenith"] = np.abs(cos_z).astype(np.float32)


def compute_features(fid_x, fid_l, fid_truths, geo, min_doms, min_strings, batch_size) -> Dict[str, np.ndarray]:
    x = fid_x.numpy(); lengths = fid_l.numpy()
    parts: Dict[str, list] = {}
    for s in range(0, x.shape[0], batch_size):
        xb, lb = x[s:s + batch_size], lengths[s:s + batch_size]
        bm = batch_auxiliary_metrics(xb, lb, y=None)
        bm.update(batch_geometry_metrics(xb, lb, geo))
        bm.update(batch_morphology_metrics(xb, lb, geo, min_doms, min_strings))
        for key, value in bm.items():
            parts.setdefault(key, []).append(value)
    metrics = {key: np.concatenate(value) for key, value in parts.items()}
    _fill_direction_metrics(metrics, fid_truths)
    metrics["precut_pass"] = metrics["precut_pass"].astype(np.float32)
    return metrics


@torch.no_grad()
def collect_multi_cls(backbone, fid_x, fid_l, layers: Sequence[int], device, batch_size) -> Dict[int, torch.Tensor]:
    outs: Dict[int, list] = {l: [] for l in layers}
    for s in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[s:s + batch_size].to(device)
        lb = fid_l[s:s + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            stack = cache.residual_stack(token_idx=0).cpu()
        for l in layers:
            outs[l].append(stack[l])
    return {l: torch.cat(v).float() for l, v in outs.items()}


def collect_split(cfg, backbone, head, saes, layers, geo, split, batch_size, device,
                  min_doms, min_strings) -> Dict[str, Any]:
    start, end = resolve_split(split)
    n_events = effective_window_size(start, end, batch_size)
    print(f"[collect] {split} [{start},{end}) ~{n_events} events")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
        head, Path(cfg["paths"]["data_dir"]), n_events, batch_size, device, start=start, end=end)
    delta_psi = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()
    metrics = compute_features(fid_x, fid_l, fid_truths, geo, min_doms, min_strings, batch_size)
    metrics["delta_psi"] = delta_psi.astype(np.float32)
    cls = collect_multi_cls(backbone, fid_x, fid_l, layers, device, batch_size)
    z = {l: encode_sae(saes[l][0], cls[l], saes[l][1], saes[l][2], device, batch_size) for l in layers}
    return {"fid_x": fid_x, "fid_l": fid_l, "fid_truths": fid_truths, "fid_base": fid_base,
            "delta_psi": delta_psi, "metrics": metrics, "z": z, "n_events": int(fid_x.shape[0])}


# ---------------------------------------------------------------------------
# Signed cos(theta_hat_z) under removal and writing (zenith-specific; reuses the shared,
# private _make_patch_hook rather than modifying the public
# patch_latents/ablate_latent helpers in interventions.py).
# ---------------------------------------------------------------------------

@torch.no_grad()
def patch_latents_with_predictions(backbone, head_model, sae, layer, mu, sigma,
                                   fid_x, fid_l, fid_base, fid_truths, ops, device,
                                   batch_size: int = 256):
    """Like interventions.patch_latents, but also returns the raw predicted
    direction vectors under the intervention (needed for the signed cos_theta_hat_z
    shift; patch_latents only returns angular-error scalars)."""
    block = backbone.transformer_blocks[layer - 1]
    hook_fn = _make_patch_hook(sae, mu, sigma, ops, device)
    handle = block.register_forward_hook(hook_fn)
    delta_errors, shifts, preds = [], [], []
    try:
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start:start + batch_size].to(device)
            lb = fid_l[start:start + batch_size].to(device)
            base_b = fid_base[start:start + batch_size].to(device)
            truth_b = fid_truths[start:start + batch_size].to(device)
            pred_patched = head_model((xb, lb))
            base_err = angular_error_deg(base_b, truth_b)
            patched_err = angular_error_deg(pred_patched, truth_b)
            delta_errors.append((patched_err - base_err).cpu().numpy())
            shifts.append(angular_error_deg(pred_patched, base_b).cpu().numpy())
            preds.append(pred_patched.cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(delta_errors), np.concatenate(shifts), np.concatenate(preds, axis=0)


def signed_cos_zenith(pred: np.ndarray) -> np.ndarray:
    """cos(theta_hat_z) of a (possibly non-unit) predicted direction vector."""
    norm = np.linalg.norm(pred, axis=1)
    return pred[:, 2] / np.maximum(norm, 1e-8)


def donor_value(z_col: np.ndarray, mask: np.ndarray) -> float:
    """Median NONZERO activation within `mask`, on concept_dev only (frozen
    donor convention, matches removal_writing_dose.py)."""
    vals = z_col[mask]
    nz = vals[vals > 0]
    return float(np.median(nz)) if nz.size else 0.0


def signed_shift_summary(backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths,
                         base_cos_hat: np.ndarray, latent: int, mode: str, value: float,
                         recipient_mask: np.ndarray, device, batch_size: int) -> Dict[str, float]:
    """Mean signed cos_theta_hat_z shift on `recipient_mask` events under one
    intervention (zero, or set to `value`)."""
    ops = [(latent, mode, value)]
    _, _, preds = patch_latents_with_predictions(backbone, head, sae, layer, mu, sigma,
                                                 fid_x, fid_l, fid_base, fid_truths, ops, device, batch_size)
    cos_hat = signed_cos_zenith(preds)
    shift = cos_hat[recipient_mask] - base_cos_hat[recipient_mask]
    return {"mean_shift": float(np.mean(shift)) if shift.size else float("nan"), "n_events": int(recipient_mask.sum())}


def _z_score(target: float, controls: List[float]) -> float:
    arr = np.asarray(controls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    std = float(arr.std(ddof=0))
    if std <= 0:
        return float("inf") if target > float(arr.mean()) else float("nan")
    return (target - float(arr.mean())) / std


# ---------------------------------------------------------------------------
# Isolation (identical pattern to morphology_probe_comparison.py)
# ---------------------------------------------------------------------------

def isolate(z, metrics, pos, neg, schemes, bins, min_per, seed, thr, top_k) -> List[Dict[str, Any]]:
    binary = pos | neg
    rows: List[Dict[str, Any]] = []
    for j in range(z.shape[1]):
        s = z[:, j]
        a = association_metrics(s, pos, neg)
        rows.append({"latent": j, "auroc": float(a["auroc"]), "delta": float(a["delta"]),
                     "firing_rate": float(a["firing_rate"]),
                     "top1_enrichment": float(a.get("top1_enrichment", float("nan"))),
                     "top5_enrichment": float(a.get("top5_enrichment", float("nan")))})
    rows.sort(key=lambda r: (-(r["auroc"] if np.isfinite(r["auroc"]) else -1), -abs(r["delta"])))
    for r in rows[:top_k]:
        ctrl = matched_control_rows(z[:, r["latent"]], pos, neg, metrics, schemes, bins,
                                    min_per, seed, thr["min_control_auroc"])
        finite = [c["auroc"] for c in ctrl if np.isfinite(c["auroc"])]
        r["min_control_auroc"] = float(min(finite)) if finite else float("nan")
        r["n_control_schemes"] = len(finite)
        r["survives"] = bool(np.isfinite(r["auroc"]) and r["auroc"] >= thr["min_raw_auroc"]
                             and r["top1_enrichment"] >= thr["min_top1_enrichment"]
                             and np.isfinite(r["min_control_auroc"])
                             and r["min_control_auroc"] >= thr["min_control_auroc"])
        r["control_rows"] = ctrl
    return rows


# ---------------------------------------------------------------------------
# Per-contrast, per-layer pipeline
# ---------------------------------------------------------------------------

def run_contrast_layer(contrast_name: str, contrast_cfg: Dict[str, Any], layer: int, saes,
                       dev, test, causal, cfg, seed: int, thr: Dict[str, float],
                       device, batch_size: int, out_dir: Path, backbone, head) -> Dict[str, Any]:
    cdir = out_dir / contrast_name / f"layer_{layer}"; cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "causal").mkdir(exist_ok=True)
    bins = int(cfg.get("controls", {}).get("quantile_bins", 8))
    min_per = int(cfg.get("controls", {}).get("min_per_class_per_bin", 5))
    top_k = int(cfg.get("ranking", {}).get("top_latents", 30))
    precut = {"precut_pass_min": 0.5}
    pos_cuts = {**precut, **contrast_cfg["positive"]}
    neg_cuts = {**precut, **contrast_cfg["negative"]}
    pos_name, neg_name = contrast_cfg["positive"]["name"], contrast_cfg["negative"]["name"]

    pos_dev = mask_from_cuts(dev["metrics"], pos_cuts)
    neg_dev = mask_from_cuts(dev["metrics"], neg_cuts)
    rows = isolate(dev["z"][layer], dev["metrics"], pos_dev, neg_dev, CONTROL_SCHEMES,
                   bins, min_per, seed, thr, top_k)
    write_csv(cdir / "isolation.csv", [{k: v for k, v in r.items() if k != "control_rows"} for r in rows])
    write_csv(cdir / "controls_dev.csv",
              [{"latent": r["latent"], **c} for r in rows[:top_k] for c in r.get("control_rows", [])])
    survivors = [r for r in rows[:top_k] if r.get("survives")]

    pos_test = mask_from_cuts(test["metrics"], pos_cuts)
    neg_test = mask_from_cuts(test["metrics"], neg_cuts)
    val_rows, validated = [], []
    for r in survivors:
        lat = r["latent"]
        s = test["z"][layer][:, lat]
        a = association_metrics(s, pos_test, neg_test)
        ctrl = matched_control_rows(s, pos_test, neg_test, test["metrics"], CONTROL_SCHEMES,
                                    bins, min_per, seed, thr["min_control_auroc"])
        finite = [c["auroc"] for c in ctrl if np.isfinite(c["auroc"])]
        min_ctrl = float(min(finite)) if finite else float("nan")
        passes = bool(a["auroc"] >= thr["min_raw_auroc"] and a.get("top1_enrichment", 0) >= thr["min_top1_enrichment"]
                      and np.isfinite(min_ctrl) and min_ctrl >= thr["min_control_auroc"])
        val_rows.append({"latent": lat, "test_auroc": float(a["auroc"]),
                         "test_top1_enrichment": float(a.get("top1_enrichment", float("nan"))),
                         "min_control_auroc": min_ctrl, "validated": passes})
        if passes:
            validated.append(lat)
    write_csv(cdir / "validation.csv", val_rows)

    causal_summaries = []
    if validated:
        z_causal = causal["z"][layer]
        excluded = density_exclusion_set(
            z_causal, float(cfg.get("controls", {}).get("density_firing_rate_threshold", 0.30)),
            float(cfg.get("controls", {}).get("density_top_decile_frac", 0.90)))
        n_ctrl = int(cfg.get("causal", {}).get("n_controls", 20))
        pos_causal = mask_from_cuts(causal["metrics"], pos_cuts)
        neg_causal = mask_from_cuts(causal["metrics"], neg_cuts)
        base_cos_hat = signed_cos_zenith(causal["fid_base"].cpu().numpy())
        z_dev_col = dev["z"][layer]
        for lat in validated:
            # 1. Frozen zero-ablation |Delta_psi| criteria -- UNCHANGED machinery.
            zero_summary = causal_zero_latent(
                backbone, head, saes[layer][0], layer, saes[layer][1], saes[layer][2],
                causal["fid_x"], causal["fid_l"], causal["fid_truths"], causal["fid_base"],
                causal["metrics"], z_causal, lat, pos_cuts, neg_cuts, pos_name, neg_name,
                excluded, n_ctrl, device, batch_size, cdir / "causal" / f"latent_{lat}_zero.csv")

            # 2. Extended metric: signed cos_theta_hat_z shift, zero + donor-set,
            #    on the OPPOSITE class's events ("steering"), vs 20 matched controls.
            donor_pos = donor_value(z_dev_col[:, lat], pos_dev)  # typical "up"/"horizon" value
            donor_neg = donor_value(z_dev_col[:, lat], neg_dev)  # typical "down"/"vertical" value
            control_ids = select_control_latents(z_causal, lat, n_ctrl, "matched_firing_rate",
                                                 exclude=sorted(excluded))

            def shift_for(latent_id: int, don_pos: float, don_neg: float) -> Dict[str, Dict[str, float]]:
                zero_on_neg = signed_shift_summary(backbone, head, saes[layer][0], layer,
                                                   saes[layer][1], saes[layer][2], causal["fid_x"],
                                                   causal["fid_l"], causal["fid_base"], causal["fid_truths"],
                                                   base_cos_hat, latent_id, "zero", 0.0, neg_causal, device, batch_size)
                set_pos_on_neg = signed_shift_summary(backbone, head, saes[layer][0], layer,
                                                      saes[layer][1], saes[layer][2], causal["fid_x"],
                                                      causal["fid_l"], causal["fid_base"], causal["fid_truths"],
                                                      base_cos_hat, latent_id, "set", don_pos, neg_causal, device, batch_size)
                set_neg_on_pos = signed_shift_summary(backbone, head, saes[layer][0], layer,
                                                      saes[layer][1], saes[layer][2], causal["fid_x"],
                                                      causal["fid_l"], causal["fid_base"], causal["fid_truths"],
                                                      base_cos_hat, latent_id, "set", don_neg, pos_causal, device, batch_size)
                return {"zero_on_neg": zero_on_neg, "set_pos_donor_on_neg": set_pos_on_neg,
                       "set_neg_donor_on_pos": set_neg_on_pos}

            target_shift = shift_for(lat, donor_pos, donor_neg)
            ctrl_shifts = []
            for cid in control_ids:
                c_don_pos = donor_value(z_dev_col[:, cid], pos_dev)
                c_don_neg = donor_value(z_dev_col[:, cid], neg_dev)
                ctrl_shifts.append(shift_for(int(cid), c_don_pos, c_don_neg))

            signed_summary: Dict[str, Any] = {"latent": lat, "control_latents": control_ids,
                                              "donor_pos_value": donor_pos, "donor_neg_value": donor_neg}
            for key in ("zero_on_neg", "set_pos_donor_on_neg", "set_neg_donor_on_pos"):
                target_val = target_shift[key]["mean_shift"]
                ctrl_vals = [c[key]["mean_shift"] for c in ctrl_shifts]
                z = _z_score(target_val, ctrl_vals)
                signed_summary[f"{key}_target_mean_shift"] = target_val
                signed_summary[f"{key}_control_mean_shift"] = float(np.nanmean(ctrl_vals)) if ctrl_vals else float("nan")
                signed_summary[f"{key}_z_vs_controls"] = z
            # Sign-consistency headline: writing the "up"/"horizon"-typical (pos)
            # donor into "down"/"vertical" (neg) events should shift cos_theta_hat_z
            # UP relative to controls (z >= 2, positive direction).
            sc_z = signed_summary["set_pos_donor_on_neg_z_vs_controls"]
            signed_summary["sign_consistent"] = bool(
                np.isfinite(sc_z) and sc_z >= 2.0
                and signed_summary["set_pos_donor_on_neg_target_mean_shift"] > 0)
            write_json(cdir / "causal" / f"latent_{lat}_signed_shift.json", signed_summary)
            causal_summaries.append({"latent": lat, "zero_ablation": zero_summary, "signed_shift": signed_summary})
        write_json(cdir / "causal" / "summary.json", {"latents": validated, "summaries": causal_summaries})
    else:
        write_json(cdir / "causal" / "skipped.json",
                   {"reason": "no candidate survived held-out validation for this contrast/layer",
                    "n_isolation_survivors": len(survivors)})

    return {"contrast": contrast_name, "layer": layer, "n_isolation_survivors": len(survivors),
            "isolation_survivors": [r["latent"] for r in survivors], "validated": validated,
            "causal": causal_summaries, "n_pos_dev": int(pos_dev.sum()), "n_neg_dev": int(neg_dev.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True, help="thresholds.json from the morphology layer comparison")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    thr_json = json.loads(Path(args.thresholds).read_text())
    device = resolve_device(args.device or cfg.get("device", "auto"))
    seed = int(cfg["activations"].get("random_seed", 123))
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    np.random.seed(seed); torch.manual_seed(seed)
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    verdict_thr = {
        "min_raw_auroc": float(cfg["isolation"]["min_raw_auroc"]),
        "min_control_auroc": float(cfg["isolation"]["min_control_auroc"]),
        "min_top1_enrichment": float(cfg["isolation"]["min_top1_enrichment"]),
    }
    min_doms = int(thr_json["precut"]["min_hit_doms"]); min_strings = int(thr_json["precut"]["min_hit_strings"])

    sae_paths: Dict[int, str] = {int(k): v for k, v in cfg["sae_by_layer"].items()}
    layers = sorted(sae_paths.keys())
    saes = {}
    for l in layers:
        sae, mu, sigma, ckpt = load_sae(Path(sae_paths[l]), device)
        ck_layer = int(ckpt.get("layer", l))
        if ck_layer != l:
            raise SystemExit(f"SAE for configured layer {l} reports layer {ck_layer} in checkpoint.")
        saes[l] = (sae, mu, sigma)
    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("The zenith/horizon contrasts require the fine-tuned directional head.")

    splits = {}
    for split in ("concept_dev", "concept_test", "causal_test"):
        np.random.seed(seed)
        splits[split] = collect_split(cfg, backbone, head, saes, layers, geo, split, batch_size, device,
                                       min_doms, min_strings)

    # Class-count sanity per contrast, both splits, before any fan-out.
    count_rows = []
    for cname, ccfg in CONTRASTS.items():
        precut = {"precut_pass_min": 0.5}
        pos_cuts = {**precut, **ccfg["positive"]}; neg_cuts = {**precut, **ccfg["negative"]}
        for split_name in ("concept_dev", "concept_test"):
            m = splits[split_name]["metrics"]
            pos_mask = mask_from_cuts(m, pos_cuts); neg_mask = mask_from_cuts(m, neg_cuts)
            count_rows.append({"contrast": cname, "split": split_name,
                               "n_positive": int(pos_mask.sum()), "n_negative": int(neg_mask.sum())})
    write_csv(out_dir / "class_counts.csv", count_rows)

    all_results = []
    for cname, ccfg in CONTRASTS.items():
        for l in layers:
            all_results.append(run_contrast_layer(cname, ccfg, l, saes, splits["concept_dev"],
                                                   splits["concept_test"], splits["causal_test"],
                                                   cfg, seed, verdict_thr, device, batch_size,
                                                   out_dir, backbone, head))
    write_json(out_dir / "verdicts.json",
               {"contrasts": list(CONTRASTS.keys()), "layers": layers, "results": all_results,
                "verdict_criteria": verdict_thr, "control_schemes": list(CONTROL_SCHEMES.keys())})
    print(f"[zenith/horizon] done -> {out_dir}")


if __name__ == "__main__":
    main()
