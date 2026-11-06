#!/usr/bin/env python
"""Bright-clean concept probe on the functionally trained (end-to-end, e2e) dictionary (Appendix C.4).

Question: does a dictionary trained for the head's output change the null result for a causal
bright-clean read-out? The script ranks latents for clean vs auxiliary-dominated events and for
bright-clean vs dim-clean events on concept_dev, validates the top control-surviving candidate on
concept_test, and removes single latents on causal_test against density-excluded, firing-rate-matched
controls. It also records the f_aux landscape (counts of latents whose mean activation is
monotonic in f_aux) and writes a verdict (A: causal analog exists; B: no validated analog or
collapsed landscape; C: validated analog that is not causal).

Thin orchestration over existing primitives: `rank_latents` (association step),
`validate_feature_arrays` + `matched_control_rows` (matched-control validation),
`causal_zero_latent` (single-latent removal, from `experiments/uncertainty_head/compare_error_readouts.py`),
`density_exclusion_set` (from `experiments/direction_head/removal_writing_dose.py`) and the
monotonicity primitives of `response_profile`.

Inputs: config, functionally trained checkpoint, reference-dictionary checkpoint.
Outputs: isolation/, validation/ and causal/ tables, f_aux_landscape.csv, verdict.json, metadata.json.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.atlas.brightness_within_event_class import collect_fid_latents, resolve_class_thresholds
from experiments.uncertainty_head.compare_error_readouts import causal_zero_latent
from experiments.atlas.validate_readouts import (
    auroc_from_scores,
    encode_sae,
    load_sae,
    rank_latents,
    resolve_device,
)
from experiments.direction_head.removal_writing_dose import density_exclusion_set
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays
from nu_foundation_model_sae.concept_validation.matching import matched_control_rows
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.concept_validation.response_profile import _spearman, bin_centers, compute_bins, profile_1d
from nu_foundation_model_sae.data import batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import build_directional_head, collect_fidelity_set
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split

PUBLISHED_640_DEV_AUROC = 0.913
PUBLISHED_640_TOLERANCE = 0.01
ANALOG_AUROC_BAR = 0.80
PARTIAL_AUROC_LO = 0.70
ENERGY_BRIGHT_THRESHOLD = float(os.environ.get("ENERGY_BRIGHT_THRESHOLD", 160.0))
ENERGY_DIM_THRESHOLD = 122.1636962890625  # dim-clean Q_tot upper threshold (p.e.) after adjustment


def _collect_fidelity_aux_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], 512):
        xb = fid_x[start:start + 512].cpu().numpy()
        lb = fid_l[start:start + 512].cpu().numpy()
        for key, value in batch_auxiliary_metrics(xb, lb, y=None).items():
            parts.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


def isolation_cfg(concept_name: str, pos_cuts: dict, neg_cuts: dict, pos_name: str, neg_name: str, specs: dict[str, list[str]]) -> dict[str, Any]:
    return {
        "concept_name": concept_name,
        "concept": {"positive": {"name": pos_name, **pos_cuts}, "negative": {"name": neg_name, **neg_cuts}, "strongly_noisy_f_aux_min": 0.80},
        "ranking": {"top_latents": 20, "top_events_per_latent": 50, "enrichment_quantiles": [0.01, 0.05, 0.10], "min_raw_auroc": 0.75, "min_control_auroc": 0.65, "min_top1_enrichment": 3.0},
        "controls": {"enabled": True, "specs": specs, "quantile_bins": 8, "min_per_class_per_bin": 5, "random_seed": 123},
    }


def f_aux_landscape_counts(z_dev: np.ndarray, metrics_dev: dict[str, np.ndarray], n_bins: int = 10) -> tuple[int, int, np.ndarray]:
    codes, edges = compute_bins({"n_bins": n_bins, "binning": "quantile"}, metrics_dev["f_aux"])
    prof = profile_1d(z_dev, codes, n_bins)
    centers = bin_centers(edges)
    ams = np.array([_spearman(centers, prof["mean_act"][:, j]) for j in range(z_dev.shape[1])])
    return int(np.sum(ams <= -0.85)), int(np.sum(ams >= 0.85)), ams


def validate_and_report(z_test, metrics_test, latent, pos_cuts, neg_cuts, pos_name, neg_name, specs, min_ctrl_auroc, out_dir) -> dict[str, Any]:
    latent_dir = out_dir / "validation" / f"latent_{latent}"
    vcfg = {
        "experiment_name": f"functionally_trained_latent_{latent}", "latent_id": int(latent), "concept_name": "functionally_trained_probe",
        "positive_class": {"name": pos_name, "cuts": pos_cuts}, "negative_class": {"name": neg_name, "cuts": neg_cuts},
        "controls": {"match_on": specs["required"], "optional_match_on": [], "random_seed": 123, "quantile_bins": 8, "min_per_class_per_bin": 5},
        "artifact_checks": {"variables": ["f_aux", "q_aux", "n_pulses", "total_charge", "zenith", "azimuth"], "prespecified_length_checks": [127], "n_pulses_bins": [[0, 32], [33, 64], [65, 96], [97, 127]]},
        "top_event_inspection": {"top_k": [50, 100]}, "bootstrap": {"enabled": True, "n_bootstrap": 1000, "random_seed": 123},
        "causal_ablation": {"enabled": False}, "thresholds": {"min_survival_auroc": min_ctrl_auroc}, "plots": {"enabled": False},
        "paths": {},
    }
    result = validate_feature_arrays(z_test, metrics_test, vcfg, latent_dir, model_components=None)
    assoc = result["association"]
    pos_test = mask_from_cuts(metrics_test, pos_cuts)
    neg_test = mask_from_cuts(metrics_test, neg_cuts)
    custom_rows = matched_control_rows(z_test[:, latent], pos_test, neg_test, metrics_test, specs, bins=8, min_per_class=5, random_seed=123, min_auroc=min_ctrl_auroc, quantiles=[0.01, 0.05, 0.10])
    write_csv(latent_dir / "matched_controls_custom.csv", custom_rows)
    evaluable = [r for r in custom_rows if int(r["n_matched_pairs"]) > 0]
    all_survive = bool(evaluable) and all(bool(r["survives"]) for r in evaluable)
    min_ctrl = min((float(r["auroc"]) for r in evaluable if np.isfinite(float(r["auroc"]))), default=float("nan"))
    return {
        "latent": int(latent), "test_auroc": float(assoc["auroc"]), "firing_rate": float(assoc["firing_rate"]),
        "min_control_auroc": min_ctrl, "n_evaluable_schemes": len(evaluable), "evaluable_schemes": ",".join(r["scheme"] for r in evaluable),
        "all_evaluable_schemes_survive": all_survive,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--functionally-trained-checkpoint", type=Path, required=True)
    parser.add_argument("--canonical-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    batch_size = int(cfg["activations"]["data_batch_size"])
    layer = int(cfg["sae"]["layer"])
    seed = int(cfg["activations"].get("random_seed", 123))
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "isolation").mkdir(exist_ok=True)
    (out_dir / "validation").mkdir(exist_ok=True)
    (out_dir / "causal").mkdir(exist_ok=True)

    print(f"Device: {device}\nOutput: {out_dir}")
    np.random.seed(seed)
    torch.manual_seed(seed)

    data_dir = Path(cfg["paths"]["data_dir"])
    cache_root = Path(cfg["paths"]["cache_root"])
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")

    splits: dict[str, dict[str, Any]] = {}
    for split in ("concept_dev", "concept_test"):
        acts, _d, _c, _l, aux_metrics, _m = collect_or_load_split(
            model=backbone, data_dir=data_dir, split_name=split, layers=[layer],
            batch_size=batch_size, device=device, output_root=cache_root, use_cache=True, random_seed=seed,
        )
        splits[split] = {"cls_raw": acts[layer].float(), "metrics": aux_metrics}

    # --- Sanity check: reproduce the reference dictionary's z_bc (640) discovery AUROC through this code path ---
    sae_canon, mu_canon, sigma_canon, _ = load_sae(args.canonical_checkpoint, device)
    z_dev_canon = encode_sae(sae_canon, splits["concept_dev"]["cls_raw"], mu_canon, sigma_canon, device, batch_size)
    metrics_dev = splits["concept_dev"]["metrics"]
    clean_mask = mask_from_cuts(metrics_dev, {"f_aux_max": 0.05, "q_aux_max": 0.05})
    auxiliary_dominated_mask = mask_from_cuts(metrics_dev, {"f_aux_min": 0.80, "q_aux_min": 0.80})
    binary = clean_mask | auxiliary_dominated_mask
    auroc_640 = auroc_from_scores(clean_mask[binary], z_dev_canon[binary, 640])
    ok2 = abs(auroc_640 - PUBLISHED_640_DEV_AUROC) <= PUBLISHED_640_TOLERANCE
    print(f"[sanity 2] reference z_bc (640) clean-vs-aux discovery AUROC: observed={auroc_640:.4f} paper={PUBLISHED_640_DEV_AUROC:.3f} ok={ok2}")
    if not ok2:
        raise SystemExit("Sanity check failed: shared evaluation code does not reproduce the reference z_bc (640) AUROC.")

    # --- Load the functionally trained dictionary and encode all splits ---
    sae_functionally_trained, mu_functionally_trained, sigma_functionally_trained, ckpt_functionally_trained = load_sae(args.functionally_trained_checkpoint, device)
    print(f"functionally trained dictionary loaded: {ckpt_functionally_trained.get('row', {}).get('objective')}")
    z_dev = encode_sae(sae_functionally_trained, splits["concept_dev"]["cls_raw"], mu_functionally_trained, sigma_functionally_trained, device, batch_size)
    z_test = encode_sae(sae_functionally_trained, splits["concept_test"]["cls_raw"], mu_functionally_trained, sigma_functionally_trained, device, batch_size)
    metrics_test = splits["concept_test"]["metrics"]

    # --- Contrast 1: clean vs auxiliary-dominated ---
    c1_pos, c1_neg = {"f_aux_max": 0.05, "q_aux_max": 0.05}, {"f_aux_min": 0.80, "q_aux_min": 0.80}
    c1_specs = {"required": ["n_pulses", "total_charge", "zenith"], "n_non_aux": ["n_non_aux"], "size_charge": ["n_pulses", "total_charge"], "size_charge_zenith": ["n_pulses", "total_charge", "zenith"]}
    print("\n=== Contrast 1: clean vs auxiliary-dominated (concept_dev isolation) ===")
    c1_rows, c1_controls = rank_latents(z_dev, metrics_dev, isolation_cfg("clean_functionally_trained", c1_pos, c1_neg, "clean", "auxiliary_dominated", c1_specs))
    write_csv(out_dir / "isolation" / "clean_latent_rankings.csv", c1_rows)
    write_csv(out_dir / "isolation" / "clean_matched_controls.csv", c1_controls)
    c1_candidates = [r for r in c1_rows if r.get("candidate_auxiliary_noise_feature")]
    print(f"  Control-surviving candidates: {[int(r['latent']) for r in c1_candidates]}")
    if c1_rows:
        top = c1_rows[0]
        print(f"  Top latent overall: {int(top['latent'])} dev AUROC={float(top['auroc']):.3f} min_ctrl={float(top['min_control_auroc']):.3f} survives={top['survives_controls']}")

    # --- f_aux landscape (cheap discriminator between the verdict cases) ---
    clean_mono, aux_mono, ams = f_aux_landscape_counts(z_dev, metrics_dev)
    print(f"\n=== f_aux landscape (concept_dev): clean-monotonic={clean_mono}, aux-monotonic={aux_mono} (of {z_dev.shape[1]}) ===")
    write_csv(out_dir / "f_aux_landscape.csv", [{"latent": j, "aux_monotonic_score": float(v)} for j, v in enumerate(ams)])

    # --- Contrast 2: brightness within clean events (bright-clean vs dim-clean) ---
    pos_class = resolve_class_thresholds(metrics_dev, metrics_test, {"f_aux_max": 0.05, "q_aux_max": 0.05}, "min", ENERGY_BRIGHT_THRESHOLD, 80.0, 500, 300, "clean_bright")
    neg_class = resolve_class_thresholds(metrics_dev, metrics_test, {"f_aux_max": 0.05, "q_aux_max": 0.05}, "max", 68.0, 20.0, 500, 300, "clean_dim")
    print(f"\n=== Contrast 2: bright-clean vs dim-clean (concept_dev isolation) ===")
    print(f"  clean_bright threshold={pos_class['final_threshold']:.2f} (adjusted={pos_class['adjusted']}) n_dev={pos_class['n_dev']}")
    print(f"  clean_dim threshold={neg_class['final_threshold']:.2f} (adjusted={neg_class['adjusted']}) n_dev={neg_class['n_dev']}")
    c2_specs = {"required": ["n_pulses", "zenith"], "required_plus_aux": ["n_pulses", "zenith", "f_aux", "q_aux"], "required_plus_azimuth": ["n_pulses", "zenith", "azimuth"]}
    c2_rows, c2_controls = rank_latents(z_dev, metrics_dev, isolation_cfg("energy_within_clean_functionally_trained", pos_class["cuts"], neg_class["cuts"], "clean_bright", "clean_dim", c2_specs))
    write_csv(out_dir / "isolation" / "energy_within_clean_latent_rankings.csv", c2_rows)
    write_csv(out_dir / "isolation" / "energy_within_clean_matched_controls.csv", c2_controls)
    c2_candidates = [r for r in c2_rows if r.get("candidate_auxiliary_noise_feature")]
    print(f"  Control-surviving candidates: {[int(r['latent']) for r in c2_candidates]}")

    # --- Validation-split check for the top control-surviving candidate per contrast ---
    print("\n=== Validation split (concept_test) ===")
    validation_summaries: dict[str, dict[str, Any]] = {}
    for name, candidates, pos_cuts, neg_cuts, pos_name, neg_name, specs in (
        ("clean", c1_candidates, c1_pos, c1_neg, "clean", "auxiliary_dominated", c1_specs),
        ("energy_within_clean", c2_candidates, pos_class["cuts"], neg_class["cuts"], "clean_bright", "clean_dim", c2_specs),
    ):
        if not candidates:
            print(f"  {name}: no isolation candidate to validate.")
            validation_summaries[name] = {"latent": None, "status": "no_candidate"}
            continue
        latent = int(candidates[0]["latent"])
        result = validate_and_report(z_test, metrics_test, latent, pos_cuts, neg_cuts, pos_name, neg_name, specs, 0.65, out_dir)
        dev_auroc = float(candidates[0]["auroc"])
        if dev_auroc >= ANALOG_AUROC_BAR and result["all_evaluable_schemes_survive"]:
            status = "analog_exists"
        elif dev_auroc >= PARTIAL_AUROC_LO and result["all_evaluable_schemes_survive"]:
            status = "partial"
        else:
            status = "no_analog"
        result["dev_auroc"] = dev_auroc
        result["status"] = status
        validation_summaries[name] = result
        print(f"  {name}: latent {latent} dev={dev_auroc:.3f} test={result['test_auroc']:.3f} min_ctrl={result['min_control_auroc']:.3f} all_survive={result['all_evaluable_schemes_survive']} -> {status}")
    write_json(out_dir / "validation_summary.json", validation_summaries)

    # --- Causal removal on causal_test ---
    print("\n=== Causal removal (causal_test) ===")
    c_start, c_end = resolve_split("causal_test")
    n_fid = effective_window_size(c_start, c_end, batch_size)
    np.random.seed(seed)
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(head, data_dir, n_fid, batch_size, device, start=c_start, end=c_end)
    fid_aux = _collect_fidelity_aux_metrics(fid_x, fid_l)
    z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae_functionally_trained, mu_functionally_trained, sigma_functionally_trained, layer, device, batch_size)

    density_excluded = density_exclusion_set(z_causal, 0.30, 0.90)
    print(f"  Density-based control exclusion: {len(density_excluded)} latents excluded.")

    top_analog = None
    if validation_summaries["clean"]["status"] in ("analog_exists", "partial"):
        top_analog = validation_summaries["clean"]["latent"]
    mean_act = z_dev.mean(axis=0)
    top3_magnitude = [int(j) for j in np.argsort(-mean_act)[:3]]
    causal_targets = sorted(dict.fromkeys(([top_analog] if top_analog is not None else []) + top3_magnitude))
    print(f"  Causal targets: {causal_targets} (top bright-clean analog: {top_analog}, top-3 magnitude: {top3_magnitude})")

    causal_summaries = []
    for latent in causal_targets:
        exclude = density_excluded | {latent}
        summary = causal_zero_latent(
            backbone, head, sae_functionally_trained, layer, mu_functionally_trained, sigma_functionally_trained, fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal,
            latent, c1_pos, c1_neg, "clean", "auxiliary_dominated", exclude, 20, device, batch_size,
            out_dir / "causal" / f"causal_ablation_latent_{latent}.csv",
        )
        summary["latent"] = latent
        summary["is_top_analog"] = bool(latent == top_analog)
        summary["is_top3_magnitude"] = bool(latent in top3_magnitude)
        causal_summaries.append(summary)
        print(f"    latent {latent} (analog={summary['is_top_analog']}, high-mag={summary['is_top3_magnitude']}): "
              f"Δ+={summary['target_delta_positive']:.4f} z={summary['z_positive_vs_controls']:.2f} -> {summary['status']}")
    write_csv(out_dir / "causal" / "causal_summary.csv", causal_summaries)

    # --- Verdict (A / B / C, see module docstring) ---
    analog_status = validation_summaries["clean"]["status"]
    analog_causal = next((s for s in causal_summaries if s.get("is_top_analog")), None)
    if analog_status == "no_candidate" or clean_mono < 30:
        analysis = "B"
        rationale = "No control-surviving clean-side analog and/or the f_aux landscape has collapsed (<30 clean-monotonic latents) -- the functionally trained dictionary discards quality structure."
    elif analog_status in ("analog_exists", "partial") and analog_causal is not None:
        if analog_causal["concept_causal"]:
            analysis = "A"
            rationale = "An analog exists on concept_test and its single-latent removal clears the concept-causal criteria -- the function-preserving objective changes the verdict."
        else:
            analysis = "C"
            rationale = "An analog exists on concept_test (representationally validated) but its causal removal is still null -- the null result holds even for a functionally trained dictionary."
    else:
        analysis = "B (deviation: landscape not collapsed but no validated analog)"
        rationale = "No latent reaches the analog bar on held-out data, though the f_aux landscape did not fully collapse -- reported as case B with the deviation stated."

    verdict = {"analysis": analysis, "rationale": rationale, "clean_monotonic_count": clean_mono, "aux_monotonic_count": aux_mono,
               "analog_status": analog_status, "analog_latent": top_analog, "analog_causal_summary": analog_causal}
    write_json(out_dir / "verdict.json", verdict)
    print(f"\n=== VERDICT: case {analysis} ===\n{rationale}")

    write_json(out_dir / "metadata.json", {"cfg": cfg, "functionally_preserving_checkpoint": str(args.functionally_trained_checkpoint), "canonical_checkpoint": str(args.canonical_checkpoint)})
    print(json.dumps({"out_dir": str(out_dir), "analysis": analysis}, indent=2))


if __name__ == "__main__":
    main()
