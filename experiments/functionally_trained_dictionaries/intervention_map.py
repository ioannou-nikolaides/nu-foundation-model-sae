#!/usr/bin/env python
"""Causal map of the functionally trained dictionary against the concept vocabulary (Appendix C.4).

Decision run: are the functionally trained (e2e) dictionary's causal latents nameable against any
concept axis used in the paper (clean vs auxiliary-dominated, brightness, zenith up/down,
horizon/vertical, azimuth, detector depth, morphology, error), or are they uninterpretable dense
support coordinates? Outcome D1 means at least one (latent, concept) pair is both causal and
concept-selective; D2 means none is.

Characterization of an existing checkpoint; no training happens here. The contrast definitions,
matched-control schemes and primitives are reused from the atlas / direction-head experiments.

Modes: full (single process), training (removal of one shard of target latents; array-friendly)
and aggregation (combine shards, run isolation and selectivity, write the decision).

Index collision warning: latent indices of the functionally trained dictionary are local to it.
Never describe such a latent with a reference-dictionary name (e.g. "640"): the two dictionaries
are different bases at the same site.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

# --- reused collectors / drivers ------------------------------------------------
from experiments.atlas.morphology_probe_comparison import collect_split
from experiments.uncertainty_head.compare_error_readouts import causal_zero_latent, profile_scores
from experiments.atlas.brightness_within_event_class import resolve_class_thresholds
from experiments.direction_head.removal_writing_dose import density_exclusion_set
from experiments.atlas.replicate_readouts_across_dictionaries import concept_specs
from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device
# --- reused library primitives --------------------------------------------------
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.geometry import DetectorGeometry
from nu_foundation_model_sae.concept_validation.interventions import ablate_latent, select_control_latents
from nu_foundation_model_sae.concept_validation.matching import matched_control_rows, matching_schemes
from nu_foundation_model_sae.concept_validation.metrics import association_metrics
from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.fidelity import angular_error_deg, build_directional_head
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import resolve_split

# Default identity check: latent 8 of the reference functionally trained checkpoint must reproduce
# its recorded clean-subset removal numbers. The check is checkpoint-specific, so a run on a
# different functionally trained dictionary (e.g. a sweep checkpoint) must override it via
# cfg["training"]["identity_criterion"] (typically enabled: false, since there is no reference
# number for that checkpoint; the write path is the same code, only the checkpoint differs).
DEFAULT_IDENTITY_CRITERION = {
    "enabled": True, "latent": 8,
    "expected_delta_clean": 2.309, "expected_z": 94.1, "tol_deg": 0.05, "tol_z": 3.0,
}
ENERGY_BRIGHT_THRESHOLD = float(os.environ.get("ENERGY_BRIGHT_THRESHOLD", 160.0))


# ---------------------------------------------------------------------------
# Small helpers (z-score, class-count printing)
# ---------------------------------------------------------------------------

def _z(target: float, controls: list[float]) -> float:
    arr = np.asarray(controls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    sd = float(arr.std(ddof=0))
    if sd <= 0:
        return float("inf") if target > float(arr.mean()) else float("nan")
    return (target - float(arr.mean())) / sd


def _stats(v: list[float]) -> dict[str, float]:
    a = np.asarray(v, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "max": float("nan")}
    return {"mean": float(a.mean()), "median": float(np.median(a)), "std": float(a.std(ddof=0)), "max": float(a.max())}


# ---------------------------------------------------------------------------
# Contrast specification (fixed definitions; each returns pos/neg masks)
# ---------------------------------------------------------------------------

def build_contrasts(metrics_dev: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """One entry per binary isolation contrast. `pos`/`neg` are callables
    metrics -> bool mask so the same definition applies to every split.
    `forbidden` lists variables that must never appear in a matching scheme
    (leakage guard, asserted in code). `schemes` are the matched-control field
    sets. Percentile-based thresholds are computed on concept_dev only."""
    specs = concept_specs()
    clean_cuts = specs["clean"]["positive_class"]["cuts"]     # f_aux<0.05 & q_aux<0.05
    auxiliary_dominated_cuts = specs["clean"]["negative_class"]["cuts"]  # f_aux>0.80 & q_aux>0.80
    aux_pos_cuts = specs["auxiliary"]["positive_class"]["cuts"]       # f_aux>0.90 & q_aux>0.80

    # brightness within clean events: bright-clean (Q_tot >= 160 p.e.) vs dim-clean (Q_tot <= 122.16 p.e.)
    ewc_pos = {"f_aux_max": 0.05, "q_aux_max": 0.05, "total_charge_min": ENERGY_BRIGHT_THRESHOLD}
    ewc_neg = {"f_aux_max": 0.05, "q_aux_max": 0.05, "total_charge_max": 122.1636962890625}

    # error contrast: delta_psi P75/P25 on concept_dev only
    dp = metrics_dev["delta_psi"]
    p75 = float(np.percentile(dp, 75))
    p25 = float(np.percentile(dp, 25))

    # Azimuth flux sector: no fixed binary contrast exists elsewhere (azimuth is otherwise profiled
    # with a Fourier decomposition). Here the contrast is peak vs trough sectors of the concept_dev
    # event-azimuth histogram (24 bins). It is labeled "reconstructed" in the outputs.
    az = metrics_dev["azimuth"]
    az = az[np.isfinite(az)]
    edges = np.linspace(0.0, 2.0 * np.pi, 25)
    hist, _ = np.histogram(az, bins=edges)
    peak_i = int(np.argmax(hist))
    trough_i = int(np.argmin(hist))
    az_lo_p, az_hi_p = float(edges[peak_i]), float(edges[peak_i + 1])
    az_lo_t, az_hi_t = float(edges[trough_i]), float(edges[trough_i + 1])

    kin = ["n_pulses", "total_charge", "zenith"]

    # Every contrast is expressed as mask_from_cuts-compatible {field}_min/_max
    # cut dicts, so the same definition drives (i) discovery-split isolation, (ii)
    # validation-split checks and (iii) the causal-test class masks.
    raw = [
        {"name": "clean_vs_aux", "reconstructed": False,
         "pos_cuts": clean_cuts, "neg_cuts": auxiliary_dominated_cuts,
         "schemes": {"required": kin, "required_plus_azimuth": kin + ["azimuth"],
                     "required_plus_n_non_aux": kin + ["n_non_aux"]},
         "forbidden": []},
        {"name": "auxiliary", "reconstructed": False,
         "pos_cuts": aux_pos_cuts, "neg_cuts": clean_cuts,
         "schemes": {"required": kin, "required_plus_azimuth": kin + ["azimuth"]},
         "forbidden": []},
        {"name": "energy_within_clean", "reconstructed": False,
         "pos_cuts": ewc_pos, "neg_cuts": ewc_neg,
         "schemes": {"required": ["n_pulses", "zenith"],
                     "required_plus_azimuth": ["n_pulses", "zenith", "azimuth"],
                     "required_plus_aux": ["n_pulses", "zenith", "f_aux", "q_aux"]},
         "forbidden": ["total_charge"]},
        {"name": "up_vs_down", "reconstructed": False,
         "pos_cuts": {"cos_zenith_min": 0.3}, "neg_cuts": {"cos_zenith_max": -0.3},
         "schemes": {"required": ["n_pulses", "total_charge"]},
         "forbidden": ["zenith", "cos_zenith", "abs_cos_zenith"]},
        {"name": "horizon_vs_vertical", "reconstructed": False,
         "pos_cuts": {"abs_cos_zenith_max": 0.2}, "neg_cuts": {"abs_cos_zenith_min": 0.6},
         "schemes": {"required": ["n_pulses", "total_charge"]},
         "forbidden": ["zenith", "cos_zenith", "abs_cos_zenith"]},
        {"name": "azimuth_sector", "reconstructed": True,
         "pos_cuts": {"azimuth_min": az_lo_p, "azimuth_max": az_hi_p},
         "neg_cuts": {"azimuth_min": az_lo_t, "azimuth_max": az_hi_t},
         "schemes": {"required": kin}, "forbidden": ["azimuth"]},
        {"name": "depth_top_vs_bottom", "reconstructed": False, "percentile_axis": "z_c",
         "pos_pctl": ("min", 0.80), "neg_pctl": ("max", 0.20),
         "schemes": {"required": kin, "required_plus_azimuth": kin + ["azimuth"]},
         "forbidden": ["z_c", "r_c", "phi_c"]},
        {"name": "morphology_elong_vs_compact", "reconstructed": False,
         "pos_cuts": {"linefit_speed_min": 0.2508, "linearity_min": 0.7621, "precut_pass_min": 0.5},
         "neg_cuts": {"linefit_speed_max": 0.0596, "linearity_max": 0.9811, "precut_pass_min": 0.5},
         "schemes": {"required": kin, "required_plus_azimuth": kin + ["azimuth"]},
         "forbidden": ["linefit_speed", "linearity"]},
        {"name": "error_deltapsi", "reconstructed": False,
         "pos_cuts": {"delta_psi_min": p75}, "neg_cuts": {"delta_psi_max": p25},
         "schemes": {"required": kin, "required_plus_aux": kin + ["f_aux", "q_aux"],
                     "required_plus_azimuth": kin + ["azimuth"]},
         "forbidden": ["delta_psi"]},
    ]
    for c in raw:
        if c.get("percentile_axis") is None:
            c["pos"] = (lambda pc: lambda m: mask_from_cuts(m, pc))(c["pos_cuts"])
            c["neg"] = (lambda nc: lambda m: mask_from_cuts(m, nc))(c["neg_cuts"])
    return raw


def resolve_percentile_masks(contrast: dict[str, Any], metrics_dev: dict[str, np.ndarray]) -> None:
    """Fill pos/neg callables + cuts for a percentile-axis contrast (depth) from
    concept_dev percentiles, applied verbatim to any split."""
    axis = contrast["percentile_axis"]
    v = metrics_dev[axis]
    v = v[np.isfinite(v)]
    _, pos_q = contrast["pos_pctl"]
    _, neg_q = contrast["neg_pctl"]
    hi = float(np.quantile(v, pos_q))
    lo = float(np.quantile(v, neg_q))
    contrast["pos_cuts"] = {f"{axis}_min": hi}
    contrast["neg_cuts"] = {f"{axis}_max": lo}
    contrast["pos"] = (lambda pc: lambda m: mask_from_cuts(m, pc))(contrast["pos_cuts"])
    contrast["neg"] = (lambda nc: lambda m: mask_from_cuts(m, nc))(contrast["neg_cuts"])


# ---------------------------------------------------------------------------
# causal map on causal_test (no concept specified in advance)
# ---------------------------------------------------------------------------

def rank_top_targets(z_causal: np.ndarray, n_top: int, criterion_latent: int | None) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Deterministic top-n_top latents by mean NONZERO activation mass on
    causal_test, plus the identity-criterion latent if enabled. Every array shard
    recomputes this identically (seeded causal_test collection), so the
    sharded and single-GPU runs partition the SAME target list."""
    mean_nonzero = np.zeros(z_causal.shape[1], dtype=np.float64)
    for j in range(z_causal.shape[1]):
        col = z_causal[:, j]
        nz = col[col > 0]
        mean_nonzero[j] = float(nz.mean()) if nz.size else 0.0
    firing = (z_causal > 0).mean(axis=0)
    order = np.argsort(-mean_nonzero)
    top = [int(j) for j in order[:n_top]]
    if criterion_latent is not None and criterion_latent not in top:
        top.append(int(criterion_latent))
    return top, mean_nonzero, firing


def ablate_targets(backbone, head, sae, layer, mu, sigma, causal, z_causal, targets: list[int],
                   density_excluded, n_controls, mean_nonzero, firing, device, batch_size, out_csv) -> list[dict[str, Any]]:
    """Remove each target latent and its density-excluded, firing-rate-matched controls
    (via ablate_latent; identical numerics whether run whole or sharded). Writes this
    shard's rows to out_csv."""
    fid_x, fid_l = causal["fid_x"], causal["fid_l"]
    fid_truths, fid_base = causal["fid_truths"], causal["fid_base"]
    clean_mask = mask_from_cuts(causal["metrics"], {"f_aux_max": 0.05, "q_aux_max": 0.05})
    rows: list[dict[str, Any]] = []
    for latent in targets:
        delta_t, _ = ablate_latent(backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, latent, "zero", device, batch_size)
        delta_all = float(np.mean(delta_t))
        delta_clean = float(np.mean(delta_t[clean_mask])) if clean_mask.any() else float("nan")
        ctrl_ids = select_control_latents(z_causal, latent, n_controls, "matched_firing_rate", exclude=sorted(density_excluded))
        ctrl_all: list[float] = []
        ctrl_clean: list[float] = []
        for cid in ctrl_ids:
            dc, _ = ablate_latent(backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, int(cid), "zero", device, batch_size)
            ctrl_all.append(float(np.mean(dc)))
            ctrl_clean.append(float(np.mean(dc[clean_mask])) if clean_mask.any() else float("nan"))
        z_all = _z(delta_all, ctrl_all)
        z_clean = _z(delta_clean, ctrl_clean)
        in_set = bool(delta_all >= 0.05 and z_all >= 2.0)
        rows.append({"latent": latent, "mean_nonzero_mass": float(mean_nonzero[latent]),
                     "firing_rate": float(firing[latent]), "delta_all": delta_all, "z_all": z_all,
                     "delta_clean": delta_clean, "z_clean": z_clean,
                     "ctrl_all_mean": _stats(ctrl_all)["mean"], "ctrl_all_median": _stats(ctrl_all)["median"],
                     "in_causal_set": in_set})
    write_csv(out_csv, rows)
    return rows


def identity_criterion(rows: list[dict[str, Any]], criterion: dict[str, Any]) -> None:
    """Config-driven identity check (runs in whichever shard owns the criterion latent):
    reproduce its reference clean-subset numbers, else abort before aggregation.
    Disabled (enabled: false) for a non-reference checkpoint that has no reference number."""
    if not criterion.get("enabled", True):
        print(f"[sanity] identity criterion DISABLED (non-reference functionally trained checkpoint; "
              f"the write path is the same code, only the dictionary differs).")
        return
    lat = int(criterion["latent"])
    r = next((x for x in rows if int(x["latent"]) == lat), None)
    if r is None:
        return
    dc, zc = float(r["delta_clean"]), float(r["z_clean"])
    exp_dc, exp_z = float(criterion["expected_delta_clean"]), float(criterion["expected_z"])
    if abs(dc - exp_dc) > float(criterion["tol_deg"]) or abs(zc - exp_z) > float(criterion["tol_z"]):
        raise SystemExit(
            f"Identity criterion FAILED: latent {lat} delta_clean={dc:.4f} (exp {exp_dc}), "
            f"z_clean={zc:.2f} (exp {exp_z}). Write path differs -- stopping before aggregation.")
    print(f"[sanity] identity criterion OK (latent {lat}: delta_clean={dc:.3f}, z_clean={zc:.1f}).")


def aggregation_causal_set(shard_dir: Path) -> tuple[list[int], list[dict[str, Any]]]:
    """Read all removal-shard CSVs -> consolidated rows + causal set
    (delta_all >= 0.05 AND z_all >= 2)."""
    import csv as _csv
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()
    shards = sorted(shard_dir.glob("training_shard_*.csv"))
    if not shards:
        raise SystemExit(f"No training shard CSVs under {shard_dir} -- did all shards complete?")
    for p in shards:
        with p.open(newline="") as f:
            for r in _csv.DictReader(f):
                lat = int(r["latent"])
                if lat in seen:
                    continue
                seen.add(lat)
                r["latent"] = lat
                for k in ("mean_nonzero_mass", "firing_rate", "delta_all", "z_all", "delta_clean", "z_clean",
                          "ctrl_all_mean", "ctrl_all_median"):
                    r[k] = float(r[k]) if r.get(k) not in (None, "", "nan") else float("nan")
                r["in_causal_set"] = str(r.get("in_causal_set", "")).lower() in ("true", "1")
                rows.append(r)
    rows.sort(key=lambda r: -r["mean_nonzero_mass"])
    causal_set = sorted(int(r["latent"]) for r in rows if r["in_causal_set"])
    return causal_set, rows


# ---------------------------------------------------------------------------
# per-contrast isolation over the causal set + validation-split checks
# ---------------------------------------------------------------------------

def isolate_causal_set(z: np.ndarray, metrics: dict[str, np.ndarray], pos: np.ndarray, neg: np.ndarray,
                       causal_set: list[int], schemes: dict[str, list[str]], bins: int, min_per: int, seed: int,
                       min_raw: float, min_ctrl: float) -> list[dict[str, Any]]:
    rows = []
    for latent in causal_set:
        s = z[:, latent]
        a = association_metrics(s, pos, neg)
        ctrl = matched_control_rows(s, pos, neg, metrics, schemes, bins, min_per, seed, min_ctrl)
        evaluable = [c for c in ctrl if int(c["n_matched_pairs"]) > 0 and np.isfinite(float(c["auroc"]))]
        min_ctrl_auroc = float(min(float(c["auroc"]) for c in evaluable)) if evaluable else float("nan")
        all_survive = bool(evaluable) and all(bool(c["survives"]) for c in evaluable)
        rows.append({
            "latent": latent, "auroc": float(a["auroc"]), "delta": float(a["delta"]),
            "firing_rate": float(a["firing_rate"]), "top1_enrichment": float(a.get("top1_enrichment", float("nan"))),
            "min_control_auroc": min_ctrl_auroc, "n_evaluable_schemes": len(evaluable),
            "evaluable_schemes": ",".join(c["scheme"] for c in evaluable),
            "n_pos": int(pos.sum()), "n_neg": int(neg.sum()),
            "candidate": bool(np.isfinite(a["auroc"]) and a["auroc"] >= min_raw and all_survive),
            "near_miss": bool(np.isfinite(a["auroc"]) and 0.65 <= a["auroc"] < min_raw),
        })
    rows.sort(key=lambda r: -(r["auroc"] if np.isfinite(r["auroc"]) else -1))
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _collect(cfg, ctx, split):
    np.random.seed(ctx["seed"])
    s = collect_split(cfg, ctx["backbone"], ctx["head"], ctx["saes"], [ctx["layer"]], ctx["geo"],
                      split, ctx["batch_size"], ctx["device"], ctx["min_doms"], ctx["min_strings"])
    s["z8"] = s["z"][ctx["layer"]]
    assert np.isfinite(s["metrics"]["zenith"]).any(), f"{split}: zenith all-NaN"
    assert np.isfinite(s["metrics"]["azimuth"]).any(), f"{split}: azimuth all-NaN"
    return s


def event_selection3_and_decision(cfg, ctx, causal_set, splits, z_causal, density_excluded, n_controls, out_dir, s1_rows):
    device, batch_size, layer, seed = ctx["device"], ctx["batch_size"], ctx["layer"], ctx["seed"]
    sae, mu, sigma, backbone, head = ctx["sae"], ctx["mu"], ctx["sigma"], ctx["backbone"], ctx["head"]
    metrics_dev, metrics_test = splits["concept_dev"]["metrics"], splits["concept_test"]["metrics"]
    z_dev, z_test = splits["concept_dev"]["z8"], splits["concept_test"]["z8"]
    write_csv(out_dir / "training_causal_map.csv", s1_rows)

    # --- response profiles per axis over the causal set ---
    axis_cfgs = {
        "f_aux": {"n_bins": 10, "binning": "quantile"},
        "total_charge": {"n_bins": 10, "binning": "log_width"},
        "cos_zenith": {"n_bins": 10, "binning": "prespecified", "bins": list(np.linspace(-1.0, 1.0, 11))},
        "azimuth": {"n_bins": 12, "binning": "prespecified", "bins": list(np.linspace(0.0, 2.0 * np.pi, 13))},
        "delta_psi": {"n_bins": 10, "binning": "quantile"},
        "n_pulses": {"n_bins": 10, "binning": "quantile"},
        "z_c": {"n_bins": 10, "binning": "quantile"},
        "r_c": {"n_bins": 10, "binning": "quantile"},
    }
    profile_rows: list[dict[str, Any]] = []
    best_axis: dict[int, tuple[str, float]] = {}
    for axis, vcfg in axis_cfgs.items():
        vals = metrics_dev[axis]
        mono, band, _ = profile_scores(z_dev, vals, vcfg)
        for latent in causal_set:
            sc = float(mono[latent])
            profile_rows.append({"latent": latent, "axis": axis, "monotonic_score": sc, "band_score": float(band[latent])})
            if latent not in best_axis or abs(sc) > abs(best_axis[latent][1]):
                best_axis[latent] = (axis, sc)
    write_csv(out_dir / "profiles" / "causal_set_profiles.csv", profile_rows)

    # --- isolation contrasts (causal set) + validation-split checks ---
    contrasts = build_contrasts(metrics_dev)
    bins = int(cfg.get("controls", {}).get("quantile_bins", 8))
    min_per = int(cfg.get("controls", {}).get("min_per_class_per_bin", 5))
    min_raw = float(cfg.get("isolation", {}).get("min_raw_auroc", 0.75))
    min_ctrl = float(cfg.get("isolation", {}).get("min_control_auroc", 0.65))
    test_bar = float(cfg.get("isolation", {}).get("min_test_auroc", 0.70))

    summary: dict[int, dict[str, Any]] = {l: {"latent": l, "best_axis": best_axis[l][0],
                                              "best_axis_score": best_axis[l][1]} for l in causal_set}
    survivors: list[dict[str, Any]] = []   # (latent, contrast) pairs passing the validation-split check
    near_miss_rows: list[dict[str, Any]] = []
    for contrast in contrasts:
        if contrast.get("percentile_axis"):
            resolve_percentile_masks(contrast, metrics_dev)
        # leakage guard: matching schemes must not contain the contrast variable
        for scheme, fields in contrast["schemes"].items():
            for f in contrast["forbidden"]:
                assert f not in fields, f"contrast {contrast['name']} scheme {scheme} leaks {f}"
        pos_dev, neg_dev = contrast["pos"](metrics_dev), contrast["neg"](metrics_dev)
        print(f"[contrast {contrast['name']}] concept_dev n_pos={int(pos_dev.sum())} n_neg={int(neg_dev.sum())}"
              f"{' (RECONSTRUCTED azimuth sector)' if contrast.get('reconstructed') else ''}")
        rows = isolate_causal_set(z_dev, metrics_dev, pos_dev, neg_dev, causal_set, contrast["schemes"],
                                  bins, min_per, seed, min_raw, min_ctrl)
        write_csv(out_dir / "isolation" / f"{contrast['name']}_causal_set.csv", rows)
        for r in rows:
            summary[r["latent"]][f"auroc__{contrast['name']}"] = r["auroc"]
            if r["near_miss"]:
                near_miss_rows.append({"latent": r["latent"], "contrast": contrast["name"], "dev_auroc": r["auroc"],
                                       "min_control_auroc": r["min_control_auroc"]})
        # validation-split check for candidates
        for r in [x for x in rows if x["candidate"]]:
            latent = r["latent"]
            vdir = out_dir / "validation" / f"{contrast['name']}_latent_{latent}"
            vcfg = {"experiment_name": f"{contrast['name']}_functionally_trained_{latent}", "latent_id": latent,
                    "concept_name": contrast["name"],
                    "positive_class": {"name": "pos", "cuts": contrast["pos_cuts"]},
                    "negative_class": {"name": "neg", "cuts": contrast["neg_cuts"]},
                    "controls": {"match_on": contrast["schemes"]["required"], "optional_match_on": [],
                                 "random_seed": seed, "quantile_bins": bins, "min_per_class_per_bin": min_per},
                    "artifact_checks": {"variables": ["f_aux", "q_aux", "n_pulses", "total_charge", "zenith", "azimuth"]},
                    "top_event_inspection": {"top_k": [50]}, "bootstrap": {"enabled": False},
                    "causal_ablation": {"enabled": False}, "thresholds": {"min_survival_auroc": min_ctrl},
                    "plots": {"enabled": False}, "paths": cfg["paths"]}
            # Every contrast is mask_from_cuts-expressible, so validation goes through the
            # standard driver uniformly; its class masks match the causal-test masks exactly.
            res = validate_feature_arrays(z_test, metrics_test, vcfg, vdir, model_components=None)
            test_auroc = float(res["association"]["auroc"])
            passed = bool(test_auroc >= test_bar)
            summary[r["latent"]][f"validated__{contrast['name']}"] = passed
            if passed:
                survivors.append({"latent": latent, "contrast": contrast["name"],
                                  "dev_auroc": r["auroc"], "test_auroc": test_auroc,
                                  "pos_cuts": contrast["pos_cuts"], "neg_cuts": contrast["neg_cuts"]})
            print(f"    candidate latent {latent} @ {contrast['name']}: dev {r['auroc']:.3f} -> test {test_auroc:.3f} (validated={passed})")

    write_csv(out_dir / "near_misses_dev_auroc_0p65_0p75.csv", near_miss_rows)

    # --- causal and concept-selective (causal_test) ---
    fid = splits["causal_test"]
    fid_aux = fid["metrics"]
    intervention_rows: list[dict[str, Any]] = []
    for sv in survivors:
        latent, cname = sv["latent"], sv["contrast"]
        summ = causal_zero_latent(backbone, head, sae, layer, mu, sigma, fid["fid_x"], fid["fid_l"],
                                  fid["fid_truths"], fid["fid_base"], fid_aux, z_causal, latent,
                                  sv["pos_cuts"], sv["neg_cuts"], "pos", "neg", density_excluded, n_controls,
                                  device, batch_size, out_dir / "causal" / f"intervention_{cname}_latent_{latent}.csv")
        intervention_rows.append({"latent": latent, "contrast": cname, "dev_auroc": sv["dev_auroc"], "test_auroc": sv["test_auroc"],
                            "delta_positive": summ["target_delta_positive"], "delta_negative": summ["target_delta_negative"],
                            "selectivity": summ["target_selectivity_delta"], "z_positive": summ["z_positive_vs_controls"],
                            "z_selectivity": summ["z_selectivity_vs_controls"], "status": summ["status"],
                            "concept_causal": summ["concept_causal"]})
    write_csv(out_dir / "intervention_selective_causal.csv", intervention_rows)

    # --- Decision ---
    passed_pairs = [r for r in intervention_rows if r["concept_causal"]]
    decision = "D1" if passed_pairs else "D2"
    reason = ("At least one (latent, concept) pair passes the concept-selectivity test -- a causal, nameable feature exists in the "
              "functionally trained dictionary." if passed_pairs else
              "Causal set is real but no (latent, concept) pair survives the concept-selectivity test against the complete program "
              "vocabulary -- the functionally trained dictionary's causal mass is unnameable.")
    write_json(out_dir / "decision.json", {
        "decision": decision, "reason": reason,
        "causal_set": causal_set, "n_causal_set": len(causal_set),
        "n_validated_pairs": len(survivors), "validated_pairs": [(s["latent"], s["contrast"]) for s in survivors],
        "intervention_passing_pairs": [(r["latent"], r["contrast"]) for r in passed_pairs],
        "dust_layer_excluded": "dust-layer criterion cannot be tested at the data level (dust_visible=false in both collections); no dictionary can be tested against it.",
        "azimuth_sector_note": "azimuth_sector uses a RECONSTRUCTED (not frozen) peak-vs-trough event-density sector split.",
    })
    write_csv(out_dir / "summary_matrix.csv", list(summary.values()))
    print(json.dumps({"decision": decision, "n_causal_set": len(causal_set),
                      "n_validated_pairs": len(survivors), "n_intervention_pass": len(passed_pairs)}, indent=2))


def build_ctx(cfg, device) -> dict[str, Any]:
    layer = int(cfg["sae"].get("layer", 8))
    sae, mu, sigma, _ = load_sae(Path(cfg["paths"]["functionally_preserving_checkpoint"]), device)
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")
    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
    return {"device": device, "batch_size": int(cfg["activations"].get("data_batch_size", 256)),
            "layer": layer, "seed": int(cfg["activations"].get("random_seed", 123)),
            "sae": sae, "mu": mu, "sigma": sigma, "backbone": backbone, "head": head, "geo": geo,
            "saes": {layer: (sae, mu, sigma)},
            "min_doms": int(cfg.get("morphology", {}).get("min_hit_doms", 8)),
            "min_strings": int(cfg.get("morphology", {}).get("min_hit_strings", 3))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--mode", choices=["full", "training", "aggregation"], default="full",
                    help="full = single process; training = remove one shard of target latents (array); aggregation = combine shards, then isolation and selectivity.")
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--shard-index", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    for sub in ("", "isolation", "validation", "causal", "profiles", "training_shards"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nOutput: {out_dir}\nMode: {args.mode} (shard {args.shard_index}/{args.n_shards})")

    ctx = build_ctx(cfg, device)
    torch.manual_seed(ctx["seed"])
    n_top = int(cfg.get("training", {}).get("n_top", 30))
    n_controls = int(cfg.get("training", {}).get("n_controls", 20))
    criterion = {**DEFAULT_IDENTITY_CRITERION, **cfg.get("training", {}).get("identity_criterion", {})}
    criterion_latent = int(criterion["latent"]) if criterion.get("enabled", True) else None
    shard_dir = out_dir / "training_shards"

    # --- shared preparation (deterministic across shards) ---
    if args.mode in ("full", "training"):
        causal = _collect(cfg, ctx, "causal_test")
        z_causal = causal["z8"]
        density_excluded = density_exclusion_set(z_causal, 0.30, 0.90)
        top, mean_nonzero, firing = rank_top_targets(z_causal, n_top, criterion_latent)
        if args.mode == "training":
            targets = top[args.shard_index::args.n_shards]
            print(f"[training shard {args.shard_index}/{args.n_shards}] targets={targets}")
            rows = ablate_targets(ctx["backbone"], ctx["head"], ctx["sae"], ctx["layer"], ctx["mu"], ctx["sigma"],
                                  causal, z_causal, targets, density_excluded, n_controls, mean_nonzero, firing,
                                  device, ctx["batch_size"], shard_dir / f"training_shard_{args.shard_index}.csv")
            identity_criterion(rows, criterion)
            print(json.dumps({"mode": "training", "shard": args.shard_index, "n_targets": len(targets),
                              "in_set": [int(r["latent"]) for r in rows if r["in_causal_set"]]}, indent=2))
            return
        # full: process all targets into a single shard file, then continue
        rows = ablate_targets(ctx["backbone"], ctx["head"], ctx["sae"], ctx["layer"], ctx["mu"], ctx["sigma"],
                              causal, z_causal, top, density_excluded, n_controls, mean_nonzero, firing,
                              device, ctx["batch_size"], shard_dir / "training_shard_0.csv")
        identity_criterion(rows, criterion)

    # --- aggregation, isolation and selectivity ---
    causal_set, s1_rows = aggregation_causal_set(shard_dir)
    print(f"=== aggregation: causal set = {causal_set} ({len(causal_set)}) ===")
    if not causal_set:
        write_json(out_dir / "decision.json", {"decision": "D2", "reason": "empty causal set", "causal_set": []})
        write_csv(out_dir / "training_causal_map.csv", s1_rows)
        raise SystemExit("Empty causal set -- nothing to name. (Unexpected; check the removal shards.)")

    splits = {"concept_dev": _collect(cfg, ctx, "concept_dev"),
              "concept_test": _collect(cfg, ctx, "concept_test"),
              "causal_test": _collect(cfg, ctx, "causal_test")}
    z_causal = splits["causal_test"]["z8"]
    density_excluded = density_exclusion_set(z_causal, 0.30, 0.90)
    event_selection3_and_decision(cfg, ctx, causal_set, splits, z_causal, density_excluded, n_controls, out_dir, s1_rows)


if __name__ == "__main__":
    main()
