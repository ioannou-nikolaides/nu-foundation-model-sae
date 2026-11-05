#!/usr/bin/env python
"""Shared criteria for the morphology, zenith and ice-depth analyses.

Computes the per-event morphology + geometry + auxiliary features on `concept_dev`
and evaluates two viability criteria before the downstream analyses run:

  Criterion 1 (morphology viability): does the charge-weighted |v| (`linefit_speed`)
      distribution show two populations (GMM 1- vs 2-component BIC + histogram),
      and do the consensus classes yield >= `min_class_events` per class?
      If the strict consensus fails, relax once to a fixed rule
      ("primary proxy in extreme quintile AND secondary proxy not in the opposite
      quintile", primary = linefit_speed, secondary = linearity). If still short,
      the morphology probe comparison is skipped (reported; the zenith contrasts then run without morphology controls).

  Criterion 2 (dust-layer visibility): on `concept_dev` compact events, profile mean
      total_charge vs z_c in 25 m bins at matched n_pulses (and, with `--mode
      deltapsi`, median Delta_psi vs z_c). Fit a smooth low-order trend EXCLUDING
      the published dust band and test for a LOCALIZED charge deficit in-band with
      a bootstrap CI. If no localized attenuation is visible near the SPICE main
      dust layer, the ice-depth analysis is skipped (a data-level null is itself the result).

Two run modes so the work parallelizes across CPU and GPU:
  --mode features   (CPU, no backbone): all features, criterion 1, precut fractions, the
                    charge-vs-z_c side of criterion 2, and the FROZEN class thresholds
                    (`thresholds.json`) the tracks consume. This is the cheap
                    blocking criterion.
  --mode deltapsi   (GPU): a single backbone+head pass via `collect_fidelity_set`
                    to add Delta_psi and the Delta_psi-vs-z_c side of criterion 2. Fully
                    self-contained (recomputes features from its own fid_x), so it
                    runs in parallel with the CPU run.

The morphology self-tests run first in both modes and raise `SystemExit` on failure.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# Hard criterion: synthetic-physics unit tests must pass before anything else.
from tests.atlas.test_morphology_probes import run_all_criterions
from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry, batch_geometry_metrics,
)
from nu_foundation_model_sae.concept_validation.morphology import (
    MORPHOLOGY_KEYS, batch_morphology_metrics,
)
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import batch_auxiliary_metrics
from nu_foundation_model_sae.io import load_config
from nu_foundation_model_sae.splits import effective_window_size, resolve_split
from polarbert.icecube_dataset import IceCubeDataset

# Primary/secondary morphology proxy for the relaxation rule of criterion 1: linefit_speed is primary (it is THE variable of the two-population test),
# linearity is the corroborating secondary shape proxy.
PRIMARY_PROXY = "linefit_speed"
SECONDARY_PROXY = "linearity"

# Published SPICE main dust layer in DETECTOR z coordinates (m). IceCube z=0 sits
# at ~1948 m depth; the dominant dust layer at ~2000-2100 m depth maps to roughly
# z in [-150, -30] m (Aartsen et al. 2013, SPICE-Mie scattering profile). Used to
# LOCATE the band for the overlay/exclusion window only; the attenuation itself is
# measured from the data dip vs the smooth out-of-band trend.
DEFAULT_DUST_BAND = (-150.0, -30.0)


def _resolve_geometry(cfg: Dict[str, Any]) -> DetectorGeometry:
    return DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))


def collect_features_raw(cfg: Dict[str, Any], geo: DetectorGeometry, split: str,
                         min_hit_doms: int, min_hit_strings: int) -> Dict[str, np.ndarray]:
    """No-backbone raw pass over `split`: aux(y) + geometry + morphology, aligned."""
    data_dir = Path(cfg["paths"]["data_dir"])
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    start, end = resolve_split(split)
    approx = effective_window_size(start, end, batch_size)
    print(f"[features] {split} [{start},{end}) ~{approx} events, no backbone")
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    parts: Dict[str, list] = {}
    n = 0
    for (x, lengths), (y, _c) in iter(dataset):
        bm = batch_auxiliary_metrics(x, lengths, y)
        bm.update(batch_geometry_metrics(x, lengths, geo))
        bm.update(batch_morphology_metrics(x, lengths, geo, min_hit_doms, min_hit_strings))
        for key, value in bm.items():
            parts.setdefault(key, []).append(value)
        n += int(x.shape[0])
    feat = {key: np.concatenate(value) for key, value in parts.items()}
    print(f"[features] collected {n} events")
    return feat


# ---------------------------------------------------------------------------
# Criterion 1: morphology viability
# ---------------------------------------------------------------------------

def _gmm_bic_1v2(values: np.ndarray, seed: int) -> Dict[str, float]:
    from sklearn.mixture import GaussianMixture
    X = values.reshape(-1, 1)
    g1 = GaussianMixture(n_components=1, random_state=seed).fit(X)
    g2 = GaussianMixture(n_components=2, random_state=seed, n_init=3).fit(X)
    bic1, bic2 = float(g1.bic(X)), float(g2.bic(X))
    means = np.sort(g2.means_.ravel())
    weights = g2.weights_[np.argsort(g2.means_.ravel())]
    return {
        "bic_1": bic1, "bic_2": bic2, "bic_delta_2_minus_1": bic2 - bic1,
        "two_population": bool(bic2 < bic1),
        "gmm2_mean_low": float(means[0]), "gmm2_mean_high": float(means[1]),
        "gmm2_weight_low": float(weights[0]), "gmm2_weight_high": float(weights[1]),
    }


def _class_counts(v: np.ndarray, L: np.ndarray, v_hi: float, v_lo: float,
                  L_hi: float, L_lo: float) -> Dict[str, np.ndarray]:
    return {
        "eloncriteriond_strict": (v >= v_hi) & (L >= L_hi),
        "compact_strict": (v <= v_lo) & (L <= L_lo),
        # Relaxed: primary in extreme quintile AND secondary not
        # in the opposite quintile.
        "eloncriteriond_relaxed": (v >= v_hi) & ~(L <= L_lo),
        "compact_relaxed": (v <= v_lo) & ~(L >= L_hi),
    }


def _thresholds_and_scheme(feat: Dict[str, np.ndarray], p_hi: float, p_lo: float,
                           min_class_events: int) -> Dict[str, Any]:
    """Frozen |v|/L percentile thresholds + the class scheme
    (strict -> relaxed -> none), shared by criterion 1 and the criterion-2 compact-class mask so
    they never diverge."""
    passed = feat["precut_pass"].astype(bool)
    v, L = feat[PRIMARY_PROXY], feat[SECONDARY_PROXY]
    ok = passed & np.isfinite(v) & np.isfinite(L)
    vv, LL = v[ok], L[ok]
    v_hi, v_lo = float(np.quantile(vv, p_hi)), float(np.quantile(vv, p_lo))
    L_hi, L_lo = float(np.quantile(LL, p_hi)), float(np.quantile(LL, p_lo))
    counts = _class_counts(vv, LL, v_hi, v_lo, L_hi, L_lo)
    n = {k: int(m.sum()) for k, m in counts.items()}
    strict_ok = n["eloncriteriond_strict"] >= min_class_events and n["compact_strict"] >= min_class_events
    relaxed_ok = n["eloncriteriond_relaxed"] >= min_class_events and n["compact_relaxed"] >= min_class_events
    scheme = "strict" if strict_ok else ("relaxed" if relaxed_ok else "none")
    return {"v_hi": v_hi, "v_lo": v_lo, "L_hi": L_hi, "L_lo": L_lo, "counts": n,
            "strict_ok": strict_ok, "relaxed_ok": relaxed_ok, "scheme": scheme,
            "n_precut_pass": int(passed.sum()), "n_total": int(passed.size)}


def criterion_g1(feat: Dict[str, np.ndarray], out_dir: Path, seed: int,
            p_hi: float, p_lo: float, min_class_events: int) -> Dict[str, Any]:
    ts = _thresholds_and_scheme(feat, p_hi, p_lo, min_class_events)
    n_total, n_pass = ts["n_total"], ts["n_precut_pass"]
    passed = feat["precut_pass"].astype(bool)
    v = feat[PRIMARY_PROXY][passed]
    v = v[np.isfinite(v)]

    gmm = _gmm_bic_1v2(v, seed)
    hist, edges = np.histogram(v, bins=60)
    write_csv(out_dir / "g1_speed_histogram.csv",
              [{"bin_left": float(edges[i]), "bin_right": float(edges[i + 1]), "count": int(hist[i])}
               for i in range(len(hist))])

    v_hi, v_lo, L_hi, L_lo = ts["v_hi"], ts["v_lo"], ts["L_hi"], ts["L_lo"]
    n = ts["counts"]
    strict_ok, relaxed_ok, scheme = ts["strict_ok"], ts["relaxed_ok"], ts["scheme"]
    track_a = "run" if scheme != "none" else "stop"

    summary = {
        "criterion": "G1_morphology_viability",
        "n_events_total": n_total, "n_precut_pass": n_pass,
        "precut_pass_fraction": n_pass / max(n_total, 1),
        "primary_proxy": PRIMARY_PROXY, "secondary_proxy": SECONDARY_PROXY,
        "p_high": p_hi, "p_low": p_lo, "min_class_events": min_class_events,
        f"{PRIMARY_PROXY}_p_high": v_hi, f"{PRIMARY_PROXY}_p_low": v_lo,
        f"{SECONDARY_PROXY}_p_high": L_hi, f"{SECONDARY_PROXY}_p_low": L_lo,
        **{f"n_{k}": n[k] for k in n},
        "strict_consensus_ok": strict_ok, "relaxed_consensus_ok": relaxed_ok,
        "class_scheme": scheme, "track_a_decision": track_a, **gmm,
    }
    write_json(out_dir / "g1_summary.json", summary)
    print(f"[morphology viability] precut pass {summary['precut_pass_fraction']:.3f}; two_pop={gmm['two_population']} "
          f"(dBIC={gmm['bic_delta_2_minus_1']:.1f}); strict n_elong={n['eloncriteriond_strict']} "
          f"n_compact={n['compact_strict']}; scheme={scheme}; probe comparison -> {track_a}")
    return summary


# ---------------------------------------------------------------------------
# Criterion 2: dust-layer visibility
# ---------------------------------------------------------------------------

def _n_pulses_matched_profile(z: np.ndarray, value: np.ndarray, n_pulses: np.ndarray,
                              z_edges: np.ndarray, n_strata: int = 5) -> Dict[str, np.ndarray]:
    """Mean `value` per z bin, matched on n_pulses: average the per-n_pulses-stratum
    bin means with equal stratum weight so the z-profile is not driven by the
    n_pulses<->depth correlation. Returns per-bin matched mean, raw mean, and count."""
    finite = np.isfinite(z) & np.isfinite(value) & np.isfinite(n_pulses)
    z, value, n_pulses = z[finite], value[finite], n_pulses[finite]
    strata = np.searchsorted(np.quantile(n_pulses, np.linspace(0, 1, n_strata + 1))[1:-1], n_pulses)
    zbin = np.clip(np.searchsorted(z_edges[1:-1], z), 0, len(z_edges) - 2)
    nb = len(z_edges) - 1
    matched = np.full(nb, np.nan)
    raw = np.full(nb, np.nan)
    count = np.zeros(nb, dtype=int)
    for b in range(nb):
        m = zbin == b
        count[b] = int(m.sum())
        if m.any():
            raw[b] = float(value[m].mean())
            per = [value[m & (strata == s)].mean() for s in range(n_strata) if (m & (strata == s)).any()]
            matched[b] = float(np.mean(per)) if per else np.nan
    return {"matched_mean": matched, "raw_mean": raw, "count": count}


def _localized_deficit(centers: np.ndarray, profile: np.ndarray, count: np.ndarray,
                       band: tuple, poly_deg: int = 3) -> Dict[str, float]:
    """Fit a smooth polynomial to `profile(z)` EXCLUDING the band, then measure the
    in-band deviation (count-weighted). Negative = charge deficit (attenuation)."""
    ok = np.isfinite(profile) & (count > 0)
    in_band = (centers >= band[0]) & (centers <= band[1])
    fit_mask = ok & ~in_band
    if fit_mask.sum() < poly_deg + 2 or (ok & in_band).sum() == 0:
        return {"in_band_deviation": float("nan"), "in_band_rel_deviation": float("nan"), "n_in_band_bins": 0}
    coef = np.polyfit(centers[fit_mask], profile[fit_mask], poly_deg, w=np.sqrt(count[fit_mask]))
    trend = np.polyval(coef, centers)
    dev = profile - trend
    ib = ok & in_band
    w = count[ib].astype(float)
    dev_in = float(np.average(dev[ib], weights=w))
    rel = float(dev_in / max(np.average(trend[ib], weights=w), 1e-12))
    return {"in_band_deviation": dev_in, "in_band_rel_deviation": rel,
            "n_in_band_bins": int(ib.sum()), "trend_poly_deg": poly_deg}


def criterion_g2(feat: Dict[str, np.ndarray], out_dir: Path, compact_mask: np.ndarray,
            band: tuple, bin_width: float, seed: int, n_boot: int,
            has_delta_psi: bool, compact_scheme: str = "") -> Dict[str, Any]:
    z = feat["z_c"][compact_mask]
    q = feat["total_charge"][compact_mask]
    npul = feat["n_pulses"][compact_mask]
    finite = np.isfinite(z)
    z_lo, z_hi = float(np.floor(np.nanmin(z[finite]) / bin_width) * bin_width), \
                 float(np.ceil(np.nanmax(z[finite]) / bin_width) * bin_width)
    z_edges = np.arange(z_lo, z_hi + bin_width, bin_width)
    centers = 0.5 * (z_edges[:-1] + z_edges[1:])

    charge_prof = _n_pulses_matched_profile(z, q, npul, z_edges)
    rows = [{"z_center": float(centers[i]), "matched_mean_charge": float(charge_prof["matched_mean"][i]),
             "raw_mean_charge": float(charge_prof["raw_mean"][i]), "count": int(charge_prof["count"][i]),
             "in_dust_band": bool(band[0] <= centers[i] <= band[1])} for i in range(len(centers))]

    delta_psi_stats: Dict[str, float] = {}
    if has_delta_psi and "delta_psi" in feat:
        dp = feat["delta_psi"][compact_mask]
        dp_prof = _n_pulses_matched_profile(z, dp, npul, z_edges)
        for i in range(len(centers)):
            rows[i]["matched_median_delta_psi"] = float(dp_prof["matched_mean"][i])
        delta_psi_stats = _localized_deficit(centers, dp_prof["matched_mean"], dp_prof["count"], band)
        delta_psi_stats = {f"delta_psi_{k}": v for k, v in delta_psi_stats.items()}
    write_csv(out_dir / "g2_charge_vs_depth.csv", rows)

    deficit = _localized_deficit(centers, charge_prof["matched_mean"], charge_prof["count"], band)
    # Bootstrap CI on the in-band charge deviation (resample compact events).
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(finite)
    boots = []
    for _ in range(n_boot):
        s = rng.choice(idx, size=idx.size, replace=True)
        cp = _n_pulses_matched_profile(z[s], q[s], npul[s], z_edges)
        boots.append(_localized_deficit(centers, cp["matched_mean"], cp["count"], band)["in_band_deviation"])
    boots = np.asarray(boots)[np.isfinite(boots)]
    ci_lo = float(np.quantile(boots, 0.025)) if boots.size else float("nan")
    ci_hi = float(np.quantile(boots, 0.975)) if boots.size else float("nan")
    # Visible = a localized DEFICIT (charge below trend) whose 95% CI excludes 0.
    visible = bool(np.isfinite(deficit["in_band_deviation"]) and deficit["in_band_deviation"] < 0 and ci_hi < 0)

    summary = {
        "criterion": "G2_dust_layer_visibility", "n_compact_events": int(compact_mask.sum()),
        "compact_scheme": compact_scheme,
        "dust_band_z": list(band), "bin_width_m": bin_width,
        **{f"charge_{k}": v for k, v in deficit.items()},
        "charge_in_band_ci_low": ci_lo, "charge_in_band_ci_high": ci_hi,
        "dust_visible": visible, "track_c_decision": "run" if visible else "stop",
        **delta_psi_stats,
    }
    write_json(out_dir / "g2_summary.json", summary)
    print(f"[dust-layer visibility] in-band charge dev={deficit['in_band_deviation']:.3f} "
          f"(rel {deficit['in_band_rel_deviation']:.3f}) CI[{ci_lo:.3f},{ci_hi:.3f}] "
          f"visible={visible}; dust-layer analysis -> {summary['track_c_decision']}")
    return summary


# ---------------------------------------------------------------------------
# Delta_psi (GPU mode)
# ---------------------------------------------------------------------------

def collect_delta_psi_and_features(cfg: Dict[str, Any], geo: DetectorGeometry, split: str,
                                   min_hit_doms: int, min_hit_strings: int, device) -> Dict[str, np.ndarray]:
    """GPU path: one backbone+head pass; Delta_psi + features from the SAME fid_x."""
    import torch
    from nu_foundation_model_sae.fidelity import (
        angular_error_deg, build_directional_head, collect_fidelity_set,
    )
    from nu_foundation_model_sae.io import load_polarbert_model
    ckpt = Path(cfg["paths"]["checkpoint"])
    backbone = load_polarbert_model(ckpt, cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, ckpt, cfg, device)
    if head is None:
        raise SystemExit("No directional head found; --mode deltapsi requires the fine-tuned head.")
    data_dir = Path(cfg["paths"]["data_dir"])
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    start, end = resolve_split(split)
    n_events = effective_window_size(start, end, batch_size)
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(head, data_dir, n_events, batch_size, device, start=start, end=end)
    delta_psi = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()
    x = fid_x.numpy(); lengths = fid_l.numpy()
    # Direction truth -> zenith/azimuth exactly (fidelity truth vectors).
    t = fid_truths.cpu().numpy().astype(np.float64)
    parts: Dict[str, list] = {}
    for s in range(0, x.shape[0], batch_size):
        xb, lb = x[s:s + batch_size], lengths[s:s + batch_size]
        bm = batch_auxiliary_metrics(xb, lb, y=None)
        bm.update(batch_geometry_metrics(xb, lb, geo))
        bm.update(batch_morphology_metrics(xb, lb, geo, min_hit_doms, min_hit_strings))
        for key, value in bm.items():
            parts.setdefault(key, []).append(value)
    feat = {key: np.concatenate(value) for key, value in parts.items()}
    cos_zen = np.clip(t[:, 2], -1.0, 1.0)
    feat["zenith"] = np.arccos(cos_zen).astype(np.float32)
    feat["azimuth"] = (np.arctan2(t[:, 1], t[:, 0]) % (2 * np.pi)).astype(np.float32)
    feat["cos_zenith"] = cos_zen.astype(np.float32)
    feat["abs_cos_zenith"] = np.abs(cos_zen).astype(np.float32)
    feat["delta_psi"] = delta_psi.astype(np.float32)
    return feat


def _compact_mask_from_features(feat: Dict[str, np.ndarray], p_hi: float, p_lo: float,
                                min_class_events: int, z_rms_fallback: float) -> Dict[str, Any]:
    """Compact class for criterion 2, matching the class scheme the morphology probe comparison uses:
      strict  -> |v| <= P20 AND L <= P20
      relaxed -> |v| <= P20 AND NOT (L >= P80)   (relaxation)
      none    -> probe comparison skipped; fall back to z_rms <= fallback.
    Precut-passing events only. Returns the mask + the scheme used."""
    ts = _thresholds_and_scheme(feat, p_hi, p_lo, min_class_events)
    passed = feat["precut_pass"].astype(bool)
    v, L = feat[PRIMARY_PROXY], feat[SECONDARY_PROXY]
    ok = passed & np.isfinite(v) & np.isfinite(L)
    scheme = ts["scheme"]
    if scheme == "strict":
        mask = ok & (v <= ts["v_lo"]) & (L <= ts["L_lo"])
    elif scheme == "relaxed":
        mask = ok & (v <= ts["v_lo"]) & ~(L >= ts["L_hi"])
    else:
        mask = passed & np.isfinite(feat["z_rms"]) & (feat["z_rms"] <= z_rms_fallback)
    return {"mask": mask, "scheme": scheme, "n_compact": int(mask.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=["features", "deltapsi"], required=True)
    parser.add_argument("--split", default="concept_dev")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    print("[criterion] running morphology hard-criterion unit tests...")
    try:
        run_all_criterions()
    except AssertionError as exc:
        raise SystemExit(f"Morphology unit criterion FAILED: {exc}")
    print("[criterion] unit tests passed.")

    cfg = load_config(args.config)
    seed = int(cfg["activations"].get("random_seed", 123))
    np.random.seed(seed)
    precut = cfg.get("precut", {})
    min_doms = int(precut.get("min_hit_doms", 8))
    min_strings = int(precut.get("min_hit_strings", 3))
    criterions = cfg.get("criterions", {})
    p_hi = float(criterions.get("p_high", 0.80))
    p_lo = float(criterions.get("p_low", 0.20))
    min_class = int(criterions.get("min_class_events", 5000))
    band = tuple(criterions.get("dust_band_z", DEFAULT_DUST_BAND))
    bin_width = float(criterions.get("bin_width_m", 25.0))
    z_rms_fallback = float(criterions.get("compact_z_rms_fallback", 75.0))
    n_boot = int(criterions.get("n_bootstrap", 500))

    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"]) / args.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    geo = _resolve_geometry(cfg)

    if args.mode == "features":
        feat = collect_features_raw(cfg, geo, args.split, min_doms, min_strings)
        # NaN dry-run check on the first 10k precut-passing events.
        passed = feat["precut_pass"].astype(bool)
        sub = np.flatnonzero(passed)[:10000]
        for key in MORPHOLOGY_KEYS:
            if not np.all(np.isfinite(feat[key][sub])):
                raise SystemExit(f"NaN dry-run FAILED: non-finite {key} on precut-passing {args.split} events.")
        print(f"[criterion] NaN dry-run OK on {sub.size} precut-passing events.")
        g1 = criterion_g1(feat, out_dir, seed, p_hi, p_lo, min_class)
        cm = _compact_mask_from_features(feat, p_hi, p_lo, min_class, z_rms_fallback)
        g2 = criterion_g2(feat, out_dir, cm["mask"], band, bin_width, seed, n_boot,
                     has_delta_psi=False, compact_scheme=cm["scheme"])
        # Freeze thresholds the tracks consume.
        write_json(out_dir / "thresholds.json", {
            "split": args.split, "precut": {"min_hit_doms": min_doms, "min_hit_strings": min_strings},
            "p_high": p_hi, "p_low": p_lo,
            "linefit_speed_p_high": g1[f"{PRIMARY_PROXY}_p_high"], "linefit_speed_p_low": g1[f"{PRIMARY_PROXY}_p_low"],
            "linearity_p_high": g1[f"{SECONDARY_PROXY}_p_high"], "linearity_p_low": g1[f"{SECONDARY_PROXY}_p_low"],
            "class_scheme": g1["class_scheme"], "track_a_decision": g1["track_a_decision"],
            "dust_band_z": list(band), "compact_z_rms_fallback": z_rms_fallback,
            "track_c_decision": g2["track_c_decision"],
        })
    else:  # deltapsi (GPU)
        from experiments.atlas.validate_readouts import resolve_device
        device = resolve_device(args.device or cfg.get("device", "auto"))
        print(f"[deltapsi] device={device}")
        feat = collect_delta_psi_and_features(cfg, geo, args.split, min_doms, min_strings, device)
        cm = _compact_mask_from_features(feat, p_hi, p_lo, min_class, z_rms_fallback)
        g2 = criterion_g2(feat, out_dir, cm["mask"], band, bin_width, seed, n_boot,
                     has_delta_psi=True, compact_scheme=cm["scheme"])
        write_json(out_dir / "delta_psi_summary.json", {
            "split": args.split, "n_events": int(feat["delta_psi"].size),
            "delta_psi_mean": float(np.mean(feat["delta_psi"])),
            "delta_psi_median": float(np.median(feat["delta_psi"])),
            "track_c_decision": g2["track_c_decision"],
        })
    print(f"[criterion] mode={args.mode} done -> {out_dir}")


if __name__ == "__main__":
    main()
