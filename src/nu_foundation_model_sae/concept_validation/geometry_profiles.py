"""Per-bin response profiling of SAE latents across detector-geometry variables.

Mirrors :mod:`response_profile` (auxiliary/charge axis) for the geometry axis: it
reuses the same binning and per-bin statistics primitives, then computes geometry
pattern scores (radial, depth, string-localization) and assigns response-pattern
labels. As with the auxiliary profiler, these are *response-profiled* descriptors,
not validated features — a map of how the dictionary tiles detector geometry.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from .response_profile import (
    bin_centers,
    compute_bins,
    profile_1d,
    profile_2d,
    _spearman,
)


def _first_last_delta(mean_act: np.ndarray, latent: int) -> float:
    """mean_act[last_bin] - mean_act[first_bin] for one latent (top - bottom decile)."""
    col = mean_act[:, latent]
    finite = np.flatnonzero(np.isfinite(col))
    if finite.size < 2:
        return float("nan")
    return float(col[finite[-1]] - col[finite[0]])


def compute_geometry_response_scores(
    z: np.ndarray,                               # (N, D)
    profiles: Dict[str, Dict[str, np.ndarray]],  # var_name -> profile_1d result
    bin_info: Dict[str, Any],                    # var_name -> {centers, n_bins, ...}
) -> List[Dict[str, Any]]:
    """Geometry pattern scores per latent.

    Scores (all per-latent, defined only when the source variable was profiled):
      outer_score              mean_act(top r_c decile) - mean_act(bottom r_c decile)
      inner_score              = -outer_score
      z_top_score              mean_act(top z_c decile) - mean_act(bottom z_c decile)
      z_bottom_score           = -z_top_score
      radial_monotonic_score   Spearman(r_c bin center, mean activation)
      depth_monotonic_score    Spearman(z_c bin center, mean activation)
      top_charge_score         Spearman(top_charge_fraction center, mean activation)
      bottom_charge_score      Spearman(bottom_charge_fraction center, mean activation)
      string_localization_score Spearman(max_string_charge_fraction center, mean act)
      multistring_score        Spearman(n_hit_strings center, mean activation)
      entropy_monotonic_score  Spearman(charge_entropy_over_strings center, mean act)
    Missing source variables yield NaN for the dependent scores.
    """
    D = z.shape[1]

    def mono(var: str) -> np.ndarray:
        if var not in profiles or var not in bin_info:
            return np.full(D, np.nan)
        centers = bin_info[var]["centers"]
        mean_act = profiles[var]["mean_act"]
        return np.array([_spearman(centers, mean_act[:, l]) for l in range(D)])

    def topbottom(var: str) -> np.ndarray:
        if var not in profiles:
            return np.full(D, np.nan)
        mean_act = profiles[var]["mean_act"]
        return np.array([_first_last_delta(mean_act, l) for l in range(D)])

    outer = topbottom("r_c")
    z_top = topbottom("z_c")
    radial_mono = mono("r_c")
    depth_mono = mono("z_c")
    top_charge = mono("top_charge_fraction")
    bottom_charge = mono("bottom_charge_fraction")
    string_loc = mono("max_string_charge_fraction")
    multistring = mono("n_hit_strings")
    entropy_mono = mono("charge_entropy_over_strings")

    rows = []
    for l in range(D):
        rows.append({
            "latent": l,
            "outer_score": float(outer[l]),
            "inner_score": float(-outer[l]) if np.isfinite(outer[l]) else float("nan"),
            "z_top_score": float(z_top[l]),
            "z_bottom_score": float(-z_top[l]) if np.isfinite(z_top[l]) else float("nan"),
            "radial_monotonic_score": float(radial_mono[l]),
            "depth_monotonic_score": float(depth_mono[l]),
            "top_charge_score": float(top_charge[l]),
            "bottom_charge_score": float(bottom_charge[l]),
            "string_localization_score": float(string_loc[l]),
            "multistring_score": float(multistring[l]),
            "entropy_monotonic_score": float(entropy_mono[l]),
        })
    return rows


def assign_geometry_pattern_label(row: Dict[str, Any], thresholds: Dict[str, float]) -> str:
    """Classify a latent's geometry response by its *strongest* pattern.

    Each family contributes a candidate ``(strength, label)`` only if its score
    clears the family threshold; the label is the family with the largest strength
    (all scores are Spearman correlations on the same [-1, 1] scale, so magnitudes
    are comparable). This is deliberately argmax rather than prespecified precedence: the
    geometry axes are themselves correlated (outer events concentrate charge on
    fewer strings, so a radial-outer latent also scores on string-localization),
    and the dominant axis is the informative label. All raw scores stay in the CSV.

    A latent is "string-localized" when it tracks the dominant-string charge
    fraction (or anti-tracks per-string entropy); "broad multi-string" is the
    opposite extreme.
    """
    mono_thr = float(thresholds.get("monotonic_min", 0.5))
    string_thr = float(thresholds.get("string_localization_min", 0.5))
    entropy_thr = float(thresholds.get("entropy_min", 0.5))

    sl = row["string_localization_score"]
    em = row["entropy_monotonic_score"]
    ms = row["multistring_score"]
    rm = row["radial_monotonic_score"]
    dm = row["depth_monotonic_score"]

    candidates: List[tuple] = []  # (strength, label)
    if np.isfinite(rm) and rm >= mono_thr:
        candidates.append((rm, "radial-outer"))
    if np.isfinite(rm) and rm <= -mono_thr:
        candidates.append((-rm, "radial-inner"))
    if np.isfinite(dm) and dm >= mono_thr:
        candidates.append((dm, "top-detector"))
    if np.isfinite(dm) and dm <= -mono_thr:
        candidates.append((-dm, "bottom-detector"))
    if np.isfinite(sl) and sl >= string_thr:
        candidates.append((sl, "string-localized"))
    if np.isfinite(em) and em <= -entropy_thr:
        candidates.append((-em, "string-localized"))
    if np.isfinite(ms) and ms >= mono_thr:
        candidates.append((ms, "broad-multistring"))
    if np.isfinite(em) and em >= entropy_thr:
        candidates.append((em, "broad-multistring"))

    if not candidates:
        return "unclassified"
    _strength, label = max(candidates, key=lambda t: t[0])
    return f"geometry-profiled {label} feature"


def run_geometry_profile(
    z: np.ndarray,
    metrics: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Full geometry response-profiling pipeline (parallels run_response_profile)."""
    variables = cfg["variables"]
    highlighted = [int(l) for l in cfg.get("highlighted_latents", [])]
    thresholds = cfg.get("scores", {}) or {}

    # 1. Bins per variable (skip variables absent from metrics).
    bin_info: Dict[str, Any] = {}
    for var in variables:
        name = var["name"]
        if name not in metrics:
            continue
        codes, edges = compute_bins(var, metrics[name])
        ctrs = bin_centers(edges)
        bin_info[name] = {
            "codes": codes, "edges": edges, "centers": ctrs,
            "n_bins": len(ctrs), "cfg": var,
        }

    # 2. 1-D profiles for all latents.
    profiles: Dict[str, Dict[str, np.ndarray]] = {}
    for name, info in bin_info.items():
        profiles[name] = profile_1d(z, info["codes"], info["n_bins"], compute_median=False)

    # 3. 1-D profiles for highlighted latents (with median).
    hi_valid = [l for l in highlighted if 0 <= l < z.shape[1]]
    z_hi = z[:, hi_valid] if hi_valid else z[:, :0]
    hi_profiles: Dict[str, Dict[str, np.ndarray]] = {}
    for name, info in bin_info.items():
        hi_profiles[name] = profile_1d(z_hi, info["codes"], info["n_bins"], compute_median=True)

    # 4. Scores + labels.
    score_rows = compute_geometry_response_scores(z, profiles, bin_info)
    for row in score_rows:
        row["pattern_label"] = assign_geometry_pattern_label(row, thresholds)

    # 5. 2-D profiles for highlighted latents (e.g. x_c x y_c, r_c x z_c).
    two_d: List[Dict[str, Any]] = []
    for td in cfg.get("two_dimensional_profiles", []):
        xn, yn = td["x"], td["y"]
        if xn not in bin_info or yn not in bin_info:
            continue
        td_latents = [int(l) for l in td.get("highlighted_latents", highlighted)]
        local_idx = [i for i, l in enumerate(hi_valid) if l in td_latents]
        z_td = z_hi[:, local_idx] if local_idx else z_hi[:, :0]
        ids_td = [hi_valid[i] for i in local_idx]
        xi, yi = bin_info[xn], bin_info[yn]
        mean_g, fr_g, cnt_g = profile_2d(z_td, xi["codes"], yi["codes"], xi["n_bins"], yi["n_bins"])
        two_d.append({
            "x_var": xn, "y_var": yn, "latent_ids": ids_td,
            "x_centers": xi["centers"], "y_centers": yi["centers"],
            "x_cfg": xi["cfg"], "y_cfg": yi["cfg"],
            "mean_act": mean_g, "firing_rate": fr_g, "n_events": cnt_g,
        })

    return {
        "bin_info": bin_info,
        "profiles": profiles,
        "hi_profiles": hi_profiles,
        "hi_valid": hi_valid,
        "score_rows": score_rows,
        "two_d": two_d,
    }
