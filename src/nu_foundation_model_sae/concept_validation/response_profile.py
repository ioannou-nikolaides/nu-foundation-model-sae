"""Per-bin response profiling for SAE latents.

Profiles how latent activations vary across auxiliary-fraction, charge-auxiliary-fraction,
total-charge, and pulse-count bins. Computes pattern scores (clean-threshold [brightness-associated support],
aux-monotonic, intermediate-regime, charge-stable) and rank stability.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ── Binning ─────────────────────────────────────────────────────────────────


def _transform(values: np.ndarray, name: Optional[str]) -> np.ndarray:
    v = values.astype(np.float64)
    if name is None:
        return v
    if name == "log1p":
        return np.log1p(np.maximum(v, 0.0))
    raise ValueError(f"Unknown transform: {name!r}")


def compute_bins(
    var_cfg: Dict[str, Any], values: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign bin codes and return edges.

    Returns
    -------
    codes : int64 (N,); 0..n_bins-1, -1 for non-finite
    edges : float64 (n_bins+1,)
    """
    binning = var_cfg.get("binning", "quantile")

    if binning == "log_width":
        # Equal-width bins in log10 space, clipped to robust percentiles with
        # overflow absorption into the end bins. Correct for heavy-tailed positive
        # quantities (e.g. total_charge spans ~2.5 decades): uniform multiplicative
        # resolution across the range instead of the degenerate top decile that
        # equal-frequency quantiles produce. Operates on RAW values (does its own
        # log), so `transform` is ignored here.
        raw = np.asarray(values, dtype=np.float64)
        pos = np.isfinite(raw) & (raw > 0.0)
        n_bins = int(var_cfg.get("n_bins", 10))
        clip = var_cfg.get("clip_percentiles", (0.5, 99.5))
        vp = raw[pos]
        if vp.size == 0:
            return np.full(raw.shape, -1, dtype=np.int64), np.array([0.0, 1.0])
        lo = float(np.percentile(vp, clip[0]))
        hi = float(np.percentile(vp, clip[1]))
        lo = max(lo, float(np.nextafter(0.0, 1.0)))
        if not (hi > lo):
            hi = float(vp.max())
            lo = min(lo, hi * 0.5)
        edges = np.logspace(np.log10(lo), np.log10(hi), n_bins + 1)
        # Events below/above the clipped range fall into bin 0 / n_bins-1.
        codes = np.searchsorted(edges[1:-1], raw, side="right").astype(np.int64)
        codes = np.clip(codes, 0, len(edges) - 2)
        codes[~pos] = -1
        return codes, edges

    v = _transform(values, var_cfg.get("transform"))
    finite = np.isfinite(v)

    if binning == "prespecified":
        edges = np.asarray(var_cfg["bins"], dtype=np.float64)
        codes = np.searchsorted(edges[1:-1], v, side="right").astype(np.int64)
        codes = np.clip(codes, 0, len(edges) - 2)
    elif binning == "quantile":
        n_bins = int(var_cfg.get("n_bins", 10))
        qs = np.linspace(0, 1, n_bins + 1)
        raw = np.quantile(v[finite], qs)
        edges = np.unique(raw)
        if len(edges) < 2:
            edges = np.array([v[finite].min() - 1.0, v[finite].max() + 1.0])
        codes = np.searchsorted(edges[1:-1], v, side="right").astype(np.int64)
        codes = np.clip(codes, 0, len(edges) - 2)
    else:
        raise ValueError(f"Unknown binning: {binning!r}")

    codes[~finite] = -1
    return codes, edges


def bin_centers(edges: np.ndarray) -> np.ndarray:
    return (edges[:-1] + edges[1:]) * 0.5


def n_bins_from_edges(edges: np.ndarray) -> int:
    return len(edges) - 1


# ── 1-D per-bin statistics ───────────────────────────────────────────────────


def profile_1d(
    z: np.ndarray,          # (N, D)
    codes: np.ndarray,      # (N,) int
    n_bins: int,
    compute_median: bool = False,
) -> Dict[str, np.ndarray]:
    """Vectorised per-bin stats for all D latents.

    Returns dict of arrays:
      n_events    : (n_bins,)
      mean_act    : (n_bins, D)
      std_act     : (n_bins, D)
      firing_rate : (n_bins, D)
      mean_pos_act: (n_bins, D)  mean activation | z > 0
      median_act  : (n_bins, D)  only if compute_median=True
    """
    D = z.shape[1]
    n_events   = np.zeros(n_bins, dtype=np.int64)
    mean_act   = np.full((n_bins, D), np.nan, dtype=np.float32)
    std_act    = np.full((n_bins, D), np.nan, dtype=np.float32)
    fr         = np.full((n_bins, D), np.nan, dtype=np.float32)
    mean_pos   = np.full((n_bins, D), np.nan, dtype=np.float32)
    median_act = np.full((n_bins, D), np.nan, dtype=np.float32) if compute_median else None

    for b in range(n_bins):
        mask = codes == b
        n = int(mask.sum())
        n_events[b] = n
        if n == 0:
            continue
        z_b = z[mask]                                     # (n, D)
        firing = z_b > 0                                  # (n, D)

        mean_act[b] = z_b.mean(axis=0)
        std_act[b]  = z_b.std(axis=0)
        fr[b]       = firing.mean(axis=0)

        n_firing = firing.sum(axis=0).astype(np.float32)
        mean_pos[b] = np.where(n_firing > 0,
                               (z_b * firing).sum(axis=0) / n_firing,
                               np.nan)
        if compute_median:
            median_act[b] = np.median(z_b, axis=0)

    out: Dict[str, np.ndarray] = {
        "n_events": n_events,
        "mean_act": mean_act,
        "std_act": std_act,
        "firing_rate": fr,
        "mean_pos_act": mean_pos,
    }
    if compute_median:
        out["median_act"] = median_act
    return out


# ── 2-D profile (highlighted latents only) ──────────────────────────────────


def profile_2d(
    z_hi: np.ndarray,      # (N, L)
    x_codes: np.ndarray,   # (N,)
    y_codes: np.ndarray,   # (N,)
    x_n: int,
    y_n: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean activation and firing rate in each (x_bin, y_bin) cell.

    Returns (mean_act, firing_rate, n_events) of shapes (L, x_n, y_n),
    (L, x_n, y_n), and (x_n, y_n).
    """
    L = z_hi.shape[1]
    mean_act    = np.full((L, x_n, y_n), np.nan, dtype=np.float32)
    firing_rate = np.full((L, x_n, y_n), np.nan, dtype=np.float32)
    n_events    = np.zeros((x_n, y_n), dtype=np.int64)

    for xi in range(x_n):
        xm = x_codes == xi
        for yi in range(y_n):
            mask = xm & (y_codes == yi)
            n = int(mask.sum())
            n_events[xi, yi] = n
            if n == 0:
                continue
            z_c = z_hi[mask]
            mean_act[:, xi, yi]    = z_c.mean(axis=0)
            firing_rate[:, xi, yi] = (z_c > 0).mean(axis=0)

    return mean_act, firing_rate, n_events


# ── Pattern scores ───────────────────────────────────────────────────────────


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    d = math.sqrt(float((rx ** 2).sum() * (ry ** 2).sum()))
    return float(np.dot(rx, ry) / d) if d > 1e-12 else 0.0


def compute_response_scores(
    z: np.ndarray,                              # (N, D)
    metrics: Dict[str, np.ndarray],
    profiles: Dict[str, Dict[str, np.ndarray]], # var_name → profile_1d result
    bin_info: Dict[str, Any],                   # var_name → {codes, edges, centers, n_bins}
    charge_var: str = "total_charge",
    top_k: int = 20,
    stability_min_events: int = 50,
) -> List[Dict[str, Any]]:
    D = z.shape[1]
    f_aux = metrics["f_aux"]
    q_aux = metrics["q_aux"]

    # ── clean_threshold_score ──────────────────────────────────────────────
    lo = f_aux < 0.1
    hi = f_aux >= 0.1
    mean_lo = z[lo].mean(axis=0) if lo.any() else np.zeros(D, dtype=np.float32)
    mean_hi = z[hi].mean(axis=0) if hi.any() else np.zeros(D, dtype=np.float32)
    cts = (mean_lo - mean_hi).astype(np.float64)

    # ── monotonic scores (bin-based Spearman) ─────────────────────────────
    fa_centers = bin_info["f_aux"]["centers"]
    qa_centers = bin_info["q_aux"]["centers"]
    fa_mean    = profiles["f_aux"]["mean_act"]   # (n_bins, D)
    qa_mean    = profiles["q_aux"]["mean_act"]

    ams  = np.array([_spearman(fa_centers, fa_mean[:, l]) for l in range(D)])
    qams = np.array([_spearman(qa_centers, qa_mean[:, l]) for l in range(D)])

    # ── intermediate_peak_score ────────────────────────────────────────────
    n_f = fa_mean.shape[0]
    if n_f >= 5:
        mid   = fa_mean[2 : n_f - 2]                    # middle bins
        edges_fa = np.stack([fa_mean[0], fa_mean[-1]])   # extreme-edge bins
        mid_max  = np.nanmax(mid, axis=0)
        edge_max = np.nanmax(edges_fa, axis=0)
    else:
        mid_max = edge_max = np.nanmax(fa_mean, axis=0)
    ips = (mid_max - edge_max).astype(np.float64)

    # ── charge_stability_score ─────────────────────────────────────────────
    charge_info  = bin_info[charge_var]
    c_codes      = charge_info["codes"]
    c_n          = int(charge_info["n_bins"])
    in_top       = np.zeros(D, dtype=int)
    n_valid      = 0

    for bd in range(c_n):
        m   = c_codes == bd
        z_b = z[m]
        fa  = f_aux[m]
        l_m = fa < 0.1
        h_m = fa >= 0.1
        if l_m.sum() < stability_min_events or h_m.sum() < stability_min_events:
            continue
        n_valid += 1
        ct   = z_b[l_m].mean(axis=0) - z_b[h_m].mean(axis=0)
        tidx = np.argpartition(ct, -top_k)[-top_k:]
        in_top[tidx] += 1

    css = (in_top / n_valid).astype(np.float64) if n_valid > 0 else np.zeros(D)

    # ── charge response scores (total charge Q_tot axis) ─────────────────────────
    # Symmetric to the f_aux scores but over the charge variable's bins.
    #   charge_monotonic_score (chms): Spearman of mean activation vs charge bin
    #       center — +1 fires more at high charge, -1 at low charge.
    #   charge_peak_score (chps): activation peaks at an intermediate charge level
    #       (high in middle bins, low at the extremes) — charge-band-specific latent.
    # Requires charge bins that resolve the dynamic range (use binning: log_width).
    ch_centers = bin_info[charge_var]["centers"]
    ch_mean    = profiles[charge_var]["mean_act"]   # (n_bins, D)
    chms = np.array([_spearman(ch_centers, ch_mean[:, l]) for l in range(D)])
    n_c = ch_mean.shape[0]
    if n_c >= 5:
        midc  = ch_mean[2 : n_c - 2]
        edgec = np.stack([ch_mean[0], ch_mean[-1]])
        chps  = (np.nanmax(midc, axis=0) - np.nanmax(edgec, axis=0)).astype(np.float64)
    else:
        chps = np.zeros(D, dtype=np.float64)

    rows = []
    for l in range(D):
        rows.append({
            "latent":                  l,
            "clean_threshold_score":   float(cts[l]),
            "aux_monotonic_score":     float(ams[l]),
            "q_aux_monotonic_score":   float(qams[l]),
            "intermediate_peak_score": float(ips[l]),
            "charge_stability_score":  float(css[l]),
            "charge_monotonic_score":  float(chms[l]),
            "charge_peak_score":       float(chps[l]),
        })
    return rows


def assign_pattern_label(row: Dict[str, Any]) -> str:
    cts = row["clean_threshold_score"]
    ams = row["aux_monotonic_score"]
    ips = row["intermediate_peak_score"]
    css = row["charge_stability_score"]

    if cts > 0.15:
        if css >= 0.6:
            return "response-profiled charge-stable clean feature"
        if css < 0.3:
            return "response-profiled charge-dependent clean feature"
        return "response-profiled clean-threshold feature"
    if ams > 0.5:
        return "response-profiled auxiliary-monotonic feature"
    if ams < -0.5:
        return "response-profiled clean-monotonic feature"
    if ips > 0.02:
        return "response-profiled intermediate-regime feature"
    return "unclassified"


# ── Rank stability ───────────────────────────────────────────────────────────


def compute_rank_stability(
    z: np.ndarray,
    metrics: Dict[str, np.ndarray],
    charge_codes: np.ndarray,
    charge_n_bins: int,
    top_k: int = 20,
    min_events: int = 20,
) -> List[Dict[str, Any]]:
    """Top-k clean-threshold latents per charge bin, for stability inspection."""
    f_aux = metrics["f_aux"]
    rows = []
    for b in range(charge_n_bins):
        mask = charge_codes == b
        z_b  = z[mask]
        fa   = f_aux[mask]
        lo, hi = fa < 0.1, fa >= 0.1
        if lo.sum() < min_events or hi.sum() < min_events:
            continue
        ct   = z_b[lo].mean(axis=0) - z_b[hi].mean(axis=0)
        idxs = np.argsort(ct)[::-1][:top_k]
        for rank, latent in enumerate(idxs.tolist(), start=1):
            rows.append({
                "charge_bin":  b,
                "rank":        rank,
                "latent":      latent,
                "ct_score":    float(ct[latent]),
                "n_lo":        int(lo.sum()),
                "n_hi":        int(hi.sum()),
            })
    return rows


# ── Main entry ───────────────────────────────────────────────────────────────


def run_response_profile(
    z: np.ndarray,
    metrics: Dict[str, np.ndarray],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run the full response-profiling pipeline.

    Returns a result dict used by the runner for IO and plotting.
    """
    variables    = cfg["variables"]
    highlighted  = [int(l) for l in cfg.get("highlighted_latents", [])]
    stability    = cfg.get("stability", {})
    top_k        = int(cfg.get("rank_latents", {}).get("top_k", 20))

    # ── 1. Bins for each variable ──────────────────────────────────────────
    bin_info: Dict[str, Any] = {}
    for var in variables:
        name = var["name"]
        codes, edges = compute_bins(var, metrics[name])
        ctrs = bin_centers(edges)
        bin_info[name] = {
            "codes":  codes,
            "edges":  edges,
            "centers": ctrs,
            "n_bins":  len(ctrs),
            "cfg":     var,
        }

    # ── 2. 1-D profiles for all latents ───────────────────────────────────
    profiles: Dict[str, Dict[str, np.ndarray]] = {}
    for var in variables:
        name = var["name"]
        info = bin_info[name]
        profiles[name] = profile_1d(z, info["codes"], info["n_bins"],
                                     compute_median=False)

    # ── 3. 1-D profiles for highlighted latents (with median) ─────────────
    hi_valid  = [l for l in highlighted if 0 <= l < z.shape[1]]
    z_hi      = z[:, hi_valid] if hi_valid else z[:, :0]
    hi_profiles: Dict[str, Dict[str, np.ndarray]] = {}
    for var in variables:
        name = var["name"]
        info = bin_info[name]
        hi_profiles[name] = profile_1d(z_hi, info["codes"], info["n_bins"],
                                        compute_median=True)

    # ── 4. Response scores and pattern labels ─────────────────────────────
    charge_var = _find_charge_var(variables)
    score_rows = compute_response_scores(
        z, metrics, profiles, bin_info,
        charge_var=charge_var,
        top_k=top_k,
    )
    for row in score_rows:
        row["pattern_label"] = assign_pattern_label(row)

    # ── 5. 2-D profiles for highlighted latents ───────────────────────────
    two_d: List[Dict[str, Any]] = []
    for td in cfg.get("two_dimensional_profiles", []):
        xn, yn = td["x"], td["y"]
        if xn not in bin_info or yn not in bin_info:
            continue
        td_latents = [int(l) for l in td.get("highlighted_latents", highlighted)]
        local_idx  = [i for i, l in enumerate(hi_valid) if l in td_latents]
        z_td       = z_hi[:, local_idx] if local_idx else z_hi[:, :0]
        ids_td     = [hi_valid[i] for i in local_idx]
        xi = bin_info[xn]
        yi = bin_info[yn]
        mean_g, fr_g, cnt_g = profile_2d(
            z_td, xi["codes"], yi["codes"], xi["n_bins"], yi["n_bins"]
        )
        two_d.append({
            "x_var":        xn,
            "y_var":        yn,
            "latent_ids":   ids_td,
            "x_centers":    xi["centers"],
            "y_centers":    yi["centers"],
            "x_cfg":        xi["cfg"],
            "y_cfg":        yi["cfg"],
            "mean_act":     mean_g,   # (L, x_n, y_n)
            "firing_rate":  fr_g,
            "n_events":     cnt_g,
        })

    # ── 6. Rank stability ─────────────────────────────────────────────────
    rank_stab: List[Dict] = []
    if stability.get("compute_rank_stability_across_bins", False):
        ci = bin_info[charge_var]
        rank_stab = compute_rank_stability(
            z, metrics, ci["codes"], ci["n_bins"],
            top_k=int(stability.get("top_k_per_bin", top_k)),
        )

    return {
        "bin_info":          bin_info,
        "profiles":          profiles,
        "hi_profiles":       hi_profiles,
        "hi_valid":          hi_valid,
        "score_rows":        score_rows,
        "two_d":             two_d,
        "rank_stability":    rank_stab,
        "charge_var":        charge_var,
    }


def _find_charge_var(variables: List[Dict]) -> str:
    for v in variables:
        if v["name"] == "total_charge":
            return "total_charge"
    for v in variables:
        if v.get("binning") == "quantile":
            return v["name"]
    return variables[0]["name"]
