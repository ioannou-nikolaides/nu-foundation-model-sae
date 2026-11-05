"""Per-event light-morphology & depth-profile features for IceCube SAE concept
validation (of the morphology / zenith / ice-depth tracks).

These sit alongside :mod:`geometry` and reuse exactly the same substrate: the
model sees only ``x[..., :] = [time, charge, auxiliary, sensor_id+1]`` (see
``polarbert.icecube_dataset.IceCubeDataset``), so per-pulse (x, y, z) is
recovered by ``round(float64(sensor_id+1) - 1)`` looked up against
``sensor_geometry.csv`` via :class:`~.geometry.DetectorGeometry`. From the raw
pulses we form charge-weighted, per-event morphology summaries a physicist would
use to describe *the shape and timing* of the light deposit (how eloncriteriond,
how fast the light front moves, how spread in time, how concentrated the charge).

Unlike the auxiliary/geometry features, these use **non-auxiliary pulses only**
(``x[..., 2] <= 0`` for valid positions; the dataset stores auxiliary as
``raw - 0.5`` so raw==1 -> feature > 0). Auxiliary hits are late-window,
low-quality DOM launches that would bias a line/timing fit, so every quantity
here is computed on the HLC-like non-aux subset and charge-weighted by the
inverted charge ``10**(3 * charge_feature)``.

Time is inverted to nanoseconds via ``t_ns = time_feature * 3e4`` (the dataset
stores ``(raw_ns - 1e4) / 3e4``; the additive offset cancels in every
centred/differenced quantity below, so it is not added back). Positions are in
metres. Hence ``linefit_speed`` is in m/ns.

Features (5), each NaN unless the event passes the quality precut
(``>= min_hit_doms`` distinct non-aux DOMs hit AND ``>= min_hit_strings``
distinct strings hit):

    linefit_speed     |v| of the charge-weighted least-squares line fit
                      r_i ~= r0 + v * t_i (closed form, per axis).
    linearity         L = lambda1 / (lambda1+lambda2+lambda3), eigenvalues of
                      the charge-weighted 3x3 spatial covariance (1 = a line,
                      1/3 = isotropic).
    t_extent          t90 - t10, charge-weighted time quantiles (ns).
    top5_charge_frac  charge fraction carried by the 5 highest-charge DOMs.
    z_rms             charge-weighted RMS of pulse z about the (non-aux)
                      charge-weighted mean z_c (metres).

The module never touches the backbone; a single raw-pulse pass emits these
event-aligned with activations/auxiliary/geometry (the activation cache stores
only auxiliary metrics, so morphology recomputes from raw pulses in one pass,
mirroring :func:`~.geometry.batch_geometry_metrics`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from ..data import raw_charge_from_feature
from .geometry import DetectorGeometry

# Dataset preprocessing: time_feature = (raw_ns - 1e4) / 3e4  (icecube_dataset.py).
# Only the scale matters here; the 1e4 offset cancels in every centred quantity.
TIME_SCALE_NS = 3.0e4

# Quality precut defaults (task ): >= 8 non-aux DOMs hit AND >= 3 strings.
DEFAULT_MIN_HIT_DOMS = 8
DEFAULT_MIN_HIT_STRINGS = 3

# The 5 morphology feature keys (stable order for documentation/tests).
MORPHOLOGY_KEYS: List[str] = [
    "linefit_speed", "linearity", "t_extent", "top5_charge_frac", "z_rms",
]


def _weighted_time_quantiles(
    t: np.ndarray, w: np.ndarray, valid: np.ndarray, quantiles: Tuple[float, ...],
) -> np.ndarray:
    """Charge-weighted time quantiles per event.

    ``t``/``w`` are ``(bsz, seq)`` non-aux times (ns) and charge weights (already
    zeroed outside the valid/non-aux window). Returns ``(bsz, len(quantiles))``.
    Rows with no charge yield NaN. Uses the standard cumulative-weight step
    interpolation (linear between the two bracketing pulses).
    """
    bsz, seq = t.shape
    out = np.full((bsz, len(quantiles)), np.nan, dtype=np.float64)
    # Sort each event's pulses by time; invalid pulses have w=0 so they never
    # affect the weighted CDF, but push them to the end via a +inf time key.
    t_key = np.where(valid & (w > 0), t, np.inf)
    order = np.argsort(t_key, axis=1, kind="stable")
    t_sorted = np.take_along_axis(t, order, axis=1)
    w_sorted = np.take_along_axis(np.where(valid, w, 0.0), order, axis=1)
    wsum = w_sorted.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cw = np.cumsum(w_sorted, axis=1)
        # Midpoint plotting positions in [0,1]: (cw - 0.5 w) / wsum.
        pp = (cw - 0.5 * w_sorted) / wsum[:, None]
    for ev in range(bsz):
        if not np.isfinite(wsum[ev]) or wsum[ev] <= 0:
            continue
        m = w_sorted[ev] > 0
        if m.sum() == 1:
            out[ev, :] = t_sorted[ev, m][0]
            continue
        out[ev, :] = np.interp(quantiles, pp[ev, m], t_sorted[ev, m])
    return out


def batch_morphology_metrics(
    x: np.ndarray,
    lengths: np.ndarray,
    geo: DetectorGeometry,
    min_hit_doms: int = DEFAULT_MIN_HIT_DOMS,
    min_hit_strings: int = DEFAULT_MIN_HIT_STRINGS,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Per-event charge-weighted morphology features for one batch.

    ``x`` is ``(batch, seq_len, 4)`` raw pulse features. Returns a dict of
    ``(batch,)`` float32 arrays: the 5 :data:`MORPHOLOGY_KEYS` (NaN where the
    precut fails) plus ``precut_pass`` (bool), ``n_hit_doms`` and
    ``n_hit_strings`` (float32, for reporting the precut pass fraction).
    """
    bsz, seq_len, _ = x.shape
    positions = np.arange(seq_len)[None, :]
    valid = positions < lengths[:, None]                       # (bsz, seq)
    # Non-auxiliary hits only: dataset stores auxiliary as raw-0.5, so raw==1
    # (an aux launch) -> feature > 0; keep feature <= 0 within the valid window.
    non_aux = valid & (x[:, :, 2] <= 0.0)

    charge = (raw_charge_from_feature(x[:, :, 1]) * non_aux).astype(np.float64)
    t_ns = (x[:, :, 0].astype(np.float64)) * TIME_SCALE_NS      # offset cancels

    # Channel 3 may be float16; subtracting 1 in float16 is lossy above 2048.
    sensor_id = np.rint(np.asarray(x[:, :, 3], dtype=np.float64) - 1.0).astype(np.int64)
    sensor_id = np.clip(sensor_id, 0, geo.n_sensors - 1)       # out-of-range only padded (charge 0)
    px = geo.sensor_x[sensor_id]
    py = geo.sensor_y[sensor_id]
    pz = geo.sensor_z[sensor_id]
    string_of_pulse = geo.string_id[sensor_id]

    # --- Precut: distinct non-aux DOMs hit and distinct strings hit ----------
    ev_idx = np.repeat(np.arange(bsz), seq_len)
    dom_charge = np.zeros((bsz, geo.n_sensors), dtype=np.float64)
    np.add.at(dom_charge, (ev_idx, sensor_id.ravel()), charge.ravel())
    string_charge = np.zeros((bsz, geo.n_strings), dtype=np.float64)
    np.add.at(string_charge, (ev_idx, string_of_pulse.ravel()), charge.ravel())
    n_hit_doms = (dom_charge > 0).sum(axis=1).astype(np.float64)
    n_hit_strings = (string_charge > 0).sum(axis=1).astype(np.float64)
    precut_pass = (n_hit_doms >= float(min_hit_doms)) & (n_hit_strings >= float(min_hit_strings))

    qsum = charge.sum(axis=1)
    qden = np.maximum(qsum, eps)
    w = charge / qden[:, None]                                  # normalized weights

    # --- Charge-weighted spatial means & covariance (for linearity, z_rms) ---
    x_c = (w * px).sum(1)
    y_c = (w * py).sum(1)
    z_c = (w * pz).sum(1)
    dx = px - x_c[:, None]
    dy = py - y_c[:, None]
    dz = pz - z_c[:, None]
    Cxx = (w * dx * dx).sum(1)
    Cyy = (w * dy * dy).sum(1)
    Czz = (w * dz * dz).sum(1)
    Cxy = (w * dx * dy).sum(1)
    Cxz = (w * dx * dz).sum(1)
    Cyz = (w * dy * dz).sum(1)
    cov = np.empty((bsz, 3, 3), dtype=np.float64)
    cov[:, 0, 0] = Cxx; cov[:, 1, 1] = Cyy; cov[:, 2, 2] = Czz
    cov[:, 0, 1] = cov[:, 1, 0] = Cxy
    cov[:, 0, 2] = cov[:, 2, 0] = Cxz
    cov[:, 1, 2] = cov[:, 2, 1] = Cyz
    trace = Cxx + Cyy + Czz
    eig = np.linalg.eigvalsh(cov)                              # ascending, (bsz,3)
    lam1 = eig[:, -1]
    with np.errstate(invalid="ignore", divide="ignore"):
        linearity = np.where(trace > eps, lam1 / trace, np.nan)
    z_rms = np.sqrt(np.maximum(Czz, 0.0))

    # --- linefit_speed: closed-form weighted regression of each axis on t ----
    t_mean = (w * t_ns).sum(1)
    dt = t_ns - t_mean[:, None]
    var_t = (w * dt * dt).sum(1)
    cov_tx = (w * dt * dx).sum(1)
    cov_ty = (w * dt * dy).sum(1)
    cov_tz = (w * dt * dz).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        vx = np.where(var_t > eps, cov_tx / var_t, 0.0)
        vy = np.where(var_t > eps, cov_ty / var_t, 0.0)
        vz = np.where(var_t > eps, cov_tz / var_t, 0.0)
    linefit_speed = np.sqrt(vx * vx + vy * vy + vz * vz)

    # --- t_extent = t90 - t10 (charge-weighted) ------------------------------
    tq = _weighted_time_quantiles(t_ns, charge, non_aux, (0.10, 0.90))
    t_extent = tq[:, 1] - tq[:, 0]

    # --- top5_charge_frac: 5 highest-charge DOMs / total non-aux charge ------
    if geo.n_sensors >= 5:
        top5 = np.partition(dom_charge, geo.n_sensors - 5, axis=1)[:, -5:].sum(1)
    else:
        top5 = dom_charge.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        top5_charge_frac = np.where(qsum > eps, top5 / qden, np.nan)

    out = {
        "linefit_speed": linefit_speed,
        "linearity": linearity,
        "t_extent": t_extent,
        "top5_charge_frac": top5_charge_frac,
        "z_rms": z_rms,
    }
    # Mask features to NaN on precut-failing events (they are excluded downstream;
    # the precut pass fraction per split is reported from ``precut_pass``).
    fail = ~precut_pass
    result: Dict[str, np.ndarray] = {}
    for key, value in out.items():
        v = value.astype(np.float64).copy()
        v[fail] = np.nan
        result[key] = v.astype(np.float32)
    result["precut_pass"] = precut_pass
    result["n_hit_doms"] = n_hit_doms.astype(np.float32)
    result["n_hit_strings"] = n_hit_strings.astype(np.float32)
    return result
