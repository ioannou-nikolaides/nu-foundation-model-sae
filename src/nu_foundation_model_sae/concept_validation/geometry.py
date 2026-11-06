"""Detector-geometry event features for IceCube SAE concept validation.

The model never sees DOM coordinates directly, only a `sensor_id` channel. The
IceCube dataset encodes pulse features as ``x[..., :] = [time, charge, auxiliary,
sensor_id+1]`` (see ``polarbert.icecube_dataset.IceCubeDataset``), so the integer
sensor id is recovered as ``round(float64(x[..., 3]) - 1)`` and looked up against the
Kaggle ``sensor_geometry.csv`` (5160 DOMs, 86 strings of 60 DOMs each) to obtain
each pulse's (x, y, z). From those we form charge-weighted, per-event geometry
features (centroids, spreads, regional charge fractions, per-string charge
distribution) that mirror how a physicist would summarise *where in the detector*
an event deposited its light.

These features are the substrate for the geometry association-step and response-
profiling experiments (Appendix B.4). They address whether the SAE represents
detector geometry.

All functions are vectorised over a batch and share the charge inversion used by
:func:`nu_foundation_model_sae.data.batch_auxiliary_metrics`, so a
single backbone pass can emit activations + auxiliary metrics + geometry metrics
that are guaranteed event-aligned (the activation cache stores only auxiliary
metrics, so geometry runs recompute from raw pulses in one pass).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..data import raw_charge_from_feature

# Kaggle IceCube geometry: 86 strings x 60 DOMs = 5160 sensors. Strings are laid
# out contiguously in sensor_id, so string = sensor_id // 60 (verified: every DOM
# on a string shares (x, y) exactly). The 8 DeepCore strings are the last 8 string
# indices (78..85), which sit at small radius near the detector centre.
DOMS_PER_STRING = 60
N_STRINGS = 86
N_DEEPCORE_STRINGS = 8


@dataclass
class DetectorGeometry:
    """Per-sensor positions and derived per-DOM region masks.

    Arrays are indexed by ``sensor_id`` (0..n_sensors-1). ``z_split`` /
    ``r_split`` define the top/bottom and inner/outer DOM partitions used for the
    regional charge fractions; both default to the median over all DOMs so the
    partitions are data-driven and detector-centred.
    """

    sensor_x: np.ndarray
    sensor_y: np.ndarray
    sensor_z: np.ndarray
    sensor_r: np.ndarray
    string_id: np.ndarray        # (n_sensors,) 0-indexed string per sensor
    deepcore_mask: np.ndarray    # (n_sensors,) bool
    n_strings: int
    z_split: float
    r_split: float

    @property
    def n_sensors(self) -> int:
        return int(self.sensor_x.shape[0])

    @classmethod
    def from_csv(
        cls,
        path: Path | str,
        doms_per_string: int = DOMS_PER_STRING,
        z_split: float | str = "median",
        r_split: float | str = "median",
        deepcore_strings: Optional[Sequence[int]] = None,
        deepcore_sensor_ids: Optional[Sequence[int]] = None,
    ) -> "DetectorGeometry":
        """Load ``sensor_geometry.csv`` (columns: sensor_id, x, y, z).

        DeepCore definition (configurable, in priority order):
          1. ``deepcore_sensor_ids`` — explicit sensor id list;
          2. ``deepcore_strings`` — explicit 0-indexed string list;
          3. default — the last ``N_DEEPCORE_STRINGS`` strings (78..85), which are
             the physical DeepCore infill strings at small radius.

        Note: the default uses the standard Kaggle string ordering. If a future
        dataset reorders sensors, pass an explicit ``deepcore_strings`` /
        ``deepcore_sensor_ids`` list in the config instead of relying on it.
        """
        arr = np.genfromtxt(str(path), delimiter=",", skip_header=1)
        order = np.argsort(arr[:, 0].astype(np.int64))
        arr = arr[order]
        sensor_x = arr[:, 1].astype(np.float64)
        sensor_y = arr[:, 2].astype(np.float64)
        sensor_z = arr[:, 3].astype(np.float64)
        sensor_r = np.sqrt(sensor_x ** 2 + sensor_y ** 2)
        n_sensors = sensor_x.shape[0]

        string_id = (np.arange(n_sensors) // int(doms_per_string)).astype(np.int64)
        n_strings = int(string_id.max()) + 1

        deepcore_mask = np.zeros(n_sensors, dtype=bool)
        if deepcore_sensor_ids is not None:
            ids = np.asarray(list(deepcore_sensor_ids), dtype=np.int64)
            deepcore_mask[ids[(ids >= 0) & (ids < n_sensors)]] = True
        elif deepcore_strings is not None:
            dc = set(int(s) for s in deepcore_strings)
            deepcore_mask = np.isin(string_id, list(dc))
        else:
            dc_first = max(0, n_strings - N_DEEPCORE_STRINGS)
            deepcore_mask = string_id >= dc_first

        z_val = float(np.median(sensor_z)) if z_split == "median" else float(z_split)
        r_val = float(np.median(sensor_r)) if r_split == "median" else float(r_split)

        return cls(
            sensor_x=sensor_x, sensor_y=sensor_y, sensor_z=sensor_z, sensor_r=sensor_r,
            string_id=string_id, deepcore_mask=deepcore_mask, n_strings=n_strings,
            z_split=z_val, r_split=r_val,
        )

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], sensor_geometry_path: Path | str) -> "DetectorGeometry":
        geo_cfg = cfg.get("geometry", {}) or {}
        return cls.from_csv(
            sensor_geometry_path,
            doms_per_string=int(geo_cfg.get("doms_per_string", DOMS_PER_STRING)),
            z_split=geo_cfg.get("z_split", "median"),
            r_split=geo_cfg.get("r_split", "median"),
            deepcore_strings=geo_cfg.get("deepcore_strings"),
            deepcore_sensor_ids=geo_cfg.get("deepcore_sensor_ids"),
        )


# Geometry feature keys produced per event (stable order for documentation/tests).
GEOMETRY_KEYS: List[str] = [
    "x_c", "y_c", "z_c", "r_c", "phi_c",
    "z_spread", "r_spread", "xyz_spread",
    "top_charge_fraction", "bottom_charge_fraction",
    "inner_charge_fraction", "outer_charge_fraction",
    "deepcore_charge_fraction",
    "max_string_charge_fraction", "n_hit_strings", "charge_entropy_over_strings",
]


def batch_geometry_metrics(
    x: np.ndarray,
    lengths: np.ndarray,
    geo: DetectorGeometry,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    """Per-event charge-weighted detector-geometry features for one batch.

    ``x`` is ``(batch, seq_len, 4)`` raw pulse features; padded positions
    (index >= length) and zero-charge pulses contribute nothing because charge is
    masked to the valid window. Returns a dict of ``(batch,)`` float32 arrays
    keyed by :data:`GEOMETRY_KEYS`.
    """
    bsz, seq_len, _ = x.shape
    positions = np.arange(seq_len)[None, :]
    valid = positions < lengths[:, None]                       # (bsz, seq)

    charge = (raw_charge_from_feature(x[:, :, 1]) * valid).astype(np.float64)
    # Channel 3 may be float16; subtracting 1 in float16 is lossy above 2048.
    sensor_id = np.rint(np.asarray(x[:, :, 3], dtype=np.float64) - 1.0).astype(np.int64)
    sensor_id = np.clip(sensor_id, 0, geo.n_sensors - 1)       # padded -> 0 (charge 0)

    px = geo.sensor_x[sensor_id]
    py = geo.sensor_y[sensor_id]
    pz = geo.sensor_z[sensor_id]
    pr = geo.sensor_r[sensor_id]

    qsum = charge.sum(axis=1)
    qden = np.maximum(qsum, eps)

    x_c = (charge * px).sum(1) / qden
    y_c = (charge * py).sum(1) / qden
    z_c = (charge * pz).sum(1) / qden
    r_c = np.sqrt(x_c ** 2 + y_c ** 2)
    phi_c = np.arctan2(y_c, x_c)                               # azimuthal angle of centroid, [-pi, pi]
    r_mean = (charge * pr).sum(1) / qden                       # mean DOM radius (for spread)

    z_spread = np.sqrt(np.maximum((charge * (pz - z_c[:, None]) ** 2).sum(1) / qden, 0.0))
    r_spread = np.sqrt(np.maximum((charge * (pr - r_mean[:, None]) ** 2).sum(1) / qden, 0.0))
    d2 = (px - x_c[:, None]) ** 2 + (py - y_c[:, None]) ** 2 + (pz - z_c[:, None]) ** 2
    xyz_spread = np.sqrt(np.maximum((charge * d2).sum(1) / qden, 0.0))

    top = pz >= geo.z_split
    inner = pr <= geo.r_split
    top_charge_fraction = (charge * top).sum(1) / qden
    inner_charge_fraction = (charge * inner).sum(1) / qden
    bottom_charge_fraction = 1.0 - top_charge_fraction
    outer_charge_fraction = 1.0 - inner_charge_fraction
    deepcore_charge_fraction = (charge * geo.deepcore_mask[sensor_id]).sum(1) / qden

    # Per-event per-string charge via scatter-add, then per-string fractions.
    string_of_pulse = geo.string_id[sensor_id]                 # (bsz, seq)
    string_charge = np.zeros((bsz, geo.n_strings), dtype=np.float64)
    ev_idx = np.repeat(np.arange(bsz), seq_len)
    np.add.at(string_charge, (ev_idx, string_of_pulse.ravel()), charge.ravel())
    string_frac = string_charge / qden[:, None]
    max_string_charge_fraction = string_frac.max(axis=1)
    n_hit_strings = (string_charge > 0).sum(axis=1).astype(np.float64)
    # Shannon entropy of the per-string charge distribution (nats); 0 for a single
    # hit string, log(n_hit_strings) for a perfectly spread event.
    with np.errstate(divide="ignore", invalid="ignore"):
        contrib = np.where(string_frac > 0, string_frac * np.log(string_frac + eps), 0.0)
    charge_entropy_over_strings = -contrib.sum(axis=1)

    out = {
        "x_c": x_c, "y_c": y_c, "z_c": z_c, "r_c": r_c, "phi_c": phi_c,
        "z_spread": z_spread, "r_spread": r_spread, "xyz_spread": xyz_spread,
        "top_charge_fraction": top_charge_fraction,
        "bottom_charge_fraction": bottom_charge_fraction,
        "inner_charge_fraction": inner_charge_fraction,
        "outer_charge_fraction": outer_charge_fraction,
        "deepcore_charge_fraction": deepcore_charge_fraction,
        "max_string_charge_fraction": max_string_charge_fraction,
        "n_hit_strings": n_hit_strings,
        "charge_entropy_over_strings": charge_entropy_over_strings,
    }
    return {k: v.astype(np.float32) for k, v in out.items()}


def percentile_masks(
    values: np.ndarray,
    positive_percentile_min: Optional[float] = None,
    negative_percentile_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top/bottom percentile contrast on a continuous variable.

    ``positive`` = events at/above the ``positive_percentile_min`` quantile (e.g.
    0.80 -> top 20%); ``negative`` = events at/below ``negative_percentile_max``
    (e.g. 0.20 -> bottom 20%). Thresholds are computed over finite values only.
    """
    finite = np.isfinite(values)
    positive = np.zeros(values.shape, dtype=bool)
    negative = np.zeros(values.shape, dtype=bool)
    if finite.sum() == 0:
        return positive, negative
    v = values[finite]
    if positive_percentile_min is not None:
        thr_hi = float(np.quantile(v, float(positive_percentile_min)))
        positive = finite & (values >= thr_hi)
    if negative_percentile_max is not None:
        thr_lo = float(np.quantile(v, float(negative_percentile_max)))
        negative = finite & (values <= thr_lo)
    # Disjointness guard if the percentile windows overlap (degenerate data).
    overlap = positive & negative
    if overlap.any():
        negative = negative & ~overlap
    return positive, negative
