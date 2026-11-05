"""Hard-criterion unit tests for the morphology features.

Two synthetic-physics checks (task spec) plus a NaN-safety check. The check
functions are importable so the criterion driver can invoke them and raise
``SystemExit`` before any concurrent submission (they raise ``AssertionError`` on
failure, which the driver converts to ``SystemExit``).
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from nu_foundation_model_sae.concept_validation.geometry import DetectorGeometry
from nu_foundation_model_sae.concept_validation.morphology import (
    TIME_SCALE_NS,
    batch_morphology_metrics,
)


def _make_geometry(positions: np.ndarray, doms_per_string: int = 5) -> DetectorGeometry:
    """Build a synthetic DetectorGeometry from explicit (n_sensors, 3) positions.

    Sensors are chunked into strings of ``doms_per_string`` so a handful of hit
    sensors spans >= 3 strings (satisfying the precut in the tests).
    """
    positions = np.asarray(positions, dtype=np.float64)
    n = positions.shape[0]
    sx, sy, sz = positions[:, 0], positions[:, 1], positions[:, 2]
    sr = np.sqrt(sx ** 2 + sy ** 2)
    string_id = (np.arange(n) // int(doms_per_string)).astype(np.int64)
    return DetectorGeometry(
        sensor_x=sx, sensor_y=sy, sensor_z=sz, sensor_r=sr,
        string_id=string_id, deepcore_mask=np.zeros(n, dtype=bool),
        n_strings=int(string_id.max()) + 1,
        z_split=float(np.median(sz)), r_split=float(np.median(sr)),
    )


def _make_batch(pulses: Sequence[Tuple[int, float, float]], seq_len: int) -> Tuple[np.ndarray, np.ndarray]:
    """One event of ``(sensor_id, t_ns, charge)`` pulses -> (x[1,seq,4], length).

    Encodes the dataset preprocessing exactly: time (raw_ns-1e4)/3e4, charge
    log10(q)/3, auxiliary raw-0.5 (=-0.5 for non-aux), channel 3 = sensor_id+1.
    """
    x = np.zeros((1, seq_len, 4), dtype=np.float32)
    for i, (sid, t_ns, q) in enumerate(pulses):
        x[0, i, 0] = (t_ns - 1.0e4) / TIME_SCALE_NS
        x[0, i, 1] = np.log10(max(q, 1e-12)) / 3.0
        x[0, i, 2] = -0.5  # non-auxiliary (raw==0 -> raw-0.5)
        x[0, i, 3] = sid + 1
    lengths = np.array([len(pulses)], dtype=np.int64)
    return x, lengths


def check_straight_line_speed() -> None:
    """Straight-line event at |v| = 0.3 m/ns -> recover |v| within 5%, L >= 0.95."""
    speed = 0.3  # m/ns
    d_hat = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    n = 12
    s = np.arange(n) * 10.0                      # arc-length along the line (m)
    positions = s[:, None] * d_hat[None, :]      # (n,3)
    t_ns = 1.0e4 + s / speed                     # r = r0 + v t exactly
    geo = _make_geometry(positions, doms_per_string=4)  # 12 sensors -> 3 strings
    pulses = [(k, float(t_ns[k]), 1.0) for k in range(n)]
    x, lengths = _make_batch(pulses, seq_len=n)
    m = batch_morphology_metrics(x, lengths, geo)
    assert bool(m["precut_pass"][0]), "straight-line event must pass the precut"
    v = float(m["linefit_speed"][0])
    L = float(m["linearity"][0])
    assert abs(v - speed) / speed <= 0.05, f"linefit_speed {v:.4f} not within 5% of {speed}"
    assert L >= 0.95, f"linearity {L:.4f} < 0.95 for a straight line"


def check_isotropic_burst() -> None:
    """Isotropic point burst -> |v| <= 0.02 m/ns, L within 0.33 +/- 0.05.

    Face points (+/-R on each axis) and cube corners (+/-a) give an isotropic
    charge-weighted covariance (L = 1/3). Times grow with radius (a spherical
    wavefront), which by symmetry leaves cov(t, position) = 0 so the line fit
    recovers |v| ~ 0 through the genuine regression path (not the var_t guard).
    """
    R, a = 100.0, 50.0
    faces = [(R, 0, 0), (-R, 0, 0), (0, R, 0), (0, -R, 0), (0, 0, R), (0, 0, -R)]
    corners = [(sx * a, sy * a, sz * a) for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    positions = np.array(faces + corners, dtype=np.float64)     # 14 sensors
    radius = np.linalg.norm(positions, axis=1)
    t_ns = 1.0e4 + radius * 5.0                                 # wavefront: t ~ |r|
    geo = _make_geometry(positions, doms_per_string=5)          # 14 -> 3 strings
    pulses = [(k, float(t_ns[k]), 1.0) for k in range(positions.shape[0])]
    x, lengths = _make_batch(pulses, seq_len=positions.shape[0])
    m = batch_morphology_metrics(x, lengths, geo)
    assert bool(m["precut_pass"][0]), "burst event must pass the precut"
    v = float(m["linefit_speed"][0])
    L = float(m["linearity"][0])
    assert v <= 0.02, f"linefit_speed {v:.4f} > 0.02 for an isotropic burst"
    assert abs(L - 1.0 / 3.0) <= 0.05, f"linearity {L:.4f} not within 0.33 +/- 0.05"


def check_no_nans_and_precut_masking() -> None:
    """Random valid events: precut-pass rows have finite features, fail rows NaN."""
    rng = np.random.default_rng(0)
    n_sensors = 300
    positions = rng.normal(0.0, 200.0, size=(n_sensors, 3))
    geo = _make_geometry(positions, doms_per_string=10)
    bsz, seq_len = 64, 40
    x = np.zeros((bsz, seq_len, 4), dtype=np.float32)
    lengths = rng.integers(3, seq_len, size=bsz)
    for e in range(bsz):
        n = int(lengths[e])
        sids = rng.integers(0, n_sensors, size=n)
        x[e, :n, 0] = (1.0e4 + rng.uniform(0, 3000, n) - 1.0e4) / TIME_SCALE_NS
        x[e, :n, 1] = np.log10(rng.uniform(0.5, 20.0, n)) / 3.0
        x[e, :n, 2] = -0.5
        x[e, :n, 3] = sids + 1
    m = batch_morphology_metrics(x, lengths, geo)
    passed = m["precut_pass"]
    for key in ("linefit_speed", "linearity", "t_extent", "top5_charge_frac", "z_rms"):
        vals = m[key]
        assert np.all(np.isfinite(vals[passed])), f"NaN in {key} on precut-passing events"
        assert np.all(np.isnan(vals[~passed])), f"non-NaN {key} on precut-failing events"


def run_all_criterions() -> None:
    """Run every hard-criterion check; raise on the first failure (driver entry point)."""
    check_straight_line_speed()
    check_isotropic_burst()
    check_no_nans_and_precut_masking()


# --- pytest wrappers -------------------------------------------------------
def test_straight_line_speed() -> None:
    check_straight_line_speed()


def test_isotropic_burst() -> None:
    check_isotropic_burst()


def test_no_nans_and_precut_masking() -> None:
    check_no_nans_and_precut_masking()
