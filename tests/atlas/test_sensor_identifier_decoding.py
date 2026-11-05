"""Regression tests for float16 sensor-id decoding."""

from __future__ import annotations

import numpy as np


def test_float16_sensor_id_decode_promotes_before_subtracting() -> None:
    """Promotion fixes arithmetic loss; stored float16 quantisation remains."""
    n_sensors = 5160
    ids = np.array([0, 5, 2047, 2048, 3000, 4095, 4096, 5000, 5159], dtype=np.int64)
    x = np.zeros((1, ids.size, 4), dtype=np.float16)
    x[0, :, 3] = (ids + 1).astype(np.float16)

    naive = np.rint(x[:, :, 3] - 1.0).astype(np.int64).ravel()
    assert np.any(naive[ids > 2048] != ids[ids > 2048])

    decoded = np.rint(np.asarray(x[:, :, 3], dtype=np.float64) - 1.0).astype(np.int64)
    decoded = np.clip(decoded, 0, n_sensors - 1).ravel()

    stored = (ids + 1).astype(np.float16).astype(np.float64)
    exactly_stored = stored == (ids + 1).astype(np.float64)
    assert np.array_equal(decoded[exactly_stored], ids[exactly_stored])

    # Some high ids are already quantised in storage; downstream code can only
    # decode within the float16 spacing of the stored regime.
    encoded = ids + 1
    step = np.where(encoded <= 2048, 1, np.where(encoded < 4096, 2, 4))
    assert np.all(np.abs(decoded - ids) <= step)
    assert np.all((decoded >= 0) & (decoded < n_sensors))
