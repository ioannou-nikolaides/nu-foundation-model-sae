"""Cut definitions for association-step (candidate ranking) experiments."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


SUPPORTED_FIELDS = (
    "f_aux", "q_aux", "n_pulses", "n_aux", "n_non_aux", "total_charge",
    "zenith", "cos_zenith", "abs_cos_zenith", "azimuth", "delta_psi",
    # morphology features (linear-probe baseline comparison, class cuts and matching).
    "linefit_speed", "linearity", "t_extent", "top5_charge_frac", "z_rms",
    "precut_pass",  # float 0/1; use precut_pass_min: 0.5 to restrict to passing events.
    # Geometry centroids (depth / radial / azimuth-sector class cuts).
    "z_c", "r_c", "phi_c",
)


def mask_from_cuts(metrics: Dict[str, np.ndarray], cuts: Dict[str, Any]) -> np.ndarray:
    """Build a boolean mask from `{field}_min` and `{field}_max` cut keys."""
    mask = np.ones_like(metrics["f_aux"], dtype=bool)
    for field in SUPPORTED_FIELDS:
        if field not in metrics:
            continue
        values = metrics[field]
        if f"{field}_min" in cuts:
            mask &= values > float(cuts[f"{field}_min"])
        if f"{field}_max" in cuts:
            mask &= values < float(cuts[f"{field}_max"])
    return mask


def concept_masks(metrics: Dict[str, np.ndarray], concept: Dict[str, Any]) -> Tuple[str, str, np.ndarray, np.ndarray]:
    """Return positive/negative names and masks from a concept config."""
    positive_cfg = concept["positive"]
    negative_cfg = concept["negative"]
    return (
        str(positive_cfg.get("name", "positive")),
        str(negative_cfg.get("name", "negative")),
        mask_from_cuts(metrics, positive_cfg),
        mask_from_cuts(metrics, negative_cfg),
    )

