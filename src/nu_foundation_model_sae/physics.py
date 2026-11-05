"""Physics target construction + feature x target correlation summaries."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .sae import TopKSparseAutoencoder


def safe_corrcoef(a: np.ndarray, b: np.ndarray) -> float:
    if a.std() < 1e-12 or b.std() < 1e-12:
        return 0.0
    value = float(np.corrcoef(a, b)[0, 1])
    return value if np.isfinite(value) else 0.0


def residual_layer_label(layer: int) -> str:
    """Display label for a residual-stack index (0 = post-embedding, i = post-block i-1)."""
    return "embed" if layer == 0 else f"L{layer - 1}"


@torch.no_grad()
def build_physics_target_matrix(
    directions: torch.Tensor,
    charges: Optional[torch.Tensor],
    lengths: Optional[torch.Tensor],
    target_groups: Sequence[str],
) -> Tuple[np.ndarray, List[str]]:
    """Build a (N, T) matrix of physics/event targets to correlate features against."""
    dirs = directions.cpu().numpy()
    azimuth, zenith = dirs[:, 0], dirs[:, 1]
    columns: List[np.ndarray] = []
    names: List[str] = []

    for group in target_groups:
        group = group.strip()
        if not group:
            continue
        if group == "direction_xyz":
            columns.extend(
                [np.sin(zenith) * np.cos(azimuth), np.sin(zenith) * np.sin(azimuth), np.cos(zenith)]
            )
            names.extend(["dir_x", "dir_y", "dir_z"])
        elif group == "angle_sincos":
            columns.extend([np.cos(azimuth), np.sin(azimuth), np.cos(zenith), np.sin(zenith)])
            names.extend(["cos_az", "sin_az", "cos_zen", "sin_zen"])
        elif group == "charge":
            if charges is None:
                continue
            columns.append(charges.cpu().numpy())
            names.append("charge")
        elif group == "log_charge":
            if charges is None:
                continue
            charge_np = charges.cpu().numpy()
            columns.append(np.log10(np.clip(charge_np, 1e-6, None)))
            names.append("log_charge")
        elif group == "n_hits":
            if lengths is None:
                continue
            columns.append(lengths.cpu().numpy())
            names.append("n_hits")
        else:
            raise ValueError(f"Unknown physics target group: {group}")

    if not columns:
        raise ValueError("No physics targets selected")
    return np.column_stack(columns), names


def print_target_summary(
    directions: torch.Tensor,
    charges: Optional[torch.Tensor],
    lengths: Optional[torch.Tensor],
    target_groups: Sequence[str],
) -> None:
    phys, names = build_physics_target_matrix(directions, charges, lengths, target_groups)
    print("\nPhysics/event target summary used for correlations:")
    for idx, name in enumerate(names):
        vals = phys[:, idx]
        q01, q05, q50, q95, q99 = np.quantile(vals, [0.01, 0.05, 0.50, 0.95, 0.99])
        print(
            f"  {name:10s}: mean={vals.mean():+.4f} std={vals.std():.4f} "
            f"q01={q01:+.4f} q05={q05:+.4f} median={q50:+.4f} "
            f"q95={q95:+.4f} q99={q99:+.4f} max={vals.max():+.4f}"
        )
        if name == "charge" and q50 > 0 and vals.max() / q50 > 100:
            print(
                "  note: raw charge is very heavy-tailed; interpret Pearson charge "
                "correlations cautiously, or add log_charge for a robustness check."
            )


@torch.no_grad()
def physics_correlation_summary(
    model: TopKSparseAutoencoder,
    val_norm: torch.Tensor,
    val_dirs: torch.Tensor,
    val_charges: Optional[torch.Tensor],
    val_lengths: Optional[torch.Tensor],
    device: torch.device,
    target_groups: Sequence[str],
    freq_threshold: float = 0.01,
) -> Dict[str, float]:
    """Compute per-feature max-|r| against physics targets and aggregation stats."""
    phys, phys_names = build_physics_target_matrix(val_dirs, val_charges, val_lengths, target_groups)
    target_metric_keys = {f"max_abs_{name}": 0.0 for name in phys_names}

    z = model.encode(val_norm.to(device)).detach().cpu()
    active_freq = (z > 0).float().mean(dim=0).numpy()
    alive = np.where(active_freq > freq_threshold)[0]
    if len(alive) == 0:
        empty = {
            "corr_alive_features": 0,
            "corr_max_abs_median": 0.0,
            "corr_max_abs_p95": 0.0,
            "corr_max_abs_max": 0.0,
            "corr_n_ge_0p2": 0,
            "corr_n_ge_0p3": 0,
            "selectivity_median": 0.0,
            "selectivity_p95": 0.0,
        }
        empty.update(target_metric_keys)
        return empty

    z_np = z.numpy()
    corr = np.zeros((len(alive), phys.shape[1]), dtype=np.float64)
    for i, feat_idx in enumerate(alive):
        for j in range(phys.shape[1]):
            corr[i, j] = safe_corrcoef(z_np[:, feat_idx], phys[:, j])

    abs_corr = np.abs(corr)
    max_abs = abs_corr.max(axis=1)
    sorted_abs = np.sort(abs_corr, axis=1)
    second = sorted_abs[:, -2] if sorted_abs.shape[1] > 1 else np.zeros_like(max_abs)
    selectivity = max_abs / (second + 1e-8)

    summary = {
        "corr_alive_features": int(len(alive)),
        "corr_max_abs_median": float(np.quantile(max_abs, 0.50)),
        "corr_max_abs_p95": float(np.quantile(max_abs, 0.95)),
        "corr_max_abs_max": float(max_abs.max()),
        "corr_n_ge_0p2": int((max_abs >= 0.2).sum()),
        "corr_n_ge_0p3": int((max_abs >= 0.3).sum()),
        "selectivity_median": float(np.quantile(selectivity, 0.50)),
        "selectivity_p95": float(np.quantile(selectivity, 0.95)),
    }
    for idx, name in enumerate(phys_names):
        summary[f"max_abs_{name}"] = float(abs_corr[:, idx].max())
    return summary
