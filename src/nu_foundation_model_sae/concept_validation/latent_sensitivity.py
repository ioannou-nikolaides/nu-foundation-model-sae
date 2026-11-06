"""SAE-assisted event-level sensitivity maps.

A *diagnostic*, not a correction: for a target SAE latent (or a PCA component)
this measures, per held-out event, how much the direction head's output moves
when that representation-space direction is removed at the SAE hook site. Two
scores per event:

  * ``delta`` (Δ_ℓ)  = θ_err(f_removed, y) − θ_err(f_base, y)   — label-dependent.
  * ``sigma`` (σ_ℓ)  = ∠(û_base, û_removed)                     — label-free proxy.

The question is whether a latent's removal effect is concentrated in a
physically identifiable region of event space (charge, multiplicity, auxiliary fraction, …),
i.e. whether SAE latent removal is an interpretable stress test of reconstruction
dependence. All heavy machinery (replacement hook, angular error, matched-firing
controls) is reused from ``interventions`` / ``fidelity``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from nu_foundation_model_sae.data import ActivationCache
from nu_foundation_model_sae.fidelity import angular_error_deg

from .interventions import _make_ablation_hook


# ------------------------------------------------------------------- encode


@torch.no_grad()
def encode_latents(
    backbone: torch.nn.Module, sae: Any, layer: int,
    mu: torch.Tensor, sigma: torch.Tensor,
    fid_x: torch.Tensor, fid_l: torch.Tensor, device: torch.device, batch_size: int = 256,
) -> np.ndarray:
    """Latent activations z_ℓ(e) for the fidelity events (CLS at ``layer`` → SAE encode)."""
    mu_d, sigma_d = mu.to(device), sigma.to(device)
    out: List[np.ndarray] = []
    for s in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[s:s + batch_size].to(device)
        lb = fid_l[s:s + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            cls = cache.residual_stack(token_idx=0)[layer]  # (B, D)
        z = sae.encode((cls - mu_d) / sigma_d)
        out.append(z.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------- removal


@torch.no_grad()
def _run_capture(backbone, head_model, block, hook_fn, fid_x, fid_l, fid_base, fid_truths,
                 device, batch_size) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Register ``hook_fn`` and return per-event (delta, sigma, ablated_dir)."""
    handle = block.register_forward_hook(hook_fn)
    deltas, sigmas, abl_dirs = [], [], []
    try:
        for s in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[s:s + batch_size].to(device)
            lb = fid_l[s:s + batch_size].to(device)
            base_b = fid_base[s:s + batch_size].to(device)
            truth_b = fid_truths[s:s + batch_size].to(device)
            pred = head_model((xb, lb))
            base_err = angular_error_deg(base_b, truth_b)
            abl_err = angular_error_deg(pred, truth_b)
            deltas.append((abl_err - base_err).cpu().numpy())
            sigmas.append(angular_error_deg(pred, base_b).cpu().numpy())
            abl_dirs.append(pred.detach().cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(deltas), np.concatenate(sigmas), np.concatenate(abl_dirs, axis=0)


def ablate_latent_capture(
    backbone, head_model, sae, layer: int, mu: torch.Tensor, sigma: torch.Tensor,
    fid_x, fid_l, fid_base, fid_truths, latent_id: int, device: torch.device, batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SAE single-latent removal (set to zero); per-event (delta, sigma, ablated_dir)."""
    block = backbone.transformer_blocks[layer - 1]
    hook = _make_ablation_hook(sae, mu, sigma, latent_id, "zero", device)
    return _run_capture(backbone, head_model, block, hook, fid_x, fid_l, fid_base, fid_truths,
                        device, batch_size)


def _pca_remove_hook(V: torch.Tensor, mean: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor):
    def hook(module, inp, out):
        cls = out[:, 0, :]
        xnorm = (cls - mu) / sigma
        s = (xnorm - mean) @ V.T
        new_cls = (xnorm - s @ V) * sigma + mu
        patched = out.clone()
        patched[:, 0, :] = new_cls
        return patched
    return hook


def ablate_pca_capture(
    backbone, head_model, layer: int, mu: torch.Tensor, sigma: torch.Tensor, mean: torch.Tensor,
    component: torch.Tensor, fid_x, fid_l, fid_base, fid_truths, device: torch.device, batch_size: int = 256,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """PCA single-component projection removal; per-event (delta, sigma, ablated_dir)."""
    block = backbone.transformer_blocks[layer - 1]
    hook = _pca_remove_hook(component.to(device), mean.to(device), mu.to(device), sigma.to(device))
    return _run_capture(backbone, head_model, block, hook, fid_x, fid_l, fid_base, fid_truths,
                        device, batch_size)


# ----------------------------------------------------------------- profiles


def frac_gt(delta: np.ndarray, thr: float) -> float:
    return float(np.mean(delta > thr)) if len(delta) else float("nan")


def summary_stats(delta: np.ndarray, sigma: np.ndarray) -> Dict[str, float]:
    return {
        "mean_delta_deg": float(np.mean(delta)),
        "median_delta_deg": float(np.median(delta)),
        "p90_delta_deg": float(np.percentile(delta, 90)),
        "p99_delta_deg": float(np.percentile(delta, 99)),
        "max_delta_deg": float(np.max(delta)),
        "mean_sigma_deg": float(np.mean(sigma)),
        "p99_sigma_deg": float(np.percentile(sigma, 99)),
        "frac_delta_gt_1deg": frac_gt(delta, 1.0),
        "frac_delta_gt_5deg": frac_gt(delta, 5.0),
    }


def binned_profile(
    delta: np.ndarray, sigma: np.ndarray, codes: np.ndarray, edges: np.ndarray,
    hi_thr: float,
) -> List[Dict[str, Any]]:
    """Per-bin sensitivity stats. ``hi_thr`` defines the high-sensitivity fraction."""
    rows: List[Dict[str, Any]] = []
    n_bins = len(edges) - 1
    for b in range(n_bins):
        m = codes == b
        n = int(m.sum())
        if n == 0:
            rows.append({"bin": b, "bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]),
                         "n_events": 0})
            continue
        d = delta[m]
        rows.append({
            "bin": b, "bin_lo": float(edges[b]), "bin_hi": float(edges[b + 1]), "n_events": n,
            "mean_delta": float(np.mean(d)), "median_delta": float(np.median(d)),
            "p90_delta": float(np.percentile(d, 90)), "p99_delta": float(np.percentile(d, 99)),
            "mean_sigma": float(np.mean(sigma[m])),
            "high_sensitivity_fraction": float(np.mean(d > hi_thr)),
        })
    return rows


def enrichment(high_mask: np.ndarray, cond_mask: np.ndarray) -> float:
    """P(high | cond) / P(high) = lift of the condition for high-sensitivity events."""
    p_high = float(high_mask.mean())
    if p_high <= 0 or cond_mask.sum() == 0:
        return float("nan")
    p_high_given_cond = float(high_mask[cond_mask].mean())
    return p_high_given_cond / p_high


def distribution_summary(values: np.ndarray, mask: np.ndarray) -> Dict[str, float]:
    """Median/mean of ``values`` over a subset vs all — for high-vs-all comparisons."""
    v_all = values[np.isfinite(values)]
    v_sub = values[mask & np.isfinite(values)]
    return {
        "all_median": float(np.median(v_all)) if v_all.size else float("nan"),
        "sub_median": float(np.median(v_sub)) if v_sub.size else float("nan"),
        "all_mean": float(np.mean(v_all)) if v_all.size else float("nan"),
        "sub_mean": float(np.mean(v_sub)) if v_sub.size else float("nan"),
    }
