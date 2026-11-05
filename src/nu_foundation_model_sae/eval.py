"""Evaluation metrics for a trained Top-K SAE."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .sae import TopKSparseAutoencoder


@dataclass
class EvalMetrics:
    mse_norm: float
    r2_norm: float
    mse_raw: float
    r2_raw: float
    avg_l0: float
    pre_topk_l0: float
    topk_saturated_frac: float
    alive_frac: float
    dead_latents: int
    alive_gt_1pct: int
    activation_freq_mean: float
    activation_freq_median: float
    activation_freq_entropy: float
    effective_alive_latents: float
    # Concept-independent intrinsic quality metrics (SAEBench / Gao et al. 2024).
    # Feature density: fraction of latents that fire on a large share of inputs.
    # High-density ("dense") latents are non-specialized and considered low-quality.
    frac_dense_gt_10pct: float
    frac_dense_gt_50pct: float
    # Decoder geometry: max cosine similarity of each alive latent's decoder
    # vector to every other alive decoder vector. High similarity indicates
    # feature splitting / redundancy (the same direction learned multiple times).
    decoder_cos_max_mean: float
    decoder_cos_max_p95: float
    frac_decoder_cos_gt_0p9: float
    # Shrinkage: ratio of reconstructed to input L2 norm (1.0 = no shrinkage).
    l2_ratio: float


@torch.no_grad()
def evaluate_topk_sae(
    model: TopKSparseAutoencoder,
    x_norm: torch.Tensor,
    x_raw: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    device: torch.device,
) -> EvalMetrics:
    """Evaluate the model in main-path mode; aux is never invoked here."""
    model.eval()
    x_norm_d = x_norm.to(device)
    x_hat_norm, z, losses = model(x_norm_d)
    pre = model.encode_pre_topk(x_norm_d)

    x_raw_d = x_raw.to(device)
    mu_d = mu.to(device)
    sigma_d = sigma.to(device)
    x_hat_raw = x_hat_norm * sigma_d + mu_d

    total_var_norm = x_norm_d.var(dim=0, unbiased=False).sum().item()
    resid_var_norm = (x_norm_d - x_hat_norm).var(dim=0, unbiased=False).sum().item()
    total_var_raw = x_raw_d.var(dim=0, unbiased=False).sum().item()
    resid_var_raw = (x_raw_d - x_hat_raw).var(dim=0, unbiased=False).sum().item()

    active = z > 0
    activation_freq = active.float().mean(dim=0)
    positive_pre_count = (pre > 0).float().sum(dim=1)
    probs = activation_freq / activation_freq.sum().clamp_min(1e-12)
    entropy = -(probs * probs.clamp_min(1e-12).log()).sum().item()
    effective_alive = float(math.exp(entropy))

    # Feature density: share of the dictionary that fires on many inputs.
    n_latents = activation_freq.numel()
    frac_dense_10 = (activation_freq > 0.10).float().mean().item()
    frac_dense_50 = (activation_freq > 0.50).float().mean().item()

    # Decoder geometry over alive latents only (dead-latent directions are noise).
    # decoder.weight is [input_dim, hidden_dim]; each latent is a column.
    alive_mask = activation_freq > 0
    if int(alive_mask.sum().item()) >= 2:
        w_alive = model.decoder.weight.detach()[:, alive_mask]
        w_norm = torch.nn.functional.normalize(w_alive, dim=0)
        gram = w_norm.t() @ w_norm
        gram.fill_diagonal_(float("-inf"))
        max_cos = gram.max(dim=1).values
        decoder_cos_max_mean = max_cos.mean().item()
        decoder_cos_max_p95 = torch.quantile(max_cos, 0.95).item()
        frac_decoder_cos_gt_0p9 = (max_cos > 0.9).float().mean().item()
    else:
        decoder_cos_max_mean = float("nan")
        decoder_cos_max_p95 = float("nan")
        frac_decoder_cos_gt_0p9 = float("nan")

    # Shrinkage: mean per-event reconstructed-vs-input L2 norm ratio (raw space).
    x_norm_l2 = x_raw_d.norm(dim=-1)
    x_hat_l2 = x_hat_raw.norm(dim=-1)
    l2_ratio = (x_hat_l2 / x_norm_l2.clamp_min(1e-12)).mean().item()

    return EvalMetrics(
        mse_norm=losses["mse"].item(),
        r2_norm=1.0 - resid_var_norm / max(total_var_norm, 1e-12),
        mse_raw=(x_hat_raw - x_raw_d).pow(2).mean(dim=-1).mean().item(),
        r2_raw=1.0 - resid_var_raw / max(total_var_raw, 1e-12),
        avg_l0=active.float().sum(dim=1).mean().item(),
        pre_topk_l0=positive_pre_count.mean().item(),
        topk_saturated_frac=(positive_pre_count >= model.k).float().mean().item(),
        alive_frac=(activation_freq > 0).float().mean().item(),
        dead_latents=int((activation_freq == 0).sum().item()),
        alive_gt_1pct=int((activation_freq > 0.01).sum().item()),
        activation_freq_mean=activation_freq.mean().item(),
        activation_freq_median=activation_freq.median().item(),
        activation_freq_entropy=entropy,
        effective_alive_latents=effective_alive,
        frac_dense_gt_10pct=frac_dense_10,
        frac_dense_gt_50pct=frac_dense_50,
        decoder_cos_max_mean=decoder_cos_max_mean,
        decoder_cos_max_p95=decoder_cos_max_p95,
        frac_decoder_cos_gt_0p9=frac_decoder_cos_gt_0p9,
        l2_ratio=l2_ratio,
    )
