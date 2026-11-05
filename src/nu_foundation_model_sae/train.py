"""Training loop for `TopKSparseAutoencoder`.

Notable additions over a vanilla trainer:
- Adam beta1 is configurable (0.0 default for the sparse-gradient regime; 0.9
  reproduces the pre-optimization baseline).
- We track `beta * L_aux / L_main` per epoch so it is immediately visible
  whether AuxK is ever dominating the main objective.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import torch

from .sae import TopKSparseAutoencoder


def train_topk_sae(
    model: TopKSparseAutoencoder,
    train_norm: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    log_interval: int = 0,
    adam_beta1: float = 0.0,
) -> Dict[str, List[float]]:
    """Train a Top-K SAE on pre-normalized activations.

    Returns a per-epoch history dict with keys ``mse``, ``mean_z``, ``aux``,
    and ``aux_main_ratio`` (beta * L_aux / L_main).
    """
    train_norm = train_norm.to(device)
    model.train()
    with torch.no_grad():
        model.pre_bias.data = train_norm.mean(dim=0)

    # beta1=0 (no momentum) suits the sparse gradients of Top-K SAEs: each
    # latent gets a gradient only on the rare step it is selected, and stale
    # first-moment momentum is misleading there. Use beta1=0.9 to reproduce
    # the pre-optimization baseline.
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, betas=(adam_beta1, 0.999)
    )
    history: Dict[str, List[float]] = defaultdict(list)

    for epoch in range(epochs):
        perm = torch.randperm(train_norm.shape[0], device=device)
        epoch_mse = 0.0
        epoch_mean_z = 0.0
        epoch_aux = 0.0
        n_batches = 0

        for start in range(0, train_norm.shape[0], batch_size):
            batch = train_norm[perm[start : start + batch_size]]
            _x_hat, _z, losses = model(batch)
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            model.normalize_decoder()
            epoch_mse += losses["mse"].item()
            epoch_mean_z += losses["mean_z"].item()
            aux_t = losses.get("aux")
            epoch_aux += float(aux_t.detach()) if aux_t is not None else 0.0
            n_batches += 1

        mean_mse = epoch_mse / n_batches
        mean_aux = epoch_aux / n_batches
        # beta * L_aux / L_main: 0 means no aux contribution (disabled or no
        # dead latents). The ratio is the review-relevant "is aux dominating?" signal.
        aux_main_ratio = (model.aux_coef * mean_aux) / mean_mse if mean_mse > 0 else 0.0
        history["mse"].append(mean_mse)
        history["mean_z"].append(epoch_mean_z / n_batches)
        history["aux"].append(mean_aux)
        history["aux_main_ratio"].append(aux_main_ratio)

        if log_interval > 0 and (epoch % log_interval == 0 or epoch == epochs - 1):
            print(
                f"  epoch {epoch:4d} | mse={mean_mse:.6f} "
                f"| aux={mean_aux:.6f} | beta*aux/mse={aux_main_ratio:.4f} "
                f"| mean_z={history['mean_z'][-1]:.4f}"
            )

    return dict(history)
