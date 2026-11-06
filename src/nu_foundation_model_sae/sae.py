"""Top-K Sparse Autoencoder with dead-latent mitigations and BatchTopK.

Dead-latent mitigations: encoder init = decoder transpose, AuxK auxiliary loss
          for dead-latent revival, Adam beta1=0 (threaded via train.py).
BatchTopK:  BatchTopK (batch-level top-(B*k) in training, learned threshold theta
          at inference for adaptive per-event L0).

Invariants:
- Main loss uses only main-path `z` and `x_hat`; aux is added with coefficient
  `aux_coef` and never modifies the main reconstruction.
- Activity buffer (`steps_since_active`) tracks main-path firings only; latents
  reached by AuxK do NOT count as alive.
- AuxK target is the residual `x - x_hat` (DETACHED), not the original `x`.
- AuxK decode uses decoder columns WITHOUT bias (`F.linear(z_aux, W_dec)`),
  matching the residual's centered frame.
- `_select` honours the sparsity mode at inference: per-sample TopK or the
  BatchTopK threshold buffer. `z_aux` never enters `x_hat`.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TopKSparseAutoencoder(nn.Module):
    """Top-K SAE with non-negative candidate latents and AuxK revival."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        k: int,
        aux_k: int = 512,
        aux_coef: float = 1.0 / 32.0,
        dead_steps_threshold: int = 256,
        batch_topk: bool = False,
        encoder_init_decoder: bool = True,
    ):
        super().__init__()
        if not 1 <= k <= hidden_dim:
            raise ValueError(f"k must be in [1, hidden_dim], got {k=} {hidden_dim=}")
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.k = k
        self.aux_k = min(aux_k, hidden_dim)
        self.aux_coef = aux_coef
        self.dead_steps_threshold = dead_steps_threshold
        self.batch_topk = batch_topk

        self.encoder = nn.Linear(input_dim, hidden_dim)
        self.decoder = nn.Linear(hidden_dim, input_dim, bias=True)
        self.pre_bias = nn.Parameter(torch.zeros(input_dim))
        with torch.no_grad():
            self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)
            if encoder_init_decoder:
                # Encoder init = decoder transpose: one of the two most critical
                # anti-dead-latent ingredients (Gao et al., 2024).
                self.encoder.weight.data = self.decoder.weight.data.t().contiguous()
                self.encoder.bias.data.zero_()

        # Steps since each latent last fired in the MAIN path; used to flag "dead"
        # latents for AuxK. AuxK firings do NOT reset this counter.
        self.register_buffer("steps_since_active", torch.zeros(hidden_dim, dtype=torch.long))
        # BatchTopK inference threshold theta = running mean of the minimum positive
        # selected activation during training (Bussmann et al., 2024).
        self.register_buffer("threshold", torch.zeros(()))
        self.register_buffer("_thr_sum", torch.zeros(()))
        self.register_buffer("_thr_count", torch.zeros((), dtype=torch.long))

    # ------------------------------------------------------------------ encoders

    def encode_pre_topk(self, x: torch.Tensor) -> torch.Tensor:
        """Return ReLU(W_enc (x - b_pre)) — the candidate pre-TopK activations."""
        return F.relu(self.encoder(x - self.pre_bias))

    def _per_sample_topk(self, acts: torch.Tensor) -> torch.Tensor:
        if self.k == self.hidden_dim:
            return acts
        values, indices = torch.topk(acts, k=self.k, dim=1)
        z = torch.zeros_like(acts)
        z.scatter_(1, indices, values)
        return z

    def _batch_topk_train(self, acts: torch.Tensor) -> torch.Tensor:
        """Select the top (batch_size * k) activations across the whole batch.

        Also updates the running-mean inference threshold from this batch's
        minimum positive selected activation.
        """
        flat = acts.flatten()
        total = min(self.k * acts.shape[0], flat.numel())
        values, indices = torch.topk(flat, k=total)
        z = torch.zeros_like(flat)
        z.scatter_(0, indices, values)
        with torch.no_grad():
            pos = values[values > 0]
            if pos.numel() > 0:
                self._thr_sum += pos.min()
                self._thr_count += 1
                self.threshold = self._thr_sum / self._thr_count.clamp_min(1)
        return z.view_as(acts)

    def _select(self, acts: torch.Tensor) -> torch.Tensor:
        if not self.batch_topk:
            return self._per_sample_topk(acts)
        if self.training:
            return self._batch_topk_train(acts)
        # Inference: JumpReLU-style threshold (adaptive per-token L0).
        return acts * (acts >= self.threshold)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Inference encode: main-path z only (no AuxK contribution)."""
        return self._select(self.encode_pre_topk(x))

    # ------------------------------------------------------------------ AuxK

    def _aux_loss(self, pre: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        """Reconstruct the main-path residual using the top `aux_k` DEAD latents.

        Gradients flow only into the dead latents' encoder rows and decoder
        columns; the residual target is detached so aux cannot push the main
        path. Bias is excluded from the decode because the residual is already
        in the centered frame (both biases were subtracted via `x_hat`).
        """
        dead_mask = self.steps_since_active >= self.dead_steps_threshold
        n_dead = int(dead_mask.sum().item())
        if n_dead == 0:
            return pre.new_zeros(())
        k_aux = min(self.aux_k, n_dead)
        dead_pre = pre.masked_fill(~dead_mask.unsqueeze(0), 0.0)
        values, indices = torch.topk(dead_pre, k=k_aux, dim=1)
        z_aux = torch.zeros_like(pre)
        z_aux.scatter_(1, indices, values)
        # Reconstruct the residual with decoder directions only (no bias).
        e_hat = F.linear(z_aux, self.decoder.weight)
        return F.mse_loss(e_hat, residual.detach())

    @torch.no_grad()
    def _update_activity(self, z: torch.Tensor) -> None:
        """Increment per-latent steps-since-active, reset to 0 for any latent
        that fired anywhere in the main-path batch."""
        fired = (z > 0).any(dim=0)
        self.steps_since_active += 1
        self.steps_since_active[fired] = 0

    # ------------------------------------------------------------------ forward

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        pre = self.encode_pre_topk(x)
        z = self._select(pre)
        x_hat = self.decoder(z) + self.pre_bias
        mse = F.mse_loss(x_hat, x)
        losses: Dict[str, torch.Tensor] = {"total": mse, "mse": mse, "mean_z": z.mean()}
        if self.training and self.aux_coef > 0:
            aux = self._aux_loss(pre, x - x_hat)
            losses["aux"] = aux
            losses["total"] = mse + self.aux_coef * aux
            self._update_activity(z)
        return x_hat, z, losses

    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Project decoder columns back to unit norm (called every step)."""
        self.decoder.weight.data = F.normalize(self.decoder.weight.data, dim=0)
