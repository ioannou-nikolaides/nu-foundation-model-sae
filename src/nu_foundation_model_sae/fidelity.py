"""Downstream direction-fidelity metric.

Given an SAE at residual-stack ``layer`` (1..num_blocks), the metric:
  1. Builds a ``DirectionalHead`` from the same checkpoint so the head's
     ``fc1/fc2`` weights are loaded onto the same backbone used for collection.
  2. Collects a held-out set of events with their unmodified head predictions.
  3. Registers a *replacement* forward hook on block ``layer - 1`` that swaps
     the CLS token's residual with the SAE reconstruction (raw units), runs
     the head forward, and compares the resulting direction to the baseline.

Reports the angular error (deg) for the SAE reconstruction and for a reference
mean-replacement, plus ``fid_recovered = 1 - sae_err / mean_err``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from polarbert.finetuning import DirectionalHead
from polarbert.icecube_dataset import IceCubeDataset

from .io import load_checkpoint_state
from .sae import TopKSparseAutoencoder


def build_directional_head(
    backbone: nn.Module,
    checkpoint: Path,
    config: Dict[str, Any],
    device: torch.device,
) -> Optional[nn.Module]:
    """Wrap the loaded backbone in a ``DirectionalHead`` and load fc1/fc2.

    Returns None if the checkpoint has no directional head (e.g. a pretraining
    checkpoint), in which case downstream-fidelity evaluation should be skipped.
    """
    raw_state = load_checkpoint_state(checkpoint, device)
    head_state = {k: v for k, v in raw_state.items() if k.startswith("fc1.") or k.startswith("fc2.")}
    if not head_state:
        print("No directional head (fc1/fc2) in checkpoint; skipping fidelity evaluation.")
        return None
    head = DirectionalHead(config, pretrained_model=backbone).to(device)
    missing, _ = head.load_state_dict(head_state, strict=False)
    head_missing = [k for k in missing if k.startswith("fc1.") or k.startswith("fc2.")]
    if head_missing:
        print(f"Warning: missing head keys: {head_missing}")
    head.eval()
    print("Built DirectionalHead for downstream-fidelity evaluation.")
    return head


def angular_error_deg(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Angle (degrees) between rows of two batches of 3D direction vectors."""
    a = a / a.norm(dim=1, keepdim=True).clamp_min(1e-8)
    b = b / b.norm(dim=1, keepdim=True).clamp_min(1e-8)
    dot = (a * b).sum(dim=1).clamp(-1.0, 1.0)
    return torch.rad2deg(torch.arccos(dot))


@torch.no_grad()
def collect_fidelity_set(
    head_model: nn.Module,
    data_dir: Path,
    n_events: int,
    batch_size: int,
    device: torch.device,
    start: int = 0,
    end: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect held-out events with their unmodified direction predictions.

    Events are confined to ``[start, end)``. When the window holds fewer than
    ``n_events`` events the loop stops after one full pass rather than wrapping
    around (which would re-draw the same events), so the fidelity set never
    leaks beyond its designated split.
    """
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    batch_iter = iter(dataset)
    xs, ls, truths, bases = [], [], [], []
    collected = 0
    while collected < n_events:
        try:
            (x, l), (y, _c) = next(batch_iter)
        except StopIteration:
            break
        x_t = torch.tensor(x, dtype=torch.float32, device=device)
        l_t = torch.tensor(l, dtype=torch.long, device=device)
        pred = head_model((x_t, l_t))
        az = torch.tensor(y[:, 0], dtype=torch.float32)
        zen = torch.tensor(y[:, 1], dtype=torch.float32)
        truth = torch.stack(
            [torch.sin(zen) * torch.cos(az), torch.sin(zen) * torch.sin(az), torch.cos(zen)],
            dim=1,
        )
        xs.append(x_t.cpu())
        ls.append(l_t.cpu())
        truths.append(truth)
        bases.append(pred.detach().cpu())
        collected += x_t.shape[0]
    return (
        torch.cat(xs)[:n_events],
        torch.cat(ls)[:n_events],
        torch.cat(truths)[:n_events],
        torch.cat(bases)[:n_events],
    )


@torch.no_grad()
def fidelity_metrics(
    backbone: nn.Module,
    head_model: nn.Module,
    sae: TopKSparseAutoencoder,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_base: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> Dict[str, float]:
    """Write the SAE's reconstruction into the residual stream at ``layer``
    and measure the resulting Δ angular error of the head's direction output.

    Compares to a mean-replacement reference, returning the SAE reconstruction error, the
    mean-replacement error, and ``fid_recovered = 1 - sae / mean``.
    """
    sae.eval()
    block = backbone.transformer_blocks[layer - 1]
    mu_d, sigma_d = mu.to(device), sigma.to(device)
    state = {"mode": "sae"}

    def hook(module, inp, out):
        cls = out[:, 0, :]
        if state["mode"] == "sae":
            z = sae.encode((cls - mu_d) / sigma_d)
            recon = sae.decoder(z) + sae.pre_bias
            new_cls = recon * sigma_d + mu_d
        else:  # mean replacement
            new_cls = mu_d.expand_as(cls)
        out = out.clone()
        out[:, 0, :] = new_cls
        return out

    handle = block.register_forward_hook(hook)
    sae_err, mean_err = [], []
    try:
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start : start + batch_size].to(device)
            lb = fid_l[start : start + batch_size].to(device)
            base = fid_base[start : start + batch_size].to(device)
            state["mode"] = "sae"
            pred_sae = head_model((xb, lb))
            state["mode"] = "mean"
            pred_mean = head_model((xb, lb))
            sae_err.append(angular_error_deg(pred_sae, base).cpu())
            mean_err.append(angular_error_deg(pred_mean, base).cpu())
    finally:
        handle.remove()

    a_sae = float(torch.cat(sae_err).mean())
    a_mean = float(torch.cat(mean_err).mean())
    recovered = 1.0 - a_sae / a_mean if a_mean > 1e-6 else 0.0
    return {"fid_angle_sae": a_sae, "fid_angle_mean": a_mean, "fid_recovered": recovered}
