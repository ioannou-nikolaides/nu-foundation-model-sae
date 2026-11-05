"""Activation collection and data preparation utilities.

Includes the residual-stream `ActivationCache`, the production IceCube
activation collector, a synthetic-activations helper for smoke tests, and
the train/val split + per-dimension z-score normalization used throughout.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from polarbert.icecube_dataset import IceCubeDataset


class ActivationCache:
    """Capture residual stream activations at every PolarBERT transformer block.

    The residual stack returned by :py:meth:`residual_stack` is shape
    ``(num_blocks + 1, batch, embedding_dim)``: index 0 is the post-embedding
    activation (input to block 0), and index ``i`` (``1..num_blocks``) is the
    output of block ``i-1``. This indexing is the convention used everywhere
    else in the package (configs, ``--layers``, fidelity hooks).
    """

    def __init__(self, model: nn.Module):
        if not hasattr(model, "transformer_blocks"):
            raise ValueError("Model must have transformer_blocks")
        self.model = model
        self.blocks = model.transformer_blocks
        self._handles: List[Any] = []
        self._cache: Dict[str, Any] = defaultdict(dict)

    def __enter__(self) -> "ActivationCache":
        self._cache.clear()
        self._register_hooks()
        return self

    def __exit__(self, *args: Any) -> None:
        self.remove_hooks()

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def _register_hooks(self) -> None:
        def embed_hook(module: nn.Module, args: Tuple[torch.Tensor, ...]) -> None:
            self._cache["post_embedding"] = args[0].detach()

        self._handles.append(self.blocks[0].register_forward_pre_hook(embed_hook))

        for layer_idx, block in enumerate(self.blocks):

            def make_resid_hook(i: int):
                def hook(module: nn.Module, inp: Tuple[torch.Tensor, ...], out: torch.Tensor) -> None:
                    self._cache["residual"][i] = out.detach()

                return hook

            self._handles.append(block.register_forward_hook(make_resid_hook(layer_idx)))

    def residual_stack(self, token_idx: int = 0) -> torch.Tensor:
        layers = [self._cache["post_embedding"]]
        for i in range(len(self.blocks)):
            layers.append(self._cache["residual"][i])
        return torch.stack(layers, dim=0)[:, :, token_idx, :]


def raw_charge_from_feature(x_charge: np.ndarray) -> np.ndarray:
    """Invert PolarBERT's charge preprocessing: charge_feature = log10(q) / 3."""
    return np.power(10.0, x_charge.astype(np.float32) * 3.0)


def batch_auxiliary_metrics(
    x: np.ndarray, lengths: np.ndarray, y: Optional[np.ndarray]
) -> Dict[str, np.ndarray]:
    """Per-event auxiliary/charge/direction metrics derived from raw features.

    Shared by SAE-split materialization and the concept-validation scripts so
    that every consumer computes f_aux/q_aux/etc. identically.
    """
    bsz, seq_len, _ = x.shape
    positions = np.arange(seq_len)[None, :]
    valid = positions < lengths[:, None]
    aux = (x[:, :, 2] > 0.0) & valid
    charge = raw_charge_from_feature(x[:, :, 1]) * valid
    aux_charge = charge * aux

    n_pulses = lengths.astype(np.float32)
    n_aux = aux.sum(axis=1).astype(np.float32)
    total_charge = charge.sum(axis=1).astype(np.float32)
    q_aux_den = np.maximum(total_charge, 1e-12)

    if y is None:
        azimuth = np.full(bsz, np.nan, dtype=np.float32)
        zenith = np.full(bsz, np.nan, dtype=np.float32)
    else:
        azimuth = y[:, 0].astype(np.float32)
        zenith = y[:, 1].astype(np.float32)

    cos_zenith = np.cos(zenith).astype(np.float32)
    return {
        "n_pulses": n_pulses,
        "n_aux": n_aux,
        "n_non_aux": n_pulses - n_aux,
        "f_aux": n_aux / np.maximum(n_pulses, 1.0),
        "q_aux": aux_charge.sum(axis=1).astype(np.float32) / q_aux_den,
        "total_charge": total_charge,
        "azimuth": azimuth,
        "zenith": zenith,
        "cos_zenith": cos_zenith,
        "abs_cos_zenith": np.abs(cos_zenith),
    }


@torch.no_grad()
def collect_cls_activations(
    model: nn.Module,
    data_dir: Path,
    n_batches: Optional[int],
    batch_size: int,
    device: torch.device,
    layers: Sequence[int],
    start: int = 0,
    end: Optional[int] = None,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the backbone over a window and stash CLS activations.

    Events are confined to ``[start, end)`` (passed straight to
    ``IceCubeDataset``). With ``n_batches=None`` the window is exhausted in a
    single pass (the paper-grade "collect the whole split" mode); with an
    integer ``n_batches`` the legacy behaviour is preserved, wrapping around on
    ``StopIteration`` only when more batches than the window holds are requested.

    Returns a dict ``{layer_index: tensor (N, D)}`` and the aligned event-level
    labels (direction angles, total charge, n_hits).
    """
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    exhaust = n_batches is None
    layer_set = set(layers)
    activations: Dict[int, List[torch.Tensor]] = {layer: [] for layer in layers}
    directions, charges, lengths = [], [], []

    if exhaust:
        batch_iter = iter(dataset)
        total = max(1, len(dataset))
    else:
        loader = iter(dataset)
        total = n_batches

    batch_idx = 0
    while True:
        if exhaust:
            try:
                (x, l), (y, _c) = next(batch_iter)
            except StopIteration:
                break
        else:
            if batch_idx >= n_batches:
                break
            try:
                (x, l), (y, _c) = next(loader)
            except StopIteration:
                loader = iter(dataset)
                (x, l), (y, _c) = next(loader)

        inp = (
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(l, dtype=torch.long, device=device),
        )
        dirs = torch.tensor(y, dtype=torch.float32)
        charge = torch.tensor(_c, dtype=torch.float32)
        length = torch.tensor(l, dtype=torch.float32)

        with ActivationCache(model) as cache:
            _ = model(inp)
            cls_stack = cache.residual_stack(token_idx=0).cpu()

        for layer in layer_set:
            if layer < 0 or layer >= cls_stack.shape[0]:
                raise ValueError(f"Layer {layer} out of range for stack shape {tuple(cls_stack.shape)}")
            activations[layer].append(cls_stack[layer])
        directions.append(dirs)
        charges.append(charge)
        lengths.append(length)

        batch_idx += 1
        if batch_idx % max(1, total // 10) == 0:
            print(f"Collected {batch_idx}/{total} activation batches")

    return (
        {layer: torch.cat(parts, dim=0).float() for layer, parts in activations.items()},
        torch.cat(directions, dim=0).float(),
        torch.cat(charges, dim=0).float(),
        torch.cat(lengths, dim=0).float(),
    )


@torch.no_grad()
def collect_split_activations(
    model: nn.Module,
    data_dir: Path,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    start: int = 0,
    end: Optional[int] = None,
    n_batches: Optional[int] = None,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, np.ndarray]]:
    """Single backbone pass over ``[start, end)`` producing everything a split
    needs: CLS activations for every requested layer, the event-level labels,
    AND the auxiliary/charge/direction metrics (``batch_auxiliary_metrics``).

    This is the unified collector behind the per-split activation cache: it
    avoids running the backbone once for SAE activations and again for concept
    metrics. ``n_batches=None`` (default) exhausts the window once.
    """
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    layer_set = set(layers)
    activations: Dict[int, List[torch.Tensor]] = {layer: [] for layer in layers}
    directions, charges, lengths = [], [], []
    metrics: Dict[str, List[np.ndarray]] = {}

    batch_iter = iter(dataset)
    total = n_batches if n_batches is not None else max(1, len(dataset))
    batch_idx = 0
    while True:
        if n_batches is not None and batch_idx >= n_batches:
            break
        try:
            (x, l), (y, _c) = next(batch_iter)
        except StopIteration:
            break

        for key, value in batch_auxiliary_metrics(x, l, y).items():
            metrics.setdefault(key, []).append(value)

        inp = (
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(l, dtype=torch.long, device=device),
        )
        dirs = torch.tensor(y, dtype=torch.float32)
        charge = torch.tensor(_c, dtype=torch.float32)
        length = torch.tensor(l, dtype=torch.float32)

        with ActivationCache(model) as cache:
            _ = model(inp)
            cls_stack = cache.residual_stack(token_idx=0).cpu()

        for layer in layer_set:
            if layer < 0 or layer >= cls_stack.shape[0]:
                raise ValueError(f"Layer {layer} out of range for stack shape {tuple(cls_stack.shape)}")
            activations[layer].append(cls_stack[layer])
        directions.append(dirs)
        charges.append(charge)
        lengths.append(length)

        batch_idx += 1
        if batch_idx % max(1, total // 10) == 0:
            print(f"Collected {batch_idx}/{total} split batches [{start},{end})")

    return (
        {layer: torch.cat(parts, dim=0).float() for layer, parts in activations.items()},
        torch.cat(directions, dim=0).float(),
        torch.cat(charges, dim=0).float(),
        torch.cat(lengths, dim=0).float(),
        {k: np.concatenate(v) for k, v in metrics.items()},
    )


def synthetic_activations(
    n_samples: int,
    input_dim: int,
    layers: Sequence[int],
    seed: int,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Structured synthetic activations for smoke tests.

    Produces a base manifold of dimension 6 (cos/sin azimuth/zenith plus two
    independent latents), projects it into ``input_dim`` via a random basis,
    and adds independent noise per layer.
    """
    generator = torch.Generator().manual_seed(seed)
    dirs = torch.empty(n_samples, 2)
    dirs[:, 0] = torch.rand(n_samples, generator=generator) * 2 * math.pi
    dirs[:, 1] = torch.rand(n_samples, generator=generator) * math.pi

    basis = torch.randn(6, input_dim, generator=generator)
    features = torch.stack(
        [
            torch.cos(dirs[:, 0]),
            torch.sin(dirs[:, 0]),
            torch.cos(dirs[:, 1]),
            torch.sin(dirs[:, 1]),
            torch.randn(n_samples, generator=generator),
            torch.randn(n_samples, generator=generator),
        ],
        dim=1,
    )
    base = features @ basis + 0.25 * torch.randn(n_samples, input_dim, generator=generator)
    charge = torch.exp(3.0 + 0.8 * features[:, 2] + 0.3 * features[:, 4])
    lengths = torch.clamp((64 + 16 * features[:, 3] + 8 * features[:, 5]).round(), 1, 127)
    return (
        {layer: base + 0.05 * layer * torch.randn_like(base) for layer in layers},
        dirs,
        charge.float(),
        lengths.float(),
    )


def split_train_val(
    activations: torch.Tensor,
    directions: torch.Tensor,
    charges: torch.Tensor,
    lengths: torch.Tensor,
    val_frac: float,
    seed: int,
) -> Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
]:
    n_samples = activations.shape[0]
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n_samples, generator=generator)
    n_val = max(1, int(round(n_samples * val_frac)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]
    return (
        activations[train_idx], activations[val_idx],
        directions[train_idx], directions[val_idx],
        charges[train_idx], charges[val_idx],
        lengths[train_idx], lengths[val_idx],
    )


def normalize_from_train(
    train_raw: torch.Tensor, val_raw: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-dimension z-score using train statistics; apply to both splits."""
    mu = train_raw.mean(dim=0, keepdim=True)
    sigma = train_raw.std(dim=0, keepdim=True).clamp_min(1e-4)
    return (train_raw - mu) / sigma, (val_raw - mu) / sigma, mu, sigma
