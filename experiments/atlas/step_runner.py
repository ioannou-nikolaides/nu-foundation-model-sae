"""Shared helpers for the dictionary-comparison drivers: guarded step runner,
atomic array writes and loading of the frozen backbone and direction head."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from experiments.direction_head.compute_head_aligned_sensitivity import (  # noqa: F401
    Manifest,
    run_step,
    _safe_savez,
    _mpl,
)


def load_backbone_head(cfg: dict[str, Any], device):
    """Frozen backbone + DirectionalHead, params requires_grad=False."""
    from nu_foundation_model_sae.io import load_polarbert_model
    from nu_foundation_model_sae.fidelity import build_directional_head

    backbone = load_polarbert_model(
        Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto")
    )
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found in checkpoint.")
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = False
    return backbone, head
