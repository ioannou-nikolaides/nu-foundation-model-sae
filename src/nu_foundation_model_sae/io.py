"""Configuration loading, checkpoint utilities, and PolarBERT model loading.

`load_config` reads a YAML and expands ``${ENV_VAR}`` references so data and
checkpoint paths can come from the environment rather than be baked into the config files.
"""

from __future__ import annotations

import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import yaml

from polarbert.finetuning import SimpleTransformerCls
from polarbert.flash_model import FlashTransformer


# Backbone-model defaults; gets deep-merged with whatever the YAML supplies.
DEFAULT_MODEL_CONFIG: Dict[str, Any] = {
    "model": {
        "embedding_dim": 256,
        "dom_embed_dim": 128,
        "num_heads": 8,
        "num_layers": 8,
        "hidden_size": 1024,
        "lambda_charge": 1.0,
        "use_dom_positions": True,
        "directional": {"hidden_size": 1024},
    },
    "training": {
        "mask_prob": 0.0,
        "lr_scheduler": "constant",
        "initial_lr": 1e-4,
        "weight_decay": 0.01,
    },
    "data": {},
}


# ----------------------------------------------------------------------- utils


def parse_csv_ints(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_floats(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_csv_strings(text: str) -> List[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def unwrap_wandb_value(obj: Any) -> Any:
    """Unwrap W&B exported YAML fields of the form {'value': ...}."""
    if isinstance(obj, dict):
        if set(obj.keys()) == {"value"}:
            return unwrap_wandb_value(obj["value"])
        return {k: unwrap_wandb_value(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unwrap_wandb_value(v) for v in obj]
    return obj


_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def expand_env_vars(obj: Any) -> Any:
    """Recursively replace ``${VAR}`` in string leaves with ``os.environ[VAR]``.

    Unresolved variables are left as-is (the script can decide whether that's
    fatal). Numbers/bools/None pass through untouched.
    """
    if isinstance(obj, str):
        return _ENV_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, dict):
        return {k: expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [expand_env_vars(v) for v in obj]
    return obj


# --------------------------------------------------------------------- configs


def load_config(path: Optional[Path]) -> Dict[str, Any]:
    """Load a YAML config, expand ``${ENV_VAR}`` references, and merge over
    the backbone defaults.

    A config can declare its own keys at the top level (``experiment``, ``data``,
    ``output_dir``, ...) and/or override the PolarBERT model defaults via a
    ``model:`` block.
    """
    config: Dict[str, Any] = dict(DEFAULT_MODEL_CONFIG)
    if path is not None:
        with Path(path).open("r") as f:
            raw = unwrap_wandb_value(yaml.safe_load(f))
        if "config" in raw and isinstance(raw["config"], dict):
            raw = raw["config"]
        config = deep_update(config, raw)
    config = expand_env_vars(config)
    # Always force mask_prob=0 during inference / SAE collection.
    config.setdefault("training", {})
    config["training"]["mask_prob"] = 0.0
    return config


# ---------------------------------------------------------------- checkpoints


def load_checkpoint_state(path: Path, device: torch.device) -> Dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path} does not contain a state dict")

    normalized = {}
    for key, value in state.items():
        if key.startswith("model."):
            normalized[key[len("model.") :]] = value
        else:
            normalized[key] = value
    return normalized


def detect_checkpoint_kind(state_dict: Dict[str, torch.Tensor], requested: str) -> str:
    if requested != "auto":
        return requested
    has_direction_head = any(k.startswith("fc1.") or k.startswith("fc2.") for k in state_dict)
    has_backbone_prefix = any(k.startswith("pretrained_model.") for k in state_dict)
    return "finetuned" if has_direction_head or has_backbone_prefix else "pretraining"


def build_backbone_state(state_dict: Dict[str, torch.Tensor], kind: str) -> Dict[str, torch.Tensor]:
    if kind == "finetuned":
        backbone = {}
        for key, value in state_dict.items():
            if key.startswith("pretrained_model."):
                key = key[len("pretrained_model.") :]
            if key.startswith("embedding.") or key.startswith("transformer_blocks."):
                backbone[key] = value
        return backbone
    return state_dict


def maybe_init_dom_embedding(
    state_dict: Dict[str, torch.Tensor],
    model: nn.Module,
) -> Dict[str, torch.Tensor]:
    """If the checkpoint stores DOM positions + a position embedding instead of
    a pre-computed dom_embedding, materialize the latter so load_state_dict
    finds it."""
    if "embedding.dom_embedding.weight" in state_dict:
        return state_dict

    need = ["embedding.dom_positions", "embedding.position_embedding.weight"]
    if not all(k in state_dict for k in need):
        return state_dict

    dom_pos = state_dict["embedding.dom_positions"]
    pos_w = state_dict["embedding.position_embedding.weight"]
    pos_b = state_dict.get("embedding.position_embedding.bias")

    dom_emb = dom_pos @ pos_w.T
    if pos_b is not None:
        dom_emb = dom_emb + pos_b

    target = model.embedding.dom_embedding.weight
    target_num, target_dim = target.shape
    if dom_emb.shape[1] != target_dim:
        print("Warning: DOM embedding dim mismatch; skipping DOM embedding init")
        return state_dict

    full = torch.zeros((target_num, target_dim), dtype=dom_emb.dtype)
    if dom_emb.shape[0] == target_num - 1:
        full[: dom_emb.shape[0]] = dom_emb
    elif dom_emb.shape[0] == target_num - 2:
        full[1 : 1 + dom_emb.shape[0]] = dom_emb
    else:
        print("Warning: DOM positions size mismatch; skipping DOM embedding init")
        return state_dict

    state_dict = dict(state_dict)
    state_dict["embedding.dom_embedding.weight"] = full
    print("Initialized embedding.dom_embedding.weight from DOM positions")
    return state_dict


def load_polarbert_model(
    checkpoint: Path,
    config: Dict[str, Any],
    device: torch.device,
    checkpoint_kind: str = "auto",
) -> nn.Module:
    """Load the PolarBERT backbone (no head) from ``checkpoint``.

    For finetuned checkpoints, only the backbone weights are loaded; the head
    is loaded separately by :func:`nu_foundation_model_sae.fidelity.build_directional_head`
    when fidelity is being measured.
    """
    raw_state = load_checkpoint_state(checkpoint, device)
    kind = detect_checkpoint_kind(raw_state, checkpoint_kind)

    if kind == "finetuned":
        model = SimpleTransformerCls(config).to(device)
    elif kind == "pretraining":
        model = FlashTransformer(config).to(device)
    else:
        raise ValueError(f"Unknown checkpoint kind: {kind}")

    state_to_load = build_backbone_state(raw_state, kind)
    state_to_load = maybe_init_dom_embedding(state_to_load, model)
    missing, unexpected = model.load_state_dict(state_to_load, strict=False)
    if missing:
        print(f"Warning: missing keys ({len(missing)}): {missing[:8]}")
    if unexpected:
        print(f"Warning: unexpected keys ({len(unexpected)}): {unexpected[:8]}")

    model.eval()
    print(f"Loaded {kind} checkpoint: {checkpoint}")
    print(f"Model class: {model.__class__.__name__}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    return model
