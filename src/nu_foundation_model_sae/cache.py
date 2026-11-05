"""Per-split activation cache.

Running the PolarBERT backbone over the 750k-event ``sae_train`` window is the
dominant cost of the pipeline, and every run (hyperparameter selection, seed replication, final
train, concept discovery/validation) would otherwise repeat it. This module
materializes each named split's CLS activations + event labels + auxiliary
metrics to a single ``.pt`` on scratch, keyed by ``(split, layers, batch_size,
data_hash)``. Downstream jobs load identical cached events, which both saves
compute and guarantees reproducibility across experiments.
"""

from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from .data import collect_split_activations
from .splits import effective_window_size, resolve_split, split_data_hash

CACHE_SUBDIR = "activation_cache"


def cache_path(
    output_root: Path,
    data_dir: Path,
    split_name: str,
    layers: Sequence[int],
    batch_size: int,
) -> Path:
    layer_tag = "-".join(str(int(l)) for l in sorted(set(layers)))
    data_hash = split_data_hash(data_dir)
    fname = f"acts_{split_name}_L{layer_tag}_bs{batch_size}_{data_hash}.pt"
    return Path(output_root) / CACHE_SUBDIR / fname


def _layers_in_filename(name: str) -> Optional[set]:
    """Parse the ``L<a>-<b>-...`` layer tag out of a cache filename."""
    import re
    m = re.search(r"_L([0-9-]+)_bs", name)
    if not m:
        return None
    return {int(x) for x in m.group(1).split("-") if x != ""}


def _shipped_cache(split_name: str, layers: Sequence[int]) -> Optional[Path]:
    """Single-layer activation cache shipped in the artifact archive
    (``$NFM_ARTIFACT_ROOT/activations/layer<L>_<split>.pt``), if present."""
    root = os.environ.get("NFM_ARTIFACT_ROOT")
    if not root or len(list(layers)) != 1:
        return None
    path = Path(root) / "activations" / f"layer{int(list(layers)[0])}_{split_name}.pt"
    return path if path.exists() else None


def find_compatible_cache(
    output_root: Path,
    data_dir: Path,
    split_name: str,
    layers: Sequence[int],
    batch_size: int,
) -> Optional[Path]:
    """Return a cache file for this split whose cached layers are a superset of
    ``layers`` (preferring an exact match). Lets a single-layer request reuse a
    materialized multi-layer cache instead of re-running the backbone.

    Layer sets are read from the filename, so no large file is loaded to probe.
    """
    exact = cache_path(output_root, data_dir, split_name, layers, batch_size)
    if exact.exists():
        return exact
    shipped = _shipped_cache(split_name, layers)
    if shipped is not None:
        return shipped
    want = {int(l) for l in layers}
    data_hash = split_data_hash(data_dir)
    cache_dir = Path(output_root) / CACHE_SUBDIR
    if not cache_dir.exists():
        return None
    candidates = []
    for p in cache_dir.glob(f"acts_{split_name}_L*_bs{batch_size}_{data_hash}.pt"):
        have = _layers_in_filename(p.name)
        if have is not None and want.issubset(have):
            candidates.append((len(have), p))
    if not candidates:
        return None
    # Prefer the smallest superset (least memory to load).
    candidates.sort(key=lambda t: t[0])
    return candidates[0][1]


def save_split_cache(
    path: Path,
    acts_by_layer: Dict[int, torch.Tensor],
    directions: torch.Tensor,
    charges: torch.Tensor,
    lengths: torch.Tensor,
    aux_metrics: Dict[str, np.ndarray],
    meta: Dict[str, object],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "acts_by_layer": {int(k): v for k, v in acts_by_layer.items()},
            "directions": directions,
            "charges": charges,
            "lengths": lengths,
            "aux_metrics": {k: np.asarray(v) for k, v in aux_metrics.items()},
            "meta": meta,
        },
        path,
    )


def load_split_cache(
    path: Path,
    layers: Sequence[int],
    batch_size: int,
    data_dir: Path,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor,
           Dict[str, np.ndarray], Dict[str, object]]:
    """Load a cache, validating it covers the requested layers and matches the
    requested ``batch_size``/``data_dir``. Raises on a stale/mismatched cache."""
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    meta = blob["meta"]
    if int(meta.get("batch_size", -1)) != int(batch_size):
        raise ValueError(
            f"Cache {path} batch_size={meta.get('batch_size')} != requested {batch_size}"
        )
    shipped = path.parent.name == "activations"  # archive caches are keyed by split name, not by data path
    if not shipped and str(meta.get("data_hash")) != split_data_hash(data_dir):
        raise ValueError(
            f"Cache {path} data_hash mismatch (built for a different data_dir)"
        )
    missing = [int(l) for l in layers if int(l) not in blob["acts_by_layer"]]
    if missing:
        raise ValueError(
            f"Cache {path} missing layers {missing}; has {sorted(blob['acts_by_layer'])}"
        )
    return (
        {int(k): v for k, v in blob["acts_by_layer"].items()},
        blob["directions"],
        blob["charges"],
        blob["lengths"],
        {k: np.asarray(v) for k, v in blob["aux_metrics"].items()},
        meta,
    )


def collect_or_load_split(
    model: Optional[nn.Module],
    data_dir: Path,
    split_name: str,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    output_root: Path,
    use_cache: bool = True,
    random_seed: int = 123,
    overwrite: bool = False,
) -> Tuple[Dict[int, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor,
           Dict[str, np.ndarray], Dict[str, object]]:
    """Return a split's cached tensors, materializing them if needed.

    If a valid cache exists and ``use_cache`` is set, it is loaded (``model``
    may be ``None``). Otherwise a single backbone pass over the split window is
    run, the result saved, and returned. ``np.random`` is seeded before the
    pass so the within-window event set is reproducible.
    """
    start, end = resolve_split(split_name)
    path = cache_path(output_root, data_dir, split_name, layers, batch_size)

    if use_cache and not overwrite:
        hit = find_compatible_cache(output_root, data_dir, split_name, layers, batch_size)
        if hit is not None:
            try:
                result = load_split_cache(hit, layers, batch_size, data_dir)
                print(f"[cache] loaded split {split_name!r} from {hit} "
                      f"(n_events={int(result[1].shape[0])}, requested layers={sorted(set(layers))})")
                return result
            except (ValueError, KeyError) as exc:
                print(f"[cache] ignoring stale cache {hit}: {exc}")

    if model is None:
        raise ValueError(
            f"No usable cache for split {split_name!r} at {path} and no model "
            f"provided to build one."
        )

    np.random.seed(random_seed)
    eff = effective_window_size(start, end, batch_size)
    print(f"[cache] materializing split {split_name!r} window [{start},{end}) "
          f"(~{eff} events) layers={sorted(set(layers))} ...")
    acts, directions, charges, lengths, aux = collect_split_activations(
        model=model, data_dir=data_dir, layers=layers, batch_size=batch_size,
        device=device, start=start, end=end, n_batches=None,
    )
    meta = {
        "split_name": split_name,
        "start": int(start),
        "end": int(end),
        "layers": sorted(int(l) for l in set(layers)),
        "batch_size": int(batch_size),
        "data_hash": split_data_hash(data_dir),
        "data_dir": str(data_dir),
        "n_events": int(directions.shape[0]),
        "random_seed": int(random_seed),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    if use_cache:
        save_split_cache(path, acts, directions, charges, lengths, aux, meta)
        print(f"[cache] wrote {path} (n_events={meta['n_events']})")
    return acts, directions, charges, lengths, aux, meta
