#!/usr/bin/env python
"""Materialize the per-split activation cache in a single backbone pass.

Run once before AuxK hyperparameter selection, the expansion and sparsity grid, the dictionary-seed
runs, reference-dictionary training and the concept analyses, so every downstream driver loads
identical cached events instead of re-running the PolarBERT backbone over the (large) split windows.
Inputs: a config with the checkpoint and data paths. Outputs: one activation cache per split and layer.

    python -m experiments.sae.prepare_splits --config experiments/sae/configs/dictionary_selection.yaml \
        --splits sae_train,sae_reconstruction_val,concept_dev,concept_test,causal_test \
        --layers 3,4,7,8
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from nu_foundation_model_sae.cache import cache_path, collect_or_load_split
from nu_foundation_model_sae.experiments import resolve_device
from nu_foundation_model_sae.io import (
    load_config, load_polarbert_model, parse_csv_ints, parse_csv_strings,
)
from nu_foundation_model_sae.splits import SPLITS


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="YAML with paths.checkpoint/data_dir.")
    p.add_argument("--splits", default=",".join(SPLITS),
                   help="Comma-separated split names to materialize.")
    p.add_argument("--layers", default="3,4,7,8", help="Comma-separated residual-stack layers.")
    p.add_argument("--batch-size", type=int, default=None, help="Override activations.data_batch_size.")
    p.add_argument("--output-root", type=Path, default=None,
                   help="Cache root (defaults to paths.cache_root or NFM_ARTIFACT_ROOT).")
    p.add_argument("--device", default=None)
    p.add_argument("--random-seed", type=int, default=123)
    p.add_argument("--overwrite", action="store_true", help="Rebuild even if a cache exists.")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    paths = cfg["paths"]
    data_dir = Path(paths["data_dir"])
    batch_size = int(args.batch_size or cfg["activations"]["data_batch_size"])
    layers = parse_csv_ints(args.layers)
    split_names = parse_csv_strings(args.splits)

    import os
    output_root = Path(
        args.output_root
        or paths.get("cache_root")
        or os.environ.get("NFM_ARTIFACT_ROOT", paths["output_dir"])
    )
    print(f"Device: {device}")
    print(f"Cache root: {output_root}")
    print(f"Splits: {split_names} | layers: {layers} | batch_size: {batch_size}")

    backbone = load_polarbert_model(
        checkpoint=Path(paths["checkpoint"]), config=cfg, device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )

    summary = []
    for name in split_names:
        acts, directions, charges, lengths, aux, meta = collect_or_load_split(
            model=backbone, data_dir=data_dir, split_name=name, layers=layers,
            batch_size=batch_size, device=device, output_root=output_root,
            use_cache=True, random_seed=args.random_seed, overwrite=args.overwrite,
        )
        path = cache_path(output_root, data_dir, name, layers, batch_size)
        summary.append({"split": name, "n_events": int(meta["n_events"]),
                        "window": [meta["start"], meta["end"]], "path": str(path)})
        print(f"  -> {name}: n_events={meta['n_events']} window=[{meta['start']},{meta['end']}) "
              f"layers={sorted(acts)}")

    print("\nMaterialization summary:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
