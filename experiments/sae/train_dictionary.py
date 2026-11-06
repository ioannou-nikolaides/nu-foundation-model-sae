#!/usr/bin/env python
"""Train Top-K / BatchTopK sparse dictionaries over a grid of layers, k, expansion, learning rate and seed.

Supports Sec. 2.2 and Tables 1-2 (expansion and sparsity grid, dictionary seeds, per-layer
dictionaries, reference dictionary). Reads a YAML config (see
``experiments/sae/configs/dictionary_selection.yaml`` for the schema). All
substantive logic lives in :func:`nu_foundation_model_sae.experiments.run_grid`.

    python -m experiments.sae.train_dictionary --config experiments/sae/configs/reference_dictionary.yaml
    python -m experiments.sae.train_dictionary --config experiments/sae/configs/reference_dictionary.yaml --smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nu_foundation_model_sae.experiments import run_grid
from nu_foundation_model_sae.io import (
    load_config,
    parse_csv_floats,
    parse_csv_ints,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True, help="Path to YAML config.")
    p.add_argument("--smoke", action="store_true", help="Override smoke.enabled = true.")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Override paths.output_dir (useful for concurrent output dirs).")
    p.add_argument("--device", default=None, help="Override cfg.device (auto/cpu/cuda).")
    p.add_argument("--layers", default=None, help="Comma-separated layer override.")
    p.add_argument("--k-values", default=None, help="Comma-separated k override.")
    p.add_argument("--expansion-values", default=None, help="Comma-separated expansion override.")
    p.add_argument("--lr-values", default=None, help="Comma-separated learning-rate override.")
    p.add_argument("--seeds", default=None, help="Comma-separated seed override.")
    p.add_argument("--train-split", default=None, help="Override activations.train_split.")
    p.add_argument("--val-split", default=None, help="Override activations.val_split.")
    p.add_argument("--no-cache", action="store_true", help="Disable the per-split activation cache.")
    p.add_argument("--epochs", type=int, default=None, help="Override training.epochs.")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.smoke:
        cfg.setdefault("smoke", {})["enabled"] = True
    if args.output_dir is not None:
        cfg.setdefault("paths", {})["output_dir"] = str(args.output_dir)
    if args.device is not None:
        cfg["device"] = args.device
    if args.train_split is not None:
        cfg.setdefault("activations", {})["train_split"] = args.train_split
    if args.val_split is not None:
        cfg.setdefault("activations", {})["val_split"] = args.val_split
    if args.no_cache:
        cfg.setdefault("activations", {})["use_cache"] = False
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    if args.layers is not None:
        cfg.setdefault("sae", {})["layers"] = parse_csv_ints(args.layers)
    if args.k_values is not None:
        cfg.setdefault("sae", {})["k_values"] = parse_csv_ints(args.k_values)
    if args.expansion_values is not None:
        cfg.setdefault("sae", {})["expansion_values"] = parse_csv_floats(args.expansion_values)
    if args.lr_values is not None:
        cfg.setdefault("sae", {})["lr_values"] = parse_csv_floats(args.lr_values)
    if args.seeds is not None:
        cfg.setdefault("sae", {})["seeds"] = parse_csv_ints(args.seeds)

    run_grid(cfg)


if __name__ == "__main__":
    main()
