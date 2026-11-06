#!/usr/bin/env python
"""AuxK hyperparameter selection (Table 2), or a 2x2x2 factorial over (encoder_init, AuxK, BatchTopK).

The sweep kind is selected by ``cfg.sweep`` (``"factorial"`` or ``"hyperparameter_sweep"``)
and can be overridden on the CLI.

    python -m experiments.sae.select_auxk_hyperparameters --config experiments/sae/configs/auxk_selection.yaml

The ``hyperparameter_sweep`` kind is the AuxK hyperparameter selection reported in Table 2.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nu_foundation_model_sae.experiments import run_ablation
from nu_foundation_model_sae.io import load_config


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sweep", choices=["factorial", "hyperparameter_sweep"], default=None,
                   help="Override cfg.sweep.")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--entry-index", type=int, default=None,
                   help="Run only this hyperparameter-sweep entry (for concurrent array parallelism).")
    p.add_argument("--layer", type=int, default=None,
                   help="Override matched.layer (per-layer AuxK sweep).")
    p.add_argument("--expansion", type=float, default=None,
                   help="Override matched.expansion.")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.sweep is not None:
        cfg["sweep"] = args.sweep
    if args.smoke:
        cfg.setdefault("smoke", {})["enabled"] = True
    if args.output_dir is not None:
        cfg.setdefault("paths", {})["output_dir"] = str(args.output_dir)
    if args.device is not None:
        cfg["device"] = args.device
    if args.entry_index is not None:
        cfg["entry_index"] = args.entry_index
    if args.layer is not None:
        cfg.setdefault("matched", {})["layer"] = args.layer
    if args.expansion is not None:
        cfg.setdefault("matched", {})["expansion"] = args.expansion

    run_ablation(cfg)


if __name__ == "__main__":
    main()
