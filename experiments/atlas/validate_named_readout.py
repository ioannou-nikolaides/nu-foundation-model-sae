#!/usr/bin/env python
"""Matched-control validation of a single named read-out (Appendix B.1).

Collects layer activations and auxiliary metrics on a named split, encodes them with the SAE,
and validates one candidate latent with `validate_feature_arrays` (association, matched
controls, bootstrap confidence intervals and, optionally, a causal removal test).

All experiment-specific choices come from the YAML config. The reusable validation logic lives
under `nu_foundation_model_sae.concept_validation`.
Outputs: summary.md, CSV tables, validation_results.json and metadata.json in the output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.atlas.validate_readouts import (
    batch_auxiliary_metrics,
    collect_activations_and_aux_metrics,
    encode_sae,
    load_sae,
    resolve_device,
    resolve_output_dir,
)
from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays
from nu_foundation_model_sae.fidelity import angular_error_deg, build_directional_head, collect_fidelity_set
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


def _collect_fidelity_aux_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor) -> dict[str, np.ndarray]:
    """Compute auxiliary metrics for a fidelity-set tensor batch-by-batch."""
    batch_size = 512
    n = fid_x.shape[0]
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, n, batch_size):
        xb = fid_x[start : start + batch_size].cpu().numpy()
        lb = fid_l[start : start + batch_size].cpu().numpy()
        m = batch_auxiliary_metrics(xb, lb, y=None)
        for k, v in m.items():
            parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sae-checkpoint", type=Path, default=None)
    parser.add_argument("--n-batches", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--split", default=None,
                        help="Named split for the validation set (e.g. concept_test).")
    parser.add_argument("--causal-split", default=None,
                        help="Named split for the causal fidelity set (e.g. causal_test).")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)
    if args.n_batches is not None:
        cfg.setdefault("activations", {})["n_batches"] = args.n_batches
    if args.batch_size is not None:
        cfg.setdefault("activations", {})["data_batch_size"] = args.batch_size
    if args.split is not None:
        cfg.setdefault("activations", {})["split"] = args.split
    if args.causal_split is not None:
        cfg.setdefault("causal_ablation", {})["split"] = args.causal_split
    if args.no_plots:
        cfg.setdefault("plots", {})["enabled"] = False

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}")
    print(f"Output: {out_dir}")

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    layer = int(cfg["activations"].get("layer", sae_ckpt.get("layer", 8)))
    batch_size = int(cfg["activations"]["data_batch_size"])
    data_dir = Path(cfg["paths"]["data_dir"])
    checkpoint = Path(cfg["paths"]["checkpoint"])

    backbone = load_polarbert_model(
        checkpoint=checkpoint,
        config=cfg,
        device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    split_name = cfg["activations"].get("split")
    if split_name:
        win_start, win_end = resolve_split(split_name)
        n_batches = None  # exhaust the validation split window
        print(f"Validation split {split_name!r} window [{win_start},{win_end}) "
              f"(~{effective_window_size(win_start, win_end, batch_size)} events)")
    else:
        win_start, win_end = 0, None
        n_batches = int(cfg["activations"]["n_batches"])
    acts, metrics = collect_activations_and_aux_metrics(
        model=backbone,
        data_dir=data_dir,
        layer=layer,
        n_batches=n_batches,
        batch_size=batch_size,
        device=device,
        start=win_start,
        end=win_end,
    )
    z = encode_sae(sae, acts, mu, sigma, device, batch_size)

    # --- optional causal removal setup ---
    model_components: dict | None = None
    causal_cfg = cfg.get("causal_ablation", {})
    if causal_cfg.get("enabled", False):
        head_model = build_directional_head(backbone, checkpoint, cfg, device)
        if head_model is not None:
            n_fidelity = int(causal_cfg.get("n_fidelity_events", 8192))
            causal_split = causal_cfg.get("split")
            c_start, c_end = (0, None)
            if causal_split:
                c_start, c_end = resolve_split(causal_split)
                n_fidelity = min(n_fidelity, effective_window_size(c_start, c_end, batch_size))
                print(f"Causal fidelity from split {causal_split!r} [{c_start},{c_end}) (n={n_fidelity})")
            print(f"Collecting {n_fidelity} fidelity events for the causal removal test...")
            fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
                head_model=head_model,
                data_dir=data_dir,
                n_events=n_fidelity,
                batch_size=batch_size,
                device=device,
                start=c_start,
                end=c_end,
            )
            fid_aux_metrics = _collect_fidelity_aux_metrics(fid_x, fid_l)
            model_components = {
                "backbone": backbone,
                "head_model": head_model,
                "sae": sae,
                "layer": layer,
                "mu": mu,
                "sigma": sigma,
                "fid_x": fid_x,
                "fid_l": fid_l,
                "fid_truths": fid_truths,
                "fid_base": fid_base,
                "fid_aux_metrics": fid_aux_metrics,
                "z_full": z,
                "device": device,
                "batch_size": batch_size,
            }
            print(f"Fidelity set shape: {fid_x.shape}, aux metrics keys: {list(fid_aux_metrics.keys())}")
        else:
            print("No directional head found in checkpoint; the causal removal test will be skipped.")

    result = validate_feature_arrays(
        z=z,
        metrics=metrics,
        cfg=cfg,
        out_dir=out_dir,
        model_components=model_components,
    )

    metadata = {
        "cfg": cfg,
        "device": str(device),
        "sae_checkpoint": str(sae_path),
        "n_events": int(z.shape[0]),
        "n_latents": int(z.shape[1]),
        "causal_ablation_ran": model_components is not None,
        "outputs": [
            "summary.md",
            "association.csv",
            "artifact_variable_checks.csv",
            "prespecified_length_checks.csv",
            "n_pulses_bin_checks.csv",
            "matched_controls.csv",
            "bootstrap_confidence_intervals.csv",
            "causal_ablation.csv",
            "validation_results.json",
            "top_events_top<K>.csv",
            "plots/",
        ],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))
    print(json.dumps({
        "out_dir": str(out_dir),
        "latent_id": result["latent_id"],
        "interpretation_label": result["interpretation_label"],
    }, indent=2))


if __name__ == "__main__":
    main()
