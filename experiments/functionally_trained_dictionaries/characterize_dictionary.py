#!/usr/bin/env python
"""Post-training characterization: functionally_trained SAE vs. canonical activation SAE.

Side-by-side comparison on `sae_reconstruction_val` (never used for concept
selection): output fidelity (the functionally_trained SAE should WIN -- that is its training
objective), activation-space R2 at the hook (the functionally_trained SAE may LOSE --
expected, a known pure-functionally_trained trade-off), patched-pass angular error vs. truth
(must stay near the ~58.4 deg backbone baseline), dead latents / firing-rate
density, and an off-distribution check (||reconstruction - x|| and
cosine(reconstruction, x) in raw activation space).

Reuses existing primitives throughout: `evaluate_topk_sae` (activation-space
metrics, unchanged by the training objective since it just runs the model's
standard forward), `fidelity_metrics` (aggregation output-fidelity numbers,
identical convention to every fidelity report in this program), and
`patch_latents` with an empty ops list (full, unmodified SAE reconstruction
patched in) for the per-event arrays needed for medians and the vs.-truth
metric.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.atlas.validate_readouts import load_sae, resolve_device
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.concept_validation.interventions import patch_latents
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.eval import evaluate_topk_sae
from nu_foundation_model_sae.fidelity import (
    angular_error_deg,
    build_directional_head,
    collect_fidelity_set,
    fidelity_metrics,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


def characterize_one(
    name: str,
    sae_path: Path,
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    val_raw: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_truths: torch.Tensor,
    fid_base: torch.Tensor,
    device: torch.device,
    batch_size: int,
) -> dict[str, Any]:
    sae, mu, sigma, ckpt = load_sae(sae_path, device)
    sae.eval()
    layer = int(ckpt.get("layer", 8))

    val_raw_d = val_raw.to(device)
    val_norm = (val_raw_d - mu) / sigma
    act_metrics = evaluate_topk_sae(sae, val_norm, val_raw_d, mu, sigma, device)

    fid = fidelity_metrics(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, device, batch_size)

    baseline_err = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()
    delta_ang_err, prediction_shift = patch_latents(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, ops=[], device=device, batch_size=batch_size)
    patched_vs_truth = baseline_err + delta_ang_err

    with torch.no_grad():
        x_hat_norm, z, _losses = sae(val_norm)
        x_hat_raw = x_hat_norm * sigma + mu
        recon_err = (x_hat_raw - val_raw_d).norm(dim=-1)
        x_norm_l2 = val_raw_d.norm(dim=-1).clamp_min(1e-12)
        cos_sim = torch.nn.functional.cosine_similarity(x_hat_raw, val_raw_d, dim=-1)

    return {
        "name": name,
        "checkpoint": str(sae_path),
        "objective": ckpt.get("row", {}).get("objective", "activation_mse"),
        # Output fidelity (functionally_trained should win).
        "fid_angle_sae_mean": fid["fid_angle_sae"],
        "fid_angle_sae_median": float(np.median(prediction_shift)),
        "fid_angle_mean_ablation": fid["fid_angle_mean"],
        "fid_recovered": fid["fid_recovered"],
        # Patched-pass angular error vs truth (must stay near ~58.4 deg baseline).
        "patched_vs_truth_mean": float(np.mean(patched_vs_truth)),
        "patched_vs_truth_median": float(np.median(patched_vs_truth)),
        "baseline_vs_truth_mean": float(np.mean(baseline_err)),
        # Activation-space fidelity (functionally_trained may lose -- expected).
        "r2_raw": act_metrics.r2_raw,
        "r2_norm": act_metrics.r2_norm,
        "mse_raw": act_metrics.mse_raw,
        # Dictionary health.
        "dead_latents": act_metrics.dead_latents,
        "alive_gt_1pct": act_metrics.alive_gt_1pct,
        "effective_alive_latents": act_metrics.effective_alive_latents,
        "avg_l0": act_metrics.avg_l0,
        "frac_dense_gt_10pct": act_metrics.frac_dense_gt_10pct,
        "frac_dense_gt_50pct": act_metrics.frac_dense_gt_50pct,
        "decoder_cos_max_mean": act_metrics.decoder_cos_max_mean,
        "l2_ratio": act_metrics.l2_ratio,
        # Off-distribution check (known pure-functionally_trained pathology: reconstructing far
        # off the activation manifold while still preserving the output).
        "recon_minus_x_norm_mean": float(recon_err.mean()),
        "recon_minus_x_norm_median": float(recon_err.median()),
        "recon_x_cosine_mean": float(cos_sim.mean()),
        "recon_x_cosine_median": float(cos_sim.median()),
        "recon_x_cosine_p05": float(torch.quantile(cos_sim, 0.05)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--canonical-checkpoint", type=Path, required=True)
    parser.add_argument("--functionally_trained-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nOutput: {out_dir}")

    batch_size = int(cfg["activations"]["data_batch_size"])
    layer = int(cfg["sae"]["layer"])
    data_dir = Path(cfg["paths"]["data_dir"])
    cache_root = Path(cfg["paths"]["cache_root"])

    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head_model = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head_model is None:
        raise SystemExit("No directional head found.")

    val_acts, _d, _c, _l, _aux, _m = collect_or_load_split(
        model=backbone, data_dir=data_dir, split_name="sae_reconstruction_val", layers=[layer],
        batch_size=batch_size, device=device, output_root=cache_root, use_cache=True,
    )
    val_raw = val_acts[layer]

    start, end = resolve_split("sae_reconstruction_val")
    n_fid = effective_window_size(start, end, batch_size)
    print(f"Collecting {n_fid} fidelity events from sae_reconstruction_val [{start},{end})...")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(head_model, data_dir, n_fid, batch_size, device, start=start, end=end)

    rows = []
    for name, path in (("canonical_activation_sae", args.canonical_checkpoint), ("functionally_trained_output_sae", args.functionally_preserving_checkpoint)):
        print(f"\n=== Characterizing {name} ({path}) ===")
        row = characterize_one(name, path, backbone, head_model, val_raw, fid_x, fid_l, fid_truths, fid_base, device, batch_size)
        rows.append(row)
        for k, v in row.items():
            if k not in ("name", "checkpoint", "objective"):
                print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")

    write_csv(out_dir / "characterization_table.csv", rows)

    canon, functionally_trained = rows[0], rows[1]
    checks = {
        "functionally_trained_fidelity_beats_canonical_mean": bool(functionally_trained["fid_angle_sae_mean"] < canon["fid_angle_sae_mean"]),
        "functionally_trained_fid_recovered_beats_canonical": bool(functionally_trained["fid_recovered"] > canon["fid_recovered"]),
        "canonical_fid_angle_sae_mean": canon["fid_angle_sae_mean"],
        "functionally_trained_fid_angle_sae_mean": functionally_trained["fid_angle_sae_mean"],
    }
    # Sanity 4, GRADED (see the the corresponding analysis method note for the full
    # rationale). The task's original form hard-fails unless the functionally_trained SAE beats
    # the canonical activation SAE on output fidelity, on the assumption that
    # the functionally_trained objective must win its own metric. Three increasingly-careful
    # training attempts (jobs //: 53.3° -> 1.99° ->
    # 1.28°) show the functionally_trained SAE converges *stably* to a genuine, high-fidelity
    # functional reconstruction (~1.3°, cos ~0.9992 with the head output) but
    # cannot beat the canonical 0.65° -- and cannot be pushed lower without the
    # scale-invariance instability reasserting (the head normalizes away output
    # magnitude, so the output loss is scale-degenerate). Per the run owner's
    # explicit guidance, a stably-converged functionally_trained dictionary that simply lacks
    # fidelity HEADROOM over the activation SAE is a genuine finding, not a
    # broken run, and the concept analysis should proceed on it. We therefore
    # hard-fail ONLY on catastrophic fidelity (training genuinely broke, e.g.
    # attempt 1's 53°); otherwise we record "no fidelity headroom" and proceed.
    catastrophic_deg = float(cfg.get("sanity", {}).get("catastrophic_fidelity_deg", 5.0))
    functionally_trained_fid = float(functionally_trained["fid_angle_sae_mean"])
    checks["catastrophic_fidelity_deg_threshold"] = catastrophic_deg
    checks["training_catastrophic"] = bool(functionally_trained_fid > catastrophic_deg)
    checks["functionally_trained_fidelity_headroom_over_canonical"] = bool(functionally_trained_fid < canon["fid_angle_sae_mean"])
    print(f"\n[sanity 4] functionally_trained output fidelity: {functionally_trained_fid:.4f}° vs canonical {canon['fid_angle_sae_mean']:.4f}° "
          f"(beats canonical: {checks['functionally_trained_fidelity_beats_canonical_mean']})")
    if checks["training_catastrophic"]:
        raise SystemExit(
            f"Sanity 4 FAILED (CATASTROPHIC): functionally_trained SAE output fidelity ({functionally_trained_fid:.4f}°) exceeds the "
            f"catastrophic-fidelity floor ({catastrophic_deg}°) -- training genuinely did not converge to a "
            f"functional reconstruction. Stop before any concept analysis."
        )
    if not checks["functionally_trained_fidelity_beats_canonical_mean"]:
        print(
            f"[sanity 4] NOTE: functionally_trained SAE ({functionally_trained_fid:.4f}°) does not beat the canonical activation SAE "
            f"({canon['fid_angle_sae_mean']:.4f}°), but IS a genuine high-fidelity functional reconstruction "
            f"(<{catastrophic_deg}° floor). Recording 'no fidelity headroom' and PROCEEDING to the concept "
            f"analysis -- this is a reportable result about the functionally_trained objective on a scale-normalizing head, "
            f"not a training failure. See the corresponding analysis."
        )
    else:
        print("[sanity 4] OK: functionally_trained SAE beats the canonical activation SAE on output fidelity.")
    write_json(out_dir / "sanity_check_4.json", checks)
    print(json.dumps({"out_dir": str(out_dir), "functionally_trained_fid_deg": functionally_trained_fid, "headroom": checks["functionally_trained_fidelity_beats_canonical_mean"]}, indent=2))


if __name__ == "__main__":
    main()
