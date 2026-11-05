#!/usr/bin/env python
"""Region-specific causal removal for detector-geometry candidate latents.

Causal question: does removing an inner/outer geometry latent selectively disrupt
direction reconstruction for events in the *corresponding* detector region?

For each target latent we zero it (SAE forward hook at the chosen layer) on a
held-out fidelity set, measure the per-event change in angular error and the
prediction shift, and aggregation over geometry regions (outer = top r_c percentile,
inner = bottom r_c percentile, all). We compare the target's regional effect to a
matched-firing-rate control set. A latent is *region-selective* when ablating it
hurts its own region more than the other region AND more than matched controls.

Reuses the clean/readout causal primitives (collect_fidelity_set,
build_directional_head, ablate_latent, select_control_latents); only the region
masks (geometry percentiles) and the regional aggregation/verdict are new.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry, batch_geometry_metrics, percentile_masks,
)
from nu_foundation_model_sae.concept_validation.interventions import (
    ablate_latent, select_control_latents,
)
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import build_directional_head, collect_fidelity_set
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import resolve_split

from experiments.atlas.validate_readouts import (
    encode_sae, load_sae, resolve_device, resolve_output_dir,
)


@torch.no_grad()
def collect_fidelity_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor,
                             geo: DetectorGeometry, batch_size: int = 512) -> Dict[str, np.ndarray]:
    """Auxiliary + geometry metrics for a fidelity-set tensor, batch-by-batch."""
    parts: Dict[str, List[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[start:start + batch_size].cpu().numpy()
        lb = fid_l[start:start + batch_size].cpu().numpy()
        m = batch_auxiliary_metrics(xb, lb, y=None)
        m.update(batch_geometry_metrics(xb, lb, geo))
        for k, v in m.items():
            parts.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in parts.items()}


@torch.no_grad()
def collect_fid_latents(backbone: torch.nn.Module, fid_x: torch.Tensor, fid_l: torch.Tensor,
                        sae, mu, sigma, layer: int, device: torch.device,
                        batch_size: int = 256) -> np.ndarray:
    """Encode the fidelity set to SAE latents z (N, D) for control selection."""
    acts: List[torch.Tensor] = []
    for start in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[start:start + batch_size].to(device)
        lb = fid_l[start:start + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            cls_stack = cache.residual_stack(token_idx=0).cpu()
        acts.append(cls_stack[layer])
    acts_t = torch.cat(acts, dim=0).float()
    return encode_sae(sae, acts_t, mu, sigma, device, batch_size)


def region_masks(metrics: Dict[str, np.ndarray], concept: Dict[str, Any]) -> Tuple[Dict[str, np.ndarray], str, str]:
    """Outer / inner / all_events masks from the concept percentile contrast."""
    variable = concept["variable"]
    pos_cfg, neg_cfg = concept["positive"], concept["negative"]
    pos_name = str(pos_cfg.get("name", "outer"))
    neg_name = str(neg_cfg.get("name", "inner"))
    positive, negative = percentile_masks(
        metrics[variable],
        positive_percentile_min=pos_cfg.get("percentile_min"),
        negative_percentile_max=neg_cfg.get("percentile_max"),
    )
    masks = {
        pos_name: positive,
        neg_name: negative,
        "all_events": np.ones(len(metrics[variable]), dtype=bool),
    }
    return masks, pos_name, neg_name


def aggregation(delta: np.ndarray, shift: np.ndarray, masks: Dict[str, np.ndarray],
              latent_id: int, ablation_type: str) -> List[Dict[str, Any]]:
    rows = []
    for name, mask in masks.items():
        n = int(mask.sum())
        rows.append({
            "latent": int(latent_id), "ablation_type": ablation_type, "region": name,
            "n_events": n,
            "mean_delta_ang_err": float(np.mean(delta[mask])) if n else float("nan"),
            "mean_prediction_shift": float(np.mean(shift[mask])) if n else float("nan"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sae-checkpoint", type=Path, default=None)
    parser.add_argument("--sensor-geometry", type=Path, default=None)
    parser.add_argument("--target-latents", default=None, help="Comma-separated override.")
    parser.add_argument("--causal-split", default=None)
    parser.add_argument("--layer", type=int, default=None,
                        help="Residual-stack layer (overrides config; pair with the "
                             "matching per-layer SAE checkpoint).")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)
    if args.sensor_geometry is not None:
        cfg.setdefault("paths", {})["sensor_geometry"] = str(args.sensor_geometry)
    if args.target_latents is not None:
        cfg.setdefault("causal_ablation", {})["target_latents"] = [int(x) for x in args.target_latents.split(",") if x.strip()]
    if args.causal_split is not None:
        cfg.setdefault("causal_ablation", {})["split"] = args.causal_split
    if args.layer is not None:
        cfg.setdefault("activations", {})["layer"] = args.layer

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}\nOutput: {out_dir}")

    causal_cfg = cfg["causal_ablation"]
    batch_size = int(cfg["activations"]["data_batch_size"])
    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    layer = int(cfg["activations"].get("layer", sae_ckpt.get("layer", 8)))
    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))

    backbone = load_polarbert_model(
        checkpoint=Path(cfg["paths"]["checkpoint"]), config=cfg, device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    head_model = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head_model is None:
        raise SystemExit("No directional head found in checkpoint; cannot run causal ablation.")

    causal_split = causal_cfg.get("split", "causal_test")
    c_start, c_end = resolve_split(causal_split)
    n_fidelity = int(causal_cfg.get("n_fidelity_events", 8192))
    print(f"Causal fidelity from split {causal_split!r} [{c_start},{c_end}) (n={n_fidelity})")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
        head_model=head_model, data_dir=Path(cfg["paths"]["data_dir"]),
        n_events=n_fidelity, batch_size=batch_size, device=device, start=c_start, end=c_end,
    )
    print(f"Fidelity set: {fid_x.shape[0]} events")

    fid_metrics = collect_fidelity_metrics(fid_x, fid_l, geo)
    masks, pos_name, neg_name = region_masks(fid_metrics, cfg["concept"])
    print(f"Regions: {pos_name}={int(masks[pos_name].sum())}, {neg_name}={int(masks[neg_name].sum())}, "
          f"all={int(masks['all_events'].sum())}")

    z_full = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)

    targets = [int(t) for t in causal_cfg.get("target_latents", [])]
    ctrl_cfg = causal_cfg.get("control_latents", {"mode": "matched_firing_rate", "n": 20})
    replacement = str(causal_cfg.get("replacement", "zero"))

    all_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    def _abl(lid: int):
        return ablate_latent(backbone, head_model, sae, layer, mu, sigma,
                             fid_x, fid_l, fid_base, fid_truths, lid, replacement, device, batch_size)

    for target in targets:
        print(f"\nAblating target latent {target}...")
        d_t, s_t = _abl(target)
        all_rows.extend(aggregation(d_t, s_t, masks, target, "target"))

        ctrl_ids = select_control_latents(z_full, target, int(ctrl_cfg.get("n", 20)),
                                          str(ctrl_cfg.get("mode", "matched_firing_rate")))
        ctrl_region_deltas: Dict[str, List[float]] = {k: [] for k in masks}
        for cid in ctrl_ids:
            d_c, s_c = _abl(cid)
            for r in aggregation(d_c, s_c, masks, cid, "control"):
                all_rows.append(r)
                ctrl_region_deltas[r["region"]].append(r["mean_delta_ang_err"])

        target_pos = float(np.mean(d_t[masks[pos_name]])) if masks[pos_name].sum() else float("nan")
        target_neg = float(np.mean(d_t[masks[neg_name]])) if masks[neg_name].sum() else float("nan")
        # Verdict against the control DISTRIBUTION, not just its mean. The "outer >
        # inner" half is near-automatic (inner Δerr drifts slightly negative for every
        # latent), so it is necessary but not sufficient. The decisive test is whether
        # the target's outer effect (a) clears a magnitude floor that is meaningful
        # against the ~58° backbone error and (b) sits beyond `z_threshold` sigma of the
        # matched-control outer distribution. Defaults are deliberately strict — these
        # effects are hundredths of a degree, i.e. causally negligible.
        cpos = np.asarray(ctrl_region_deltas[pos_name], dtype=np.float64)
        cpos = cpos[np.isfinite(cpos)]
        ctrl_pos_mean = float(cpos.mean()) if cpos.size else float("nan")
        ctrl_pos_std = float(cpos.std()) if cpos.size else float("nan")
        z_pos = ((target_pos - ctrl_pos_mean) / ctrl_pos_std
                 if cpos.size and ctrl_pos_std > 0 else float("nan"))
        mag_floor = float(causal_cfg.get("min_effect_deg", 0.05))
        z_threshold = float(causal_cfg.get("min_control_z", 2.0))
        selective = bool(
            np.isfinite(target_pos) and np.isfinite(target_neg) and np.isfinite(z_pos)
            and target_pos > target_neg
            and target_pos >= mag_floor
            and z_pos >= z_threshold
        )
        status = "passed" if selective else "failed"
        message = (
            f"latent={target} target_delta_{pos_name}={target_pos:.4f}, "
            f"target_delta_{neg_name}={target_neg:.4f}, "
            f"ctrl_{pos_name}={ctrl_pos_mean:.4f}±{ctrl_pos_std:.4f}, z={z_pos:.2f}. "
            + (f"Ablation selectively disrupts {pos_name} events (>= {mag_floor:g}° and "
               f">= {z_threshold:g}σ over controls)."
               if selective else
               f"No region-selective disruption: effect is below the {mag_floor:g}° floor "
               f"and/or within {z_threshold:g}σ of controls (causally negligible).")
        )
        print(f"  {status}: {message}")
        summary_rows.append({
            "latent": int(target), "ablation_type": "summary", "region": "summary",
            "n_control": len(ctrl_ids),
            f"target_delta_{pos_name}": target_pos,
            f"target_delta_{neg_name}": target_neg,
            f"mean_ctrl_delta_{pos_name}": ctrl_pos_mean,
            f"std_ctrl_delta_{pos_name}": ctrl_pos_std,
            "control_z": z_pos,
            "status": status, "message": message,
        })

    write_csv(out_dir / "causal_ablation.csv", all_rows + summary_rows)
    _write_summary(out_dir / "summary.md", summary_rows, cfg, pos_name, neg_name, masks)
    write_json(out_dir / "metadata.json", {
        "cfg": cfg, "device": str(device), "sae_checkpoint": str(sae_path),
        "n_fidelity": int(fid_x.shape[0]), "targets": targets,
        "z_split": geo.z_split, "r_split": geo.r_split,
    })
    print(f"\nWrote causal outputs to {out_dir}")


def _write_summary(out_path: Path, summary_rows: List[Dict[str, Any]], cfg: Dict[str, Any],
                   pos_name: str, neg_name: str, masks: Dict[str, np.ndarray]) -> None:
    concept_name = cfg.get("concept_name", "Detector-Geometry Causal Ablation")
    n_pass = sum(1 for r in summary_rows if r["status"] == "passed")
    lines = [
        f"# {concept_name}",
        "",
        "Region-specific SAE ablation on the held-out causal split. A latent is "
        f"region-selective if ablating it raises angular error for **{pos_name}** events "
        f"more than for **{neg_name}** events AND more than matched-firing-rate controls.",
        "",
        f"Regions: {pos_name}={int(masks[pos_name].sum())}, {neg_name}={int(masks[neg_name].sum())}, "
        f"all={int(masks['all_events'].sum())} events.",
        f"Region-selective latents: {n_pass}/{len(summary_rows)}.",
        "",
        "Verdict requires the outer effect to clear a magnitude floor (meaningful vs the "
        "~58° backbone error) AND sit beyond the σ-threshold of the matched-control outer "
        "distribution — not merely exceed the control mean (the inner Δerr drifts slightly "
        "negative for every latent, so outer > inner is near-automatic and insufficient).",
        "",
        "## Per-Target Verdict",
        "",
        f"| latent | Δerr({pos_name}) | Δerr({neg_name}) | ctrl Δerr({pos_name}) mean±std | z | status |",
        "|---:|---:|---:|---:|---:|:---|",
    ]
    for r in summary_rows:
        lines.append(
            f"| {r['latent']} | {r.get(f'target_delta_{pos_name}', float('nan')):.4f} | "
            f"{r.get(f'target_delta_{neg_name}', float('nan')):.4f} | "
            f"{r.get(f'mean_ctrl_delta_{pos_name}', float('nan')):.4f}±"
            f"{r.get(f'std_ctrl_delta_{pos_name}', float('nan')):.4f} | "
            f"{r.get('control_z', float('nan')):.2f} | {r['status']} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- A `passed` latent is a **candidate causal geometry feature**: the direction head's "
        f"reconstruction of {pos_name}-region events depends on it more than on matched controls.",
        "- `Δerr` is the mean change in angular error (degrees) from zeroing the latent; positive "
        "means ablation hurts reconstruction. `mean_prediction_shift` per region is in the CSV.",
        "- Still not 'validated' on its own — cross-check against the isolation confound flags "
        "(a latent confounded with total_charge/f_aux may be acting via energy, not geometry).",
        "- not_requested: decompose the prediction shift into zenith vs azimuth components (requires "
        "returning raw predictions from the ablation hook, not just angular errors).",
    ]
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
