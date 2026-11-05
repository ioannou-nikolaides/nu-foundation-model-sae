#!/usr/bin/env python
"""Linear-probe ceiling for detector geometry: is geometry even in the representation?

Trains ridge probes to predict charge-weighted event geometry (r_c, z_c, azimuth,
DeepCore fraction) from:
  - the raw CLS activations at several layers (L3/L4/L7/L8), and
  - the L8 SAE latent activations.

Comparing the two at L8 answers the question every geometry null left open: if the
CLS probe decodes geometry but the SAE-latent probe does not, the SAE dictionary is
*missing* a geometry subspace that exists in the residual stream; if the CLS probe
also fails, geometry simply is not in the CLS token (the head discarded detector
position), which explains every null at once. The layer sweep locates where geometry
lives. Charge/multiplicity targets are included as a reference ceiling — they should
be highly decodable, quantifying the gap to geometry.

Probes are fit on `concept_dev` and scored (R^2) on held-out `concept_test`.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from polarbert.icecube_dataset import IceCubeDataset

from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry, batch_geometry_metrics,
)
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import resolve_split

from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device, resolve_output_dir


@torch.no_grad()
def collect_multilayer_geometry(
    model: torch.nn.Module, data_dir: Path, layers: List[int], batch_size: int,
    device: torch.device, geo: DetectorGeometry, start: int, end: int,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, np.ndarray]]:
    """One backbone pass -> CLS activations for each requested layer + geometry metrics."""
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    acts: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    metrics: Dict[str, List[np.ndarray]] = {}
    n_batches = max(1, len(dataset))
    for bi, ((x, lengths), (y, _c)) in enumerate(iter(dataset)):
        m = batch_auxiliary_metrics(x, lengths, y)
        m.update(batch_geometry_metrics(x, lengths, geo))
        for k, v in m.items():
            metrics.setdefault(k, []).append(v)
        inp = (torch.tensor(x, dtype=torch.float32, device=device),
               torch.tensor(lengths, dtype=torch.long, device=device))
        with ActivationCache(model) as cache:
            _ = model(inp)
            stack = cache.residual_stack(token_idx=0).cpu()  # (n_layers+1, batch, dim)
        for l in layers:
            acts[l].append(stack[l])
        if (bi + 1) % max(1, n_batches // 10) == 0:
            print(f"  collected {bi + 1}/{n_batches} batches [{start},{end})")
    return ({l: torch.cat(v).float() for l, v in acts.items()},
            {k: np.concatenate(v) for k, v in metrics.items()})


def build_targets(metrics: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
    """Geometry targets + charge/multiplicity reference targets, as a (N, T) matrix."""
    cols = {
        "r_c": metrics["r_c"],
        "z_c": metrics["z_c"],
        "cos_phi_c": np.cos(metrics["phi_c"]),
        "sin_phi_c": np.sin(metrics["phi_c"]),
        "deepcore_charge_fraction": metrics["deepcore_charge_fraction"],
        "log_total_charge": np.log1p(metrics["total_charge"]),   # reference (energy)
        "n_pulses": metrics["n_pulses"].astype(np.float32),       # reference (multiplicity)
    }
    names = list(cols)
    Y = np.stack([cols[n].astype(np.float64) for n in names], axis=1)
    return Y, names


def ridge_r2(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, Yte: np.ndarray,
             alpha: float) -> np.ndarray:
    """Per-target held-out R^2 of a standardized ridge probe (closed form)."""
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    Xtr_ = (Xtr - mu) / sd
    Xte_ = (Xte - mu) / sd
    ymu = Ytr.mean(0)
    A = Xtr_.T @ Xtr_ + alpha * np.eye(Xtr_.shape[1])
    W = np.linalg.solve(A, Xtr_.T @ (Ytr - ymu))
    pred = Xte_ @ W + ymu
    resid = ((Yte - pred) ** 2).sum(0)
    total = ((Yte - Yte.mean(0)) ** 2).sum(0)
    return 1.0 - resid / np.maximum(total, 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sae-checkpoint", type=Path, default=None)
    ap.add_argument("--sensor-geometry", type=Path, default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)
    if args.sensor_geometry is not None:
        cfg.setdefault("paths", {})["sensor_geometry"] = str(args.sensor_geometry)

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    np.random.seed(int(cfg.get("activations", {}).get("random_seed", 123)))
    torch.manual_seed(123)
    print(f"Device: {device}\nOutput: {out_dir}")

    batch_size = int(cfg["activations"]["data_batch_size"])
    layers = [int(l) for l in cfg["probe"]["layers"]]
    sae_layer = int(cfg["probe"].get("sae_layer", 8))
    alpha = float(cfg["probe"].get("ridge_alpha", 1.0))
    train_split = cfg["probe"].get("train_split", "concept_dev")
    test_split = cfg["probe"].get("test_split", "concept_test")

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, _ = load_sae(sae_path, device)
    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
    backbone = load_polarbert_model(
        checkpoint=Path(cfg["paths"]["checkpoint"]), config=cfg, device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )

    data_dir = Path(cfg["paths"]["data_dir"])
    rows: List[dict] = []
    splits = {}
    for split in (train_split, test_split):
        s, e = resolve_split(split)
        print(f"Collecting {split} [{s},{e}) layers {layers}...")
        acts, metrics = collect_multilayer_geometry(backbone, data_dir, layers, batch_size, device, geo, s, e)
        Y, names = build_targets(metrics)
        z = encode_sae(sae, acts[sae_layer], mu, sigma, device, batch_size)  # (N, n_latents)
        splits[split] = {"acts": acts, "Y": Y, "names": names, "z": z}

    tr, te = splits[train_split], splits[test_split]
    target_names = tr["names"]

    # CLS probe per layer
    for l in layers:
        r2 = ridge_r2(tr["acts"][l].numpy(), tr["Y"], te["acts"][l].numpy(), te["Y"], alpha)
        for t, name in enumerate(target_names):
            rows.append({"probe": f"cls_L{l}", "layer": l, "n_features": tr["acts"][l].shape[1],
                         "target": name, "r2": float(r2[t])})
    # SAE-latent probe at the SAE layer
    r2_sae = ridge_r2(tr["z"], tr["Y"], te["z"], te["Y"], alpha)
    for t, name in enumerate(target_names):
        rows.append({"probe": f"sae_L{sae_layer}", "layer": sae_layer, "n_features": tr["z"].shape[1],
                     "target": name, "r2": float(r2_sae[t])})

    write_csv(out_dir / "probe_r2.csv", rows)
    _write_summary(out_dir / "summary.md", rows, layers, sae_layer, target_names,
                   train_split, test_split, tr["Y"].shape[0], te["Y"].shape[0])
    write_json(out_dir / "metadata.json", {"cfg": cfg, "device": str(device),
               "sae_checkpoint": str(sae_path), "layers": layers, "alpha": alpha})
    print(f"Done. Outputs in {out_dir}")


def _write_summary(out_path: Path, rows: List[dict], layers: List[int], sae_layer: int,
                   target_names: List[str], train_split: str, test_split: str,
                   n_tr: int, n_te: int) -> None:
    def r2(probe, target):
        for r in rows:
            if r["probe"] == probe and r["target"] == target:
                return r["r2"]
        return float("nan")

    geom_targets = ["r_c", "z_c", "cos_phi_c", "sin_phi_c", "deepcore_charge_fraction"]
    ref_targets = ["log_total_charge", "n_pulses"]
    header = "| target | " + " | ".join(f"CLS L{l}" for l in layers) + f" | SAE L{sae_layer} |"
    sep = "|---|" + "".join("---:|" for _ in layers) + "---:|"
    lines = [
        "# Geometry Linear-Probe Ceiling",
        "",
        f"Ridge probes fit on `{train_split}` (n={n_tr}), R^2 on held-out `{test_split}` (n={n_te}).",
        "CLS probes use raw layer activations (dim 256); the SAE probe uses the L"
        f"{sae_layer} SAE latents (dim 1024).",
        "",
        "## Held-out R^2 by target and probe",
        "",
        header, sep,
    ]
    for name in geom_targets + ref_targets:
        cells = " | ".join(f"{r2(f'cls_L{l}', name):.3f}" for l in layers)
        lines.append(f"| {name} | {cells} | {r2(f'sae_L{sae_layer}', name):.3f} |")
    lines += [
        "",
        "Reference targets (log_total_charge, n_pulses) set the decodability ceiling — they "
        "are the confounds and should score high. Geometry targets far below that gap means "
        "geometry is weakly represented relative to energy/multiplicity.",
        "",
        "## Reading",
        "",
        f"- **CLS L{sae_layer} geometry R^2 high, SAE L{sae_layer} R^2 much lower** -> the SAE "
        "dictionary misses a geometry subspace that exists in the residual stream (an SAE "
        "limitation, and the reason geometry isolation/causal came up null).",
        "- **CLS geometry R^2 also low** -> geometry is not in the CLS token; the head discards "
        "detector position. This would explain every geometry null at once.",
        "- **CLS geometry R^2 decreasing with depth** -> geometry is present upstream and "
        "abstracted away by the final layer; an earlier-layer SAE would be where to look.",
    ]
    out_path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
