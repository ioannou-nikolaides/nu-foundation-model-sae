#!/usr/bin/env python
"""Layer-wise linear-probe baseline for true neutrino direction (supervised baseline).

Fits ridge probes from the CLS residual state at every requested PolarBERT
residual layer to the same 3D unit-vector direction target used by the frozen
direction head. Probes are fit on ``concept_dev`` and scored on the disjoint
``concept_test`` split. Predictions are normalized before scoring.

Layer indexing follows the repository convention: 0 is post-embedding, and
1..8 are transformer-block outputs.

Outputs: direction_probe_ceiling.csv, summary.json, metadata.json.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def direction_angles_to_unit(directions: np.ndarray) -> np.ndarray:
    """Convert dataset labels ``(azimuth, zenith)`` to 3D unit vectors."""
    azimuth = directions[:, 0].astype(np.float64)
    zenith = directions[:, 1].astype(np.float64)
    return np.stack(
        [
            np.sin(zenith) * np.cos(azimuth),
            np.sin(zenith) * np.sin(azimuth),
            np.cos(zenith),
        ],
        axis=1,
    ).astype(np.float64)


def unit_rows(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)


def angular_error_deg(pred: np.ndarray, truth: np.ndarray) -> np.ndarray:
    pred_u = unit_rows(pred.astype(np.float64))
    truth_u = unit_rows(truth.astype(np.float64))
    dot = np.sum(pred_u * truth_u, axis=1).clip(-1.0, 1.0)
    return np.degrees(np.arccos(dot))


def direction_error_metrics(pred: np.ndarray, truth: np.ndarray) -> Dict[str, float]:
    """Angular, zenith, azimuth, and per-component R2 metrics for unit vectors."""
    pred_u = unit_rows(pred.astype(np.float64))
    truth_u = unit_rows(truth.astype(np.float64))
    angle = angular_error_deg(pred_u, truth_u)

    pred_zenith = np.arccos(pred_u[:, 2].clip(-1.0, 1.0))
    truth_zenith = np.arccos(truth_u[:, 2].clip(-1.0, 1.0))
    zenith_err = np.degrees(np.abs(pred_zenith - truth_zenith))

    pred_azimuth = np.arctan2(pred_u[:, 1], pred_u[:, 0])
    truth_azimuth = np.arctan2(truth_u[:, 1], truth_u[:, 0])
    azimuth_delta = (pred_azimuth - truth_azimuth + np.pi) % (2 * np.pi) - np.pi
    azimuth_err = np.degrees(np.abs(azimuth_delta))

    ss_res = np.sum((truth_u - pred_u) ** 2, axis=0)
    ss_tot = np.sum((truth_u - truth_u.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)

    return {
        "mean_angular_error_deg": float(np.mean(angle)),
        "median_angular_error_deg": float(np.median(angle)),
        "mean_zenith_error_deg": float(np.mean(zenith_err)),
        "median_zenith_error_deg": float(np.median(zenith_err)),
        "mean_azimuth_error_deg": float(np.mean(azimuth_err)),
        "median_azimuth_error_deg": float(np.median(azimuth_err)),
        "r2_x": float(r2[0]),
        "r2_y": float(r2[1]),
        "r2_z": float(r2[2]),
        "r2_mean": float(np.mean(r2)),
    }


def collect_multilayer_direction(
    backbone: Any,
    head: Any,
    data_dir: Path,
    layers: List[int],
    batch_size: int,
    device: Any,
    start: int,
    end: int,
    max_events: Optional[int] = None,
) -> Tuple[Dict[int, torch.Tensor], np.ndarray, np.ndarray]:
    """One head/backbone pass -> CLS activations, truth unit vectors, head preds."""
    import torch
    from polarbert.icecube_dataset import IceCubeDataset

    from nu_foundation_model_sae.data import ActivationCache

    if max_events is not None:
        end = min(end, start + int(max_events))

    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    acts: Dict[int, List[torch.Tensor]] = {layer: [] for layer in layers}
    truths: List[np.ndarray] = []
    head_preds: List[np.ndarray] = []
    n_batches = max(1, len(dataset))
    n_seen = 0

    backbone.eval()
    head.eval()
    with torch.no_grad():
        for bi, ((x, lengths), (y, _c)) in enumerate(iter(dataset)):
            inp = (
                torch.tensor(x, dtype=torch.float32, device=device),
                torch.tensor(lengths, dtype=torch.long, device=device),
            )
            with ActivationCache(backbone) as cache:
                pred = head(inp)
                stack = cache.residual_stack(token_idx=0).cpu()  # (n_layers+1, batch, dim)

            for layer in layers:
                if layer < 0 or layer >= stack.shape[0]:
                    raise ValueError(f"Layer {layer} out of range for residual stack shape {tuple(stack.shape)}")
                acts[layer].append(stack[layer])
            truths.append(direction_angles_to_unit(y))
            head_preds.append(pred.detach().cpu().numpy().astype(np.float64))
            n_seen += int(x.shape[0])

            if (bi + 1) % max(1, n_batches // 10) == 0:
                print(f"  collected {bi + 1}/{n_batches} batches [{start},{end})")
            if max_events is not None and n_seen >= int(max_events):
                break

    if not truths:
        raise RuntimeError(f"No events collected from split window [{start},{end})")

    n_keep = min(n_seen, int(max_events)) if max_events is not None else n_seen
    return (
        {layer: torch.cat(parts, dim=0).float()[:n_keep] for layer, parts in acts.items()},
        np.concatenate(truths, axis=0)[:n_keep],
        np.concatenate(head_preds, axis=0)[:n_keep],
    )


def fit_ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Closed-form standardized ridge regression with an intercept."""
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0) + 1e-8
    x_train_std = (x_train - mu) / sd
    x_test_std = (x_test - mu) / sd
    y_mu = y_train.mean(axis=0)
    a = x_train_std.T @ x_train_std + alpha * np.eye(x_train_std.shape[1], dtype=np.float64)
    w = np.linalg.solve(a, x_train_std.T @ (y_train - y_mu))
    return x_test_std @ w + y_mu


def build_rows(
    train_acts: Dict[int, torch.Tensor],
    train_truth: np.ndarray,
    test_acts: Dict[int, torch.Tensor],
    test_truth: np.ndarray,
    test_head_pred: np.ndarray,
    layers: List[int],
    alpha: float,
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    head_metrics = direction_error_metrics(test_head_pred, test_truth)
    rows: List[Dict[str, Any]] = []
    for layer in layers:
        pred = fit_ridge_predict(
            train_acts[layer].numpy().astype(np.float64),
            train_truth.astype(np.float64),
            test_acts[layer].numpy().astype(np.float64),
            alpha,
        )
        metrics = direction_error_metrics(pred, test_truth)
        rows.append(
            {
                "probe": f"cls_L{layer}",
                "layer": int(layer),
                "n_features": int(train_acts[layer].shape[1]),
                "n_train": int(train_truth.shape[0]),
                "n_test": int(test_truth.shape[0]),
                "ridge_alpha": float(alpha),
                **metrics,
                "head_reference_mean_angular_error_deg": head_metrics["mean_angular_error_deg"],
                "head_reference_median_angular_error_deg": head_metrics["median_angular_error_deg"],
                "head_reference_mean_zenith_error_deg": head_metrics["mean_zenith_error_deg"],
                "head_reference_median_zenith_error_deg": head_metrics["median_zenith_error_deg"],
                "head_reference_mean_azimuth_error_deg": head_metrics["mean_azimuth_error_deg"],
                "head_reference_median_azimuth_error_deg": head_metrics["median_azimuth_error_deg"],
            }
        )
    return rows, head_metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-events", type=int, default=None, help="Maximum events per split for a cheap run.")
    ap.add_argument("--smoke", action="store_true", help="Use a small per-split event cap from config or 512.")
    args = ap.parse_args()

    import torch

    from experiments.atlas.validate_readouts import resolve_device, resolve_output_dir
    from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
    from nu_foundation_model_sae.fidelity import build_directional_head
    from nu_foundation_model_sae.io import load_config, load_polarbert_model
    from nu_foundation_model_sae.splits import resolve_split

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}\nOutput: {out_dir}")

    batch_size = int(cfg["activations"]["data_batch_size"])
    layers = [int(layer) for layer in cfg["probe"]["layers"]]
    alpha = float(cfg["probe"].get("ridge_alpha", 1.0))
    train_split = cfg["probe"].get("train_split", "concept_dev")
    test_split = cfg["probe"].get("test_split", "concept_test")

    max_events = args.max_events
    if args.smoke and max_events is None:
        max_events = int(cfg.get("smoke", {}).get("max_events", 512))
    if max_events is not None and max_events <= 0:
        raise ValueError("--max-events must be positive")

    checkpoint = Path(cfg["paths"]["checkpoint"])
    backbone = load_polarbert_model(
        checkpoint=checkpoint,
        config=cfg,
        device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    head = build_directional_head(backbone, checkpoint, cfg, device)
    if head is None:
        raise SystemExit("No directional head found in checkpoint; the direction probe baseline requires it.")

    data_dir = Path(cfg["paths"]["data_dir"])
    splits: Dict[str, Dict[str, Any]] = {}
    for split in (train_split, test_split):
        start, end = resolve_split(split)
        cap = f", max_events={max_events}" if max_events is not None else ""
        print(f"Collecting {split} [{start},{end}) layers {layers}{cap}...")
        acts, truth, head_pred = collect_multilayer_direction(
            backbone, head, data_dir, layers, batch_size, device, start, end, max_events=max_events
        )
        splits[split] = {"acts": acts, "truth": truth, "head_pred": head_pred}

    rows, head_metrics = build_rows(
        splits[train_split]["acts"],
        splits[train_split]["truth"],
        splits[test_split]["acts"],
        splits[test_split]["truth"],
        splits[test_split]["head_pred"],
        layers,
        alpha,
    )

    best = min(rows, key=lambda row: row["mean_angular_error_deg"])
    write_csv(out_dir / "direction_probe_ceiling.csv", rows)
    write_json(
        out_dir / "summary.json",
        {
            "experiment_name": cfg.get("experiment_name", "direction_probe_ceiling"),
            "train_split": train_split,
            "test_split": test_split,
            "n_train": int(splits[train_split]["truth"].shape[0]),
            "n_test": int(splits[test_split]["truth"].shape[0]),
            "layers": layers,
            "ridge_alpha": alpha,
            "max_events_per_split": max_events,
            "head_reference": head_metrics,
            "best_layer_by_mean_angular_error": best,
        },
    )
    write_json(
        out_dir / "metadata.json",
        {
            "cfg": cfg,
            "device": str(device),
            "checkpoint": str(checkpoint),
            "layers": layers,
            "alpha": alpha,
            "smoke": bool(args.smoke),
            "max_events_per_split": max_events,
        },
    )
    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
