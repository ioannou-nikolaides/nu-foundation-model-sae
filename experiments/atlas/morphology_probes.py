#!/usr/bin/env python
"""Sparse-combination localization of morphology in SAE latents (Appendix B.4).

For each requested layer, collect CLS residual states and SAE codes on
``concept_dev`` and ``concept_test``. Fit dense ridge baselines from raw CLS and
all SAE latents, then fit sparse SAE-latent probes by selecting latents with a
LassoLars path on ``concept_dev`` only and refitting ordinary ridge on the
selected top-k latents. Held-out scores are always R2 on ``concept_test``.
Outputs: per-layer probe score tables and a summary in the output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


import numpy as np
import torch

MORPHOLOGY_KEYS: Tuple[str, ...] = (
    "linefit_speed",
    "linearity",
    "t_extent",
    "top5_charge_frac",
    "z_rms",
)


def _as_layer_paths(raw: Any, default_path: str, layers: Sequence[int]) -> Dict[int, str]:
    if isinstance(raw, dict):
        out = {int(k): str(v) for k, v in raw.items()}
    else:
        out = {int(layer): str(default_path) for layer in layers}
    missing = [layer for layer in layers if layer not in out]
    if missing:
        raise ValueError(f"Missing SAE checkpoint path for layer(s): {missing}")
    return out


@torch.no_grad()
def collect_split(
    model: torch.nn.Module,
    data_dir: Path,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    geo: Any,
    split: str,
    max_events: Optional[int],
    min_hit_doms: int,
    min_hit_strings: int,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, np.ndarray]]:
    """One backbone/data pass for a split: CLS states plus morphology targets."""
    from polarbert.icecube_dataset import IceCubeDataset

    from nu_foundation_model_sae.concept_validation.morphology import batch_morphology_metrics
    from nu_foundation_model_sae.data import ActivationCache
    from nu_foundation_model_sae.splits import resolve_split

    start, end = resolve_split(split)
    if max_events is not None:
        end = min(end, start + int(max_events))
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    acts: Dict[int, List[torch.Tensor]] = {int(layer): [] for layer in layers}
    metrics: Dict[str, List[np.ndarray]] = {}
    n_batches = max(1, len(dataset))

    model.eval()
    for bi, ((x, lengths), (_y, _c)) in enumerate(iter(dataset)):
        batch_metrics = batch_morphology_metrics(
            x,
            lengths,
            geo,
            min_hit_doms=min_hit_doms,
            min_hit_strings=min_hit_strings,
        )
        for key, value in batch_metrics.items():
            metrics.setdefault(key, []).append(value)

        inp = (
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(lengths, dtype=torch.long, device=device),
        )
        with ActivationCache(model) as cache:
            _ = model(inp)
            stack = cache.residual_stack(token_idx=0).cpu()
        for layer in layers:
            if layer < 0 or layer >= stack.shape[0]:
                raise ValueError(f"Layer {layer} out of range for residual stack shape {tuple(stack.shape)}")
            acts[int(layer)].append(stack[int(layer)])

        if (bi + 1) % max(1, n_batches // 10) == 0:
            print(f"  collected {bi + 1}/{n_batches} batches for {split} [{start},{end})")

    if not any(acts.values()):
        raise RuntimeError(f"No events collected for split {split} [{start},{end})")
    return (
        {layer: torch.cat(parts, dim=0).float() for layer, parts in acts.items()},
        {key: np.concatenate(parts) for key, parts in metrics.items()},
    )


def ridge_predict(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Closed-form standardized ridge with an intercept."""
    x_train = x_train.astype(np.float64, copy=False)
    x_test = x_test.astype(np.float64, copy=False)
    y_train = y_train.astype(np.float64, copy=False)
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0) + 1e-8
    x_train_std = (x_train - mu) / sd
    x_test_std = (x_test - mu) / sd
    y_mu = float(y_train.mean())
    a = x_train_std.T @ x_train_std + float(alpha) * np.eye(x_train_std.shape[1], dtype=np.float64)
    w = np.linalg.solve(a, x_train_std.T @ (y_train - y_mu))
    return x_test_std @ w + y_mu


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    resid = float(np.sum((y_true - y_pred) ** 2))
    total = float(np.sum((y_true - y_true.mean()) ** 2))
    return 1.0 - resid / max(total, 1e-12)


def dense_ridge_r2(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    alpha: float,
) -> float:
    return r2_score(y_test, ridge_predict(x_train, y_train, x_test, alpha))


def selected_latents_for_k(
    x_train: np.ndarray,
    y_train: np.ndarray,
    k_values: Sequence[int],
    seed: int,
) -> Dict[int, List[int]]:
    """Select sparse supports from a LassoLars path on train data only."""
    from sklearn.linear_model import lars_path

    max_k = max(int(k) for k in k_values)
    x = x_train.astype(np.float64, copy=False)
    y = y_train.astype(np.float64, copy=False)
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-8
    x_std = (x - mu) / sd
    y_ctr = y - y.mean()

    _alphas, _active, coefs = lars_path(
        x_std,
        y_ctr,
        method="lasso",
        max_iter=max_k,
        verbose=False,
    )
    supports: Dict[int, List[int]] = {}
    for k in sorted(set(int(v) for v in k_values)):
        best: Optional[np.ndarray] = None
        for col in range(coefs.shape[1]):
            nz = np.flatnonzero(np.abs(coefs[:, col]) > 1e-12)
            if len(nz) >= k:
                best = np.abs(coefs[:, col])
                break
        if best is None:
            best = np.abs(coefs[:, -1])

        order = np.argsort(-best, kind="mergesort")
        selected = [int(j) for j in order[:k] if best[j] > 1e-12]
        if len(selected) < k:
            # Degenerate paths can stop early. Fill deterministically from train
            # correlations so every requested k has a ridge support of size k.
            corr = np.abs(x_std.T @ y_ctr)
            corr[selected] = -np.inf
            fill = [int(j) for j in np.argsort(-corr, kind="mergesort") if j not in selected]
            selected.extend(fill[: k - len(selected)])
        supports[k] = selected[:k]

    return supports


def finite_target_slices(
    x_train: np.ndarray,
    z_train: np.ndarray,
    y_train_all: np.ndarray,
    x_test: np.ndarray,
    z_test: np.ndarray,
    y_test_all: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_mask = np.isfinite(y_train_all)
    test_mask = np.isfinite(y_test_all)
    return (
        x_train[train_mask],
        z_train[train_mask],
        y_train_all[train_mask].astype(np.float64),
        x_test[test_mask],
        z_test[test_mask],
        y_test_all[test_mask].astype(np.float64),
    )


def target_threshold_k(rows: Iterable[dict[str, Any]], target: str, dense_r2: float, fraction: float) -> Optional[int]:
    if not np.isfinite(dense_r2) or dense_r2 <= 0:
        return None
    need = fraction * dense_r2
    candidates = [
        int(row["k"])
        for row in rows
        if row["target"] == target
        and row["method"] == "sparse_sae_ridge"
        and np.isfinite(float(row["r2_test"]))
        and float(row["r2_test"]) >= need
    ]
    return min(candidates) if candidates else None


def plot_layer(out_dir: Path, layer: int, rows: List[dict[str, Any]], k_grid: Sequence[int]):
    return None

def run_layer(
    layer: int,
    train: Dict[str, Any],
    test: Dict[str, Any],
    ridge_alpha: float,
    sparse_ridge_alpha: float,
    k_grid: Sequence[int],
    seed: int,
) -> Tuple[List[dict[str, Any]], Dict[str, Any]]:
    rows: List[dict[str, Any]] = []
    summary_targets: Dict[str, Any] = {}
    x_train_all = train["acts"][layer].numpy()
    x_test_all = test["acts"][layer].numpy()
    z_train_all = train["z"][layer]
    z_test_all = test["z"][layer]

    for target in MORPHOLOGY_KEYS:
        x_train, z_train, y_train, x_test, z_test, y_test = finite_target_slices(
            x_train_all,
            z_train_all,
            train["metrics"][target],
            x_test_all,
            z_test_all,
            test["metrics"][target],
        )
        n_train = int(y_train.shape[0])
        n_test = int(y_test.shape[0])
        if n_train < 2 or n_test < 2:
            raise RuntimeError(f"Too few finite events for layer {layer} target {target}: train={n_train} test={n_test}")

        dense_cls = dense_ridge_r2(x_train, y_train, x_test, y_test, ridge_alpha)
        dense_sae = dense_ridge_r2(z_train, y_train, z_test, y_test, ridge_alpha)
        rows.append(
            {
                "layer": int(layer),
                "target": target,
                "method": "dense_cls_ridge",
                "k": "",
                "r2_test": float(dense_cls),
                "n_train": n_train,
                "n_test": n_test,
                "latent_ids": "",
            }
        )
        rows.append(
            {
                "layer": int(layer),
                "target": target,
                "method": "dense_sae_ridge",
                "k": "",
                "r2_test": float(dense_sae),
                "n_train": n_train,
                "n_test": n_test,
                "latent_ids": "",
            }
        )

        supports = selected_latents_for_k(z_train, y_train, k_grid, seed)
        for k in k_grid:
            latent_ids = supports[int(k)]
            pred = ridge_predict(
                z_train[:, latent_ids],
                y_train,
                z_test[:, latent_ids],
                sparse_ridge_alpha,
            )
            rows.append(
                {
                    "layer": int(layer),
                    "target": target,
                    "method": "sparse_sae_ridge",
                    "k": int(k),
                    "r2_test": float(r2_score(y_test, pred)),
                    "n_train": n_train,
                    "n_test": n_test,
                    "latent_ids": json.dumps(latent_ids),
                }
            )

        summary_targets[target] = {
            "dense_cls_r2": float(dense_cls),
            "dense_sae_r2": float(dense_sae),
            "k_90pct_dense_sae": target_threshold_k(rows, target, dense_sae, 0.90),
            "k_95pct_dense_sae": target_threshold_k(rows, target, dense_sae, 0.95),
            "n_train": n_train,
            "n_test": n_test,
        }
    return rows, summary_targets


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--sae-checkpoint", type=Path, default=None)
    ap.add_argument("--max-events", type=int, default=None, help="Maximum events per split for a cheap run.")
    ap.add_argument("--smoke", action="store_true", help="Use smoke.max_events from config.")
    args = ap.parse_args()

    from experiments.atlas.validate_readouts import (
        encode_sae,
        load_sae,
        resolve_device,
        resolve_output_dir,
    )
    from nu_foundation_model_sae.concept_validation.geometry import DetectorGeometry
    from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
    from nu_foundation_model_sae.io import load_config, load_polarbert_model

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}\nOutput: {out_dir}")

    batch_size = int(cfg["activations"]["data_batch_size"])
    layers = [int(layer) for layer in cfg["probe"].get("layers", [8])]
    ridge_alpha = float(cfg["probe"].get("ridge_alpha", 1.0))
    sparse_ridge_alpha = float(cfg["probe"].get("sparse_refit_ridge_alpha", 1e-3))
    k_grid = [int(k) for k in cfg["probe"].get("k_grid", [1, 2, 3, 5, 8, 16, 32, 64, 128, 256])]
    train_split = cfg["probe"].get("train_split", "concept_dev")
    test_split = cfg["probe"].get("test_split", "concept_test")
    min_hit_doms = int(cfg.get("morphology", {}).get("min_hit_doms", 8))
    min_hit_strings = int(cfg.get("morphology", {}).get("min_hit_strings", 3))

    max_events = args.max_events
    if args.smoke and max_events is None:
        max_events = int(cfg.get("smoke", {}).get("max_events", 512))
    if max_events is not None and max_events <= 0:
        raise ValueError("--max-events must be positive")

    sae_paths = _as_layer_paths(cfg.get("sae_by_layer"), cfg["paths"]["sae_checkpoint"], layers)
    saes = {}
    for layer in layers:
        sae, mu, sigma, ckpt = load_sae(Path(sae_paths[layer]), device)
        ck_layer = int(ckpt.get("layer", layer))
        if ck_layer != layer:
            raise SystemExit(f"SAE checkpoint for configured layer {layer} reports layer {ck_layer}.")
        saes[layer] = (sae, mu, sigma)

    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
    backbone = load_polarbert_model(
        checkpoint=Path(cfg["paths"]["checkpoint"]),
        config=cfg,
        device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    data_dir = Path(cfg["paths"]["data_dir"])

    split_data: Dict[str, Dict[str, Any]] = {}
    for split in (train_split, test_split):
        print(f"Collecting {split} for layers {layers}...")
        acts, metrics = collect_split(
            backbone,
            data_dir,
            layers,
            batch_size,
            device,
            geo,
            split,
            max_events,
            min_hit_doms,
            min_hit_strings,
        )
        z = {
            layer: encode_sae(saes[layer][0], acts[layer], saes[layer][1], saes[layer][2], device, batch_size)
            for layer in layers
        }
        split_data[split] = {"acts": acts, "metrics": metrics, "z": z}

    all_rows: List[dict[str, Any]] = []
    summary_layers: Dict[str, Any] = {}
    for layer in layers:
        print(f"Fitting probes for layer {layer}...")
        layer_rows, target_summary = run_layer(
            layer,
            split_data[train_split],
            split_data[test_split],
            ridge_alpha,
            sparse_ridge_alpha,
            k_grid,
            seed,
        )
        all_rows.extend(layer_rows)
        summary_layers[str(layer)] = {"targets": target_summary}
        plot_layer(out_dir, layer, layer_rows, k_grid)

    write_csv(out_dir / "sparse_morphology_probe.csv", all_rows)
    write_json(
        out_dir / "summary.json",
        {
            "experiment_name": cfg.get("experiment_name", "sparse_morphology_probe"),
            "train_split": train_split,
            "test_split": test_split,
            "layers": layers,
            "targets": list(MORPHOLOGY_KEYS),
            "k_grid": k_grid,
            "ridge_alpha": ridge_alpha,
            "sparse_refit_ridge_alpha": sparse_ridge_alpha,
            "max_events_per_split": max_events,
            "sae_checkpoints": {str(layer): sae_paths[layer] for layer in layers},
            "layers_summary": summary_layers,
        },
    )
    write_json(
        out_dir / "metadata.json",
        {
            "cfg": cfg,
            "device": str(device),
            "checkpoint": str(cfg["paths"]["checkpoint"]),
            "smoke": bool(args.smoke),
        },
    )
    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
