#!/usr/bin/env python
"""Representational-presence probes for the pretrained-only PolarBERT checkpoint.

This compares two different model checkpoints: the masked-DOM/charge pretrained
PolarBERT checkpoint before direction fine-tuning, and the fine-tuned
checkpoint references. It is not a removal experiment on the fine-tuned model.
Inputs: config YAML, pretrained-only checkpoint, concept_dev / concept_test
activations. Outputs: probe tables and a Markdown summary.

The pretrained checkpoint was trained with a final LayerNorm over the last
transformer-block output. The current FlashTransformer class does not own that
module, so the layer-8 CLS activations are corrected after collection with the
checkpoint's own final_layer_norm.weight/bias before any probe uses them.
Intermediate layers 1 and 2 are left as raw per-block residual outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from polarbert.icecube_dataset import IceCubeDataset

from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry,
    batch_geometry_metrics,
)
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.io import (
    detect_checkpoint_kind,
    load_checkpoint_state,
    load_config,
    load_polarbert_model,
)
from nu_foundation_model_sae.splits import resolve_split, split_data_hash


DEFAULT_PRETRAIN_CHECKPOINT = Path(os.environ.get("POLARBERT_PRETRAINED_CHECKPOINT", "last.ckpt"))
DEFAULT_DATA_DIR = Path(os.environ.get("POLARBERT_DATA_DIR", "data/memmapped/finetuning"))
DEFAULT_SENSOR_GEOMETRY = Path(os.environ.get("ICECUBE_SENSOR_GEOMETRY", "data/sensor_geometry.csv"))
DEFAULT_CACHE_DIR = Path("${NFM_ARTIFACT_ROOT}/reproduced/pretrained_activations")
DEFAULT_OUTPUT_DIR = Path("${NFM_ARTIFACT_ROOT}/reproduced/atlas/pretraining_comparison")
FINE_TUNED_CACHE_DEV = Path("${NFM_ARTIFACT_ROOT}/activations/layer8_concept_dev.pt")
FINE_TUNED_CACHE_TEST = Path("${NFM_ARTIFACT_ROOT}/activations/layer8_concept_test.pt")

# Fine-tuned reference values: linear-probe R^2 from
# ${NFM_ARTIFACT_ROOT}/atlas/linear_geometry_probe/probe_r2.csv and the AUROCs of
# the clean-event and auxiliary read-out latents from their validation reports.
FINE_TUNED_EXISTING: Dict[Tuple[str, int, str], float] = {
    ("clean/readout (SAE latent 640, existing)", 8, "auroc"): 0.911,
    ("auxiliary (SAE latent 195, existing)", 8, "auroc"): 0.840,
    ("charge/energy (log_total_charge)", 1, "r2"): 0.9964867327673663,
    ("charge/energy (log_total_charge)", 2, "r2"): 0.9958336538299384,
    ("charge/energy (log_total_charge)", 8, "r2"): 0.9602911208502382,
    ("z_c", 1, "r2"): 0.9031635920623139,
    ("z_c", 2, "r2"): 0.9287638233865143,
    ("z_c", 8, "r2"): 0.8382369217751907,
    ("r_c", 1, "r2"): 0.785486349815623,
    ("r_c", 2, "r2"): 0.8951457343439696,
    ("r_c", 8, "r2"): 0.7285385580280599,
}


def resolve_device(spec: str | None) -> torch.device:
    if spec is None or spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def resolve_output_dir(paths: Dict[str, Any], override: Path | None) -> Path:
    out = override if override is not None else Path(paths.get("output_dir", DEFAULT_OUTPUT_DIR))
    if paths.get("timestamp_subdir", True) and override is None:
        out = out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def checkpoint_path_hash(checkpoint: Path) -> str:
    resolved = str(Path(checkpoint).expanduser().resolve())
    return hashlib.sha1(resolved.encode("utf-8")).hexdigest()[:12]


def pretrain_cache_path(
    cache_dir: Path,
    checkpoint: Path,
    data_dir: Path,
    split_name: str,
    layers: Sequence[int],
    batch_size: int,
) -> Path:
    layer_tag = "-".join(str(int(l)) for l in sorted(set(layers)))
    ckpt_hash = checkpoint_path_hash(checkpoint)
    data_hash = split_data_hash(data_dir)
    name = f"acts_{split_name}_L{layer_tag}_bs{int(batch_size)}_ckpt{ckpt_hash}_data{data_hash}.pt"
    return cache_dir / name


def load_final_layer_norm(checkpoint: Path, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    state = load_checkpoint_state(checkpoint, device)
    try:
        weight = state["final_layer_norm.weight"].detach().to(device=device, dtype=torch.float32)
        bias = state["final_layer_norm.bias"].detach().to(device=device, dtype=torch.float32)
    except KeyError as exc:
        raise KeyError(
            f"Checkpoint {checkpoint} is missing final_layer_norm.weight/bias; "
            "layer-8 pretrained-only activations cannot be made faithful."
        ) from exc
    return weight, bias


def apply_final_layer_norm_l8(
    acts_by_layer: Dict[int, torch.Tensor],
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> Dict[int, torch.Tensor]:
    acts = dict(acts_by_layer)
    if 8 not in acts:
        return acts
    x = acts[8].to(device=weight.device, dtype=torch.float32)
    y = F.layer_norm(x, (x.shape[-1],), weight=weight, bias=bias, eps=eps)
    acts[8] = y.cpu().float()
    return acts


@torch.no_grad()
def collect_multilayer_aux_geometry(
    model: torch.nn.Module,
    data_dir: Path,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    geo: DetectorGeometry,
    start: int,
    end: int,
    n_batches: int | None = None,
) -> Tuple[Dict[int, torch.Tensor], Dict[str, np.ndarray]]:
    """One backbone pass over a window for CLS activations, auxiliary metrics, and geometry."""
    dataset = IceCubeDataset(str(data_dir), batch_size=batch_size, start=start, end=end)
    acts: Dict[int, List[torch.Tensor]] = {int(l): [] for l in layers}
    metrics: Dict[str, List[np.ndarray]] = {}
    total = n_batches if n_batches is not None else max(1, len(dataset))

    for bi, ((x, lengths), (y, _c)) in enumerate(iter(dataset)):
        if n_batches is not None and bi >= n_batches:
            break

        batch_metrics = batch_auxiliary_metrics(x, lengths, y)
        batch_metrics.update(batch_geometry_metrics(x, lengths, geo))
        for key, value in batch_metrics.items():
            metrics.setdefault(key, []).append(value)

        inp = (
            torch.tensor(x, dtype=torch.float32, device=device),
            torch.tensor(lengths, dtype=torch.long, device=device),
        )
        with ActivationCache(model) as cache:
            _ = model(inp)
            stack = cache.residual_stack(token_idx=0).cpu()

        for layer in acts:
            if layer < 0 or layer >= stack.shape[0]:
                raise ValueError(f"Layer {layer} out of range for stack shape {tuple(stack.shape)}")
            acts[layer].append(stack[layer])

        if (bi + 1) % max(1, total // 10) == 0:
            print(f"  collected {bi + 1}/{total} batches [{start},{end})")

    if not all(acts.values()):
        raise RuntimeError(f"No batches collected for window [{start},{end})")
    return (
        {layer: torch.cat(parts, dim=0).float() for layer, parts in acts.items()},
        {key: np.concatenate(parts) for key, parts in metrics.items()},
    )


def save_pretrain_cache(path: Path, acts_by_layer: Dict[int, torch.Tensor], metrics: Dict[str, np.ndarray], meta: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "acts_by_layer": {int(k): v.cpu().float() for k, v in acts_by_layer.items()},
            "metrics": {k: np.asarray(v) for k, v in metrics.items()},
            "meta": meta,
        },
        path,
    )


def load_pretrain_cache(path: Path, layers: Sequence[int]) -> Tuple[Dict[int, torch.Tensor], Dict[str, np.ndarray], Dict[str, Any]]:
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    missing = [int(l) for l in layers if int(l) not in blob["acts_by_layer"]]
    if missing:
        raise ValueError(f"Cache {path} missing layers {missing}; has {sorted(blob['acts_by_layer'])}")
    return (
        {int(k): v.float() for k, v in blob["acts_by_layer"].items()},
        {k: np.asarray(v) for k, v in blob["metrics"].items()},
        dict(blob.get("meta", {})),
    )


def collect_or_load_pretrain_split(
    model: torch.nn.Module,
    data_dir: Path,
    split_name: str,
    layers: Sequence[int],
    batch_size: int,
    device: torch.device,
    geo: DetectorGeometry,
    cache_dir: Path,
    checkpoint: Path,
    ln_weight: torch.Tensor,
    ln_bias: torch.Tensor,
    random_seed: int = 123,
    use_cache: bool = True,
    overwrite_cache: bool = False,
) -> Dict[str, Any]:
    start, end = resolve_split(split_name)
    path = pretrain_cache_path(cache_dir, checkpoint, data_dir, split_name, layers, batch_size)
    if use_cache and path.exists() and not overwrite_cache:
        acts, metrics, meta = load_pretrain_cache(path, layers)
        print(f"[cache] loaded pretrained-only split {split_name!r} from {path} (n={len(next(iter(metrics.values())))})")
    else:
        np.random.seed(random_seed)
        print(f"[cache] materializing pretrained-only split {split_name!r} [{start},{end}) layers={sorted(set(layers))}")
        acts, metrics = collect_multilayer_aux_geometry(model, data_dir, layers, batch_size, device, geo, start, end)
        meta = {
            "split_name": split_name,
            "start": int(start),
            "end": int(end),
            "layers": sorted(int(l) for l in set(layers)),
            "batch_size": int(batch_size),
            "checkpoint": str(checkpoint),
            "checkpoint_path_hash": checkpoint_path_hash(checkpoint),
            "data_dir": str(data_dir),
            "data_hash": split_data_hash(data_dir),
            "cache_is_pre_final_layer_norm": True,
            "random_seed": int(random_seed),
            "created": datetime.now().isoformat(timespec="seconds"),
        }
        if use_cache:
            save_pretrain_cache(path, acts, metrics, meta)
            print(f"[cache] wrote {path}")

    acts = apply_final_layer_norm_l8(acts, ln_weight, ln_bias)
    return {"acts": acts, "metrics": metrics, "meta": meta, "cache_path": str(path)}


def logistic_auroc(
    x_dev: np.ndarray,
    y_dev: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    seed: int = 123,
) -> Dict[str, float]:
    scaler = StandardScaler().fit(x_dev)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(scaler.transform(x_dev), y_dev)
    p_dev = clf.predict_proba(scaler.transform(x_dev))[:, 1]
    p_test = clf.predict_proba(scaler.transform(x_test))[:, 1]
    return {
        "n_features": int(x_dev.shape[1]),
        "n_dev": int(x_dev.shape[0]),
        "n_test": int(x_test.shape[0]),
        "dev_auroc": float(roc_auc_score(y_dev, p_dev)),
        "test_auroc": float(roc_auc_score(y_test, p_test)),
    }


def ridge_r2(Xtr: np.ndarray, Ytr: np.ndarray, Xte: np.ndarray, Yte: np.ndarray, alpha: float) -> np.ndarray:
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


def binary_from_cuts(
    metrics_dev: Dict[str, np.ndarray],
    metrics_test: Dict[str, np.ndarray],
    pos_cuts: Dict[str, float],
    neg_cuts: Dict[str, float],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pos_dev = mask_from_cuts(metrics_dev, pos_cuts)
    neg_dev = mask_from_cuts(metrics_dev, neg_cuts)
    pos_test = mask_from_cuts(metrics_test, pos_cuts)
    neg_test = mask_from_cuts(metrics_test, neg_cuts)
    binary_dev = pos_dev | neg_dev
    binary_test = pos_test | neg_test
    return binary_dev, pos_dev[binary_dev].astype(int), binary_test, pos_test[binary_test].astype(int)


def run_logistic_concept(
    name: str,
    acts_dev: torch.Tensor,
    acts_test: torch.Tensor,
    metrics_dev: Dict[str, np.ndarray],
    metrics_test: Dict[str, np.ndarray],
    pos_cuts: Dict[str, float],
    neg_cuts: Dict[str, float],
    seed: int,
) -> Dict[str, Any]:
    binary_dev, y_dev, binary_test, y_test = binary_from_cuts(metrics_dev, metrics_test, pos_cuts, neg_cuts)
    scores = logistic_auroc(
        acts_dev.numpy()[binary_dev],
        y_dev,
        acts_test.numpy()[binary_test],
        y_test,
        seed=seed,
    )
    return {"concept": name, "layer": 8, **scores}


def load_fine_tuned_cached_split(path: Path) -> Tuple[Dict[int, torch.Tensor], Dict[str, np.ndarray]]:
    try:
        blob = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        blob = torch.load(path, map_location="cpu")
    return (
        {int(k): v.float() for k, v in blob["acts_by_layer"].items()},
        {k: np.asarray(v) for k, v in blob["aux_metrics"].items()},
    )


def compute_fine_tuned_b1_baselines(seed: int = 123) -> Dict[str, Dict[str, Any]]:
    acts_dev, metrics_dev = load_fine_tuned_cached_split(FINE_TUNED_CACHE_DEV)
    acts_test, metrics_test = load_fine_tuned_cached_split(FINE_TUNED_CACHE_TEST)
    concepts = concept_specs()
    out: Dict[str, Dict[str, Any]] = {}
    for key in ("clean/readout", "auxiliary"):
        spec = concepts[key]
        out[key] = run_logistic_concept(
            key,
            acts_dev[8],
            acts_test[8],
            metrics_dev,
            metrics_test,
            spec["positive"],
            spec["negative"],
            seed,
        )
    return out


def concept_specs() -> Dict[str, Dict[str, Dict[str, float]]]:
    return {
        "clean/readout": {
            "positive": {"f_aux_max": 0.05, "q_aux_max": 0.05},
            "negative": {"f_aux_min": 0.80, "q_aux_min": 0.80},
        },
        "auxiliary": {
            "positive": {"f_aux_min": 0.90, "q_aux_min": 0.80},
            "negative": {"f_aux_max": 0.05, "q_aux_max": 0.05},
        },
    }


def run_pretrain_probes(splits: Dict[str, Dict[str, Any]], alpha: float, seed: int) -> Dict[str, Any]:
    dev = splits["concept_dev"]
    test = splits["concept_test"]
    rows: List[Dict[str, Any]] = []
    comparison_scores: Dict[Tuple[str, int, str], float] = {}

    for name, spec in concept_specs().items():
        result = run_logistic_concept(
            name,
            dev["acts"][8],
            test["acts"][8],
            dev["metrics"],
            test["metrics"],
            spec["positive"],
            spec["negative"],
            seed,
        )
        rows.append({
            "concept": name,
            "target": name,
            "layer": 8,
            "model": "pretrained_only_raw_cls_256d_logistic",
            "n_dev": result["n_dev"],
            "n_test": result["n_test"],
            "metric": "auroc",
            "dev_score": result["dev_auroc"],
            "test_score": result["test_auroc"],
            "n_features": result["n_features"],
        })
        comparison_scores[(f"{name} (raw CLS-256 logistic, new, matched methodology)", 8, "auroc")] = result["test_auroc"]

    y_dev = {
        "charge/energy (log_total_charge)": np.log1p(dev["metrics"]["total_charge"]).astype(np.float64)[:, None],
        "z_c": dev["metrics"]["z_c"].astype(np.float64)[:, None],
        "r_c": dev["metrics"]["r_c"].astype(np.float64)[:, None],
    }
    y_test = {
        "charge/energy (log_total_charge)": np.log1p(test["metrics"]["total_charge"]).astype(np.float64)[:, None],
        "z_c": test["metrics"]["z_c"].astype(np.float64)[:, None],
        "r_c": test["metrics"]["r_c"].astype(np.float64)[:, None],
    }
    for target in ("charge/energy (log_total_charge)", "z_c", "r_c"):
        target_layers = [8] if target.startswith("charge/energy") else [1, 2, 8]
        for layer in target_layers:
            r2 = float(ridge_r2(
                dev["acts"][layer].numpy(),
                y_dev[target],
                test["acts"][layer].numpy(),
                y_test[target],
                alpha,
            )[0])
            rows.append({
                "concept": target,
                "target": target,
                "layer": layer,
                "model": "pretrained_only_raw_cls_256d_ridge",
                "n_dev": int(y_dev[target].shape[0]),
                "n_test": int(y_test[target].shape[0]),
                "metric": "r2",
                "dev_score": "",
                "test_score": r2,
                "n_features": int(dev["acts"][layer].shape[1]),
            })
            comparison_scores[(target, layer, "r2")] = r2

    return {"rows": rows, "comparison_scores": comparison_scores}


def append_fine_tuned_rows(rows: List[Dict[str, Any]], fine_tuned_b1: Dict[str, Dict[str, Any]]) -> Dict[Tuple[str, int, str], float]:
    matched: Dict[Tuple[str, int, str], float] = {}
    for name, result in fine_tuned_b1.items():
        rows.append({
            "concept": name,
            "target": name,
            "layer": 8,
            "model": "fine_tuned_raw_cls_256d_logistic_cached",
            "n_dev": result["n_dev"],
            "n_test": result["n_test"],
            "metric": "auroc",
            "dev_score": result["dev_auroc"],
            "test_score": result["test_auroc"],
            "n_features": result["n_features"],
        })
        matched[(f"{name} (raw CLS-256 logistic, new, matched methodology)", 8, "auroc")] = result["test_auroc"]

    for (concept, layer, metric), score in FINE_TUNED_EXISTING.items():
        rows.append({
            "concept": concept,
            "target": concept,
            "layer": layer,
            "model": "fine_tuned_existing_reference",
            "n_dev": "",
            "n_test": "",
            "metric": metric,
            "dev_score": "",
            "test_score": score,
            "n_features": "",
        })
    return matched


def write_comparison_table(
    path: Path,
    pretrain_scores: Dict[Tuple[str, int, str], float],
    fine_tuned_matched: Dict[Tuple[str, int, str], float],
) -> None:
    lines = [
        "# Pretrained-Only Representational-Presence Probe",
        "",
        "Delta is `pretrained-only score - fine-tuned score`. The SAE-latent rows use existing "
        "fine-tuned headline numbers; the raw CLS rows are the matched-methodology comparison.",
        "",
        "| concept | layer | pretrained-only score | fine-tuned score | delta |",
        "|---|---:|---:|---:|---:|",
    ]

    rows: List[Tuple[str, int, str, float, float]] = []
    for name in ("clean/readout", "auxiliary"):
        raw_key = (f"{name} (raw CLS-256 logistic, new, matched methodology)", 8, "auroc")
        rows.append((
            f"{name} (SAE latent {'640' if name == 'clean/readout' else '195'}, existing)",
            8,
            "auroc",
            pretrain_scores[raw_key],
            FINE_TUNED_EXISTING[(f"{name} (SAE latent {'640' if name == 'clean/readout' else '195'}, existing)", 8, "auroc")],
        ))
        rows.append((raw_key[0], 8, "auroc", pretrain_scores[raw_key], fine_tuned_matched[raw_key]))

    for target in ("charge/energy (log_total_charge)", "z_c", "r_c"):
        for layer in ([1, 2, 8] if target != "charge/energy (log_total_charge)" else [8]):
            key = (target, layer, "r2")
            rows.append((target, layer, "r2", pretrain_scores[key], FINE_TUNED_EXISTING[key]))

    for concept, layer, _metric, pre, fine in rows:
        lines.append(f"| {concept} | L{layer} | {pre:.3f} | {fine:.3f} | {pre - fine:+.3f} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--checkpoint", type=Path, default=None)
    ap.add_argument("--overwrite-cache", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.checkpoint is not None:
        cfg.setdefault("paths", {})["checkpoint"] = str(args.checkpoint)

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    checkpoint = Path(cfg.get("paths", {}).get("checkpoint", DEFAULT_PRETRAIN_CHECKPOINT))
    data_dir = Path(cfg.get("paths", {}).get("data_dir", DEFAULT_DATA_DIR))
    sensor_geometry = Path(cfg.get("paths", {}).get("sensor_geometry", DEFAULT_SENSOR_GEOMETRY))
    cache_dir = Path(cfg.get("paths", {}).get("cache_dir", DEFAULT_CACHE_DIR))
    batch_size = int(cfg.get("activations", {}).get("data_batch_size", 256))
    seed = int(cfg.get("activations", {}).get("random_seed", 123))
    layers = [int(l) for l in cfg.get("probe", {}).get("layers", [1, 2, 8])]
    alpha = float(cfg.get("probe", {}).get("ridge_alpha", 1.0))
    checkpoint_kind = str(cfg.get("checkpoint_kind", "auto"))

    raw_state = load_checkpoint_state(checkpoint, torch.device("cpu"))
    detected = detect_checkpoint_kind(raw_state, checkpoint_kind)
    print(f"Checkpoint kind request={checkpoint_kind!r}, resolved={detected!r}")
    if checkpoint_kind == "auto" and detected != "pretraining":
        raise SystemExit(f"Expected auto checkpoint detection to resolve to 'pretraining', got {detected!r}")

    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"Device: {device}\nOutput: {out_dir}\nCache: {cache_dir}")
    ln_weight, ln_bias = load_final_layer_norm(checkpoint, device)
    geo = DetectorGeometry.from_config(cfg, sensor_geometry)
    backbone = load_polarbert_model(checkpoint, cfg, device, checkpoint_kind=checkpoint_kind)

    splits: Dict[str, Dict[str, Any]] = {}
    for split_name in ("concept_dev", "concept_test"):
        splits[split_name] = collect_or_load_pretrain_split(
            model=backbone,
            data_dir=data_dir,
            split_name=split_name,
            layers=layers,
            batch_size=batch_size,
            device=device,
            geo=geo,
            cache_dir=cache_dir,
            checkpoint=checkpoint,
            ln_weight=ln_weight,
            ln_bias=ln_bias,
            random_seed=seed,
            overwrite_cache=args.overwrite_cache,
        )

    pretrain = run_pretrain_probes(splits, alpha=alpha, seed=seed)
    rows = list(pretrain["rows"])
    fine_tuned_b1 = compute_fine_tuned_b1_baselines(seed=seed)
    fine_tuned_matched = append_fine_tuned_rows(rows, fine_tuned_b1)

    write_csv(out_dir / "probe_results.csv", rows)
    write_comparison_table(out_dir / "comparison_table.md", pretrain["comparison_scores"], fine_tuned_matched)
    write_json(out_dir / "metadata.json", {
        "cfg": cfg,
        "device": str(device),
        "checkpoint_kind_resolved": detected,
        "checkpoint": str(checkpoint),
        "layers": layers,
        "ridge_alpha": alpha,
        "fine_tuned_cache_dev": str(FINE_TUNED_CACHE_DEV),
        "fine_tuned_cache_test": str(FINE_TUNED_CACHE_TEST),
        "pretrain_cache_paths": {k: v["cache_path"] for k, v in splits.items()},
    })
    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()
