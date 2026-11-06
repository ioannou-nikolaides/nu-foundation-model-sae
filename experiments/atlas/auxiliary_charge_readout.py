#!/usr/bin/env python
"""High- vs low-charge AUROC of the brightness-associated support latent z_bs (973) and PC10 (Appendix B.3).

Companion to ``compare_pca_and_sparse_readouts.py`` for the PCA-vs-SAE comparison. It reuses the
PCA baseline config and metric helpers, loads the persisted layer-8 PCA model when available
(otherwise refits it on sae_train), recomputes PC10, and scores SAE latent 973 (z_bs) on the
same total-charge contrast under the same matched-control schemes.

Inputs: PCA baseline config, SAE checkpoint, optional PCA model file.
Outputs: charge_latent_auroc.csv and charge_latent_auroc.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import torch


DEFAULT_CONFIG = Path("experiments/atlas/configs/pca_comparison.yaml")
DEFAULT_PC = 10
DEFAULT_LATENT = 973


def load_project_helpers() -> None:
    """Import project/model helpers after argparse so ``--help`` stays light."""
    global PCAModel
    global auroc_from_scores, encode_sae, fit_pca_streaming, load_config, load_pca_model, load_sae
    global load_split_l8, matched_control_aurocs, save_pca_model, spearman_corr, top_mask
    global write_csv, write_json

    from experiments.atlas.validate_readouts import (
        auroc_from_scores,
        encode_sae,
        load_sae,
        top_mask,
    )
    from experiments.atlas.compare_pca_and_sparse_readouts import (
        load_split_l8,
        matched_control_aurocs,
    )
    from nu_foundation_model_sae.concept_validation.pca_baseline import (
        PCAModel,
        fit_pca_streaming,
        load_pca_model,
        save_pca_model,
        spearman_corr,
    )
    from nu_foundation_model_sae.concept_validation.reports import (
        write_csv,
        write_json,
    )
    from nu_foundation_model_sae.io import load_config


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def resolve_output_dir(cfg: dict[str, Any], override: Path | None) -> Path:
    if override is not None:
        out = override
    else:
        root = os.environ.get("NFM_ARTIFACT_ROOT")
        if root:
            out = Path(root) / "concept_validation" / "charge_latent_auroc"
        else:
            out = Path(cfg["paths"]["output_dir"]).parent / "concept_validation" / "charge_latent_auroc"
        out = out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def discover_pca_model(cfg: dict[str, Any], explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.exists() else None

    candidates: list[Path] = []
    configured = Path(cfg["paths"]["output_dir"]) / "pca_model_layer8.npz"
    candidates.append(configured)
    pca_root = Path(cfg["paths"]["output_dir"])
    candidates.extend(pca_root.glob("*/pca_model_layer8.npz"))

    env_root = os.environ.get("NFM_ARTIFACT_ROOT")
    if env_root:
        candidates.append(Path(env_root) / "reproduced" / "atlas" / "pca_model_layer8.npz")

    existing = sorted({p.resolve() for p in candidates if p.exists()}, key=lambda p: p.stat().st_mtime, reverse=True)
    return existing[0] if existing else None


def load_or_recompute_pca(
    cfg: dict[str, Any],
    layer: int,
    pca_model_path: Path | None,
    out_dir: Path,
) -> tuple[PCAModel, str, bool]:
    found = discover_pca_model(cfg, pca_model_path)
    if found is not None:
        print(f"[charge-auroc] loading PCA model: {found}", flush=True)
        return load_pca_model(found), str(found), False

    print("[charge-auroc] no persisted PCA model found; recomputing from sae_train", flush=True)
    try:
        sae_ckpt = torch.load(Path(cfg["paths"]["sae_checkpoint"]), map_location="cpu", weights_only=False)
    except TypeError:
        sae_ckpt = torch.load(Path(cfg["paths"]["sae_checkpoint"]), map_location="cpu")

    acts_fit, _, _, _ = load_split_l8(cfg, cfg["activations"]["fit_split"], layer)
    if cfg["normalization"]["source"] == "sae_checkpoint":
        mu = sae_ckpt["mu"].numpy().reshape(-1)
        sigma = sae_ckpt["sigma"].numpy().reshape(-1)
        norm_source = "sae_checkpoint"
    else:
        mu = acts_fit.mean(0)
        sigma = acts_fit.std(0).clip(1e-4)
        norm_source = "sae_train"

    model = fit_pca_streaming(
        acts_fit,
        mu,
        sigma,
        layer,
        norm_source,
        n_components=int(cfg["pca"]["n_components"]),
    )
    path = out_dir / "pca_model_layer8_recomputed.npz"
    save_pca_model(path, model)
    return model, str(path.resolve()), True


def charge_masks(
    charge: np.ndarray,
    high_quantile: float,
    low_quantile: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    high_threshold = float(np.quantile(charge, high_quantile))
    low_threshold = float(np.quantile(charge, low_quantile))
    high = charge >= high_threshold
    low = charge <= low_threshold
    binary = high | low
    labels = high[binary]
    return high, low, binary, labels, high_threshold, low_threshold


def orient_by_dev_log_charge(scores_dev: np.ndarray, charge_dev: np.ndarray) -> tuple[np.ndarray, float, int]:
    log_charge = np.log10(np.clip(charge_dev, 1.0, None))
    rho = spearman_corr(scores_dev, log_charge)
    sign = 1 if (not np.isfinite(rho) or rho >= 0) else -1
    return scores_dev * sign, float(rho), sign


def score_row(
    name: str,
    signed_scores_all_test: np.ndarray,
    labels_test: np.ndarray,
    binary_test: np.ndarray,
    high_test: np.ndarray,
    metrics_bin_test: dict[str, np.ndarray],
    controls_cfg: dict[str, Any],
    dev_spearman_signed: float,
    sign: int,
) -> dict[str, Any]:
    scores_binary = signed_scores_all_test[binary_test]
    control_aurocs = matched_control_aurocs(
        scores_binary,
        labels_test,
        metrics_bin_test,
        controls_cfg["charge_target_specs"],
        int(controls_cfg["quantile_bins"]),
        int(controls_cfg["min_per_class_per_bin"]),
        int(controls_cfg["random_seed"]),
        {},
    )
    finite_controls = [v for v in control_aurocs.values() if np.isfinite(v)]
    top1 = top_mask(signed_scores_all_test, 0.01)
    base = float(high_test.mean())
    return {
        "score": name,
        "auroc_test": auroc_from_scores(labels_test, scores_binary),
        "control_auroc_strictest": min(finite_controls) if finite_controls else float("nan"),
        "top1pct_enrichment": float(high_test[top1].mean()) / max(base, 1e-12),
        "n_pos": int(labels_test.sum()),
        "n_neg": int((~labels_test).sum()),
        "dev_spearman_signed": dev_spearman_signed,
        "orientation_sign": sign,
        **{f"control_{k}_auroc": v for k, v in control_aurocs.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--pca-model", type=Path, default=None)
    parser.add_argument("--pc", type=int, default=DEFAULT_PC)
    parser.add_argument("--latent", type=int, default=DEFAULT_LATENT)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    load_project_helpers()

    cfg = load_config(args.config)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    layer = int(cfg["activations"]["layer"])
    batch_size = int(cfg["activations"]["data_batch_size"])
    controls_cfg = dict(cfg["controls"])
    concept = cfg["concepts"]["charge"]
    high_quantile = float(concept["binary"]["high_quantile"])
    low_quantile = float(concept["binary"]["low_quantile"])
    device = resolve_device(args.device)
    print(f"[charge-auroc] output: {out_dir}", flush=True)

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    if "${" in str(sae_path) or not sae_path.exists():
        raise FileNotFoundError(f"SAE checkpoint is not resolved or missing: {sae_path}")

    pca_model, pca_source, pca_recomputed = load_or_recompute_pca(cfg, layer, args.pca_model, out_dir)

    acts_dev, _, charge_dev_t, metrics_dev = load_split_l8(cfg, cfg["activations"]["dev_split"], layer)
    acts_test, _, charge_test_t, metrics_test = load_split_l8(cfg, cfg["activations"]["test_split"], layer)
    charge_dev = charge_dev_t.numpy() if charge_dev_t is not None else metrics_dev["total_charge"]
    charge_test = charge_test_t.numpy() if charge_test_t is not None else metrics_test["total_charge"]

    _, _, binary_test, labels_test, high_threshold_test, low_threshold_test = charge_masks(
        charge_test,
        high_quantile,
        low_quantile,
    )
    high_test = charge_test >= high_threshold_test
    metrics_bin_test = {k: v[binary_test] for k, v in metrics_test.items()}

    s_dev = pca_model.score(pca_model.normalize(acts_dev))[:, args.pc]
    s_test = pca_model.score(pca_model.normalize(acts_test))[:, args.pc]
    _, pc_dev_rho, pc_sign = orient_by_dev_log_charge(s_dev, charge_dev)
    pc_test_signed = s_test * pc_sign

    sae, mu, sigma, ckpt = load_sae(sae_path, device)
    z_dev = encode_sae(sae, torch.from_numpy(acts_dev), mu, sigma, device, batch_size)[:, args.latent]
    z_test = encode_sae(sae, torch.from_numpy(acts_test), mu, sigma, device, batch_size)[:, args.latent]
    _, z_dev_rho, z_sign = orient_by_dev_log_charge(z_dev, charge_dev)
    z_test_signed = z_test * z_sign

    rows = [
        score_row(
            f"PC{args.pc}",
            pc_test_signed,
            labels_test,
            binary_test,
            high_test,
            metrics_bin_test,
            controls_cfg,
            pc_dev_rho,
            pc_sign,
        ),
        score_row(
            f"z{args.latent}",
            z_test_signed,
            labels_test,
            binary_test,
            high_test,
            metrics_bin_test,
            controls_cfg,
            z_dev_rho,
            z_sign,
        ),
    ]

    metadata = {
        "config": str(args.config),
        "layer": layer,
        "sae_checkpoint": str(sae_path.resolve()),
        "sae_checkpoint_row": ckpt.get("row", {}),
        "pca_model": pca_source,
        "pca_recomputed": pca_recomputed,
        "contrast": {
            "variable": "total_charge",
            "positive": f"total_charge >= concept_test {high_quantile:.2f} quantile",
            "negative": f"total_charge <= concept_test {low_quantile:.2f} quantile",
            "high_quantile": high_quantile,
            "low_quantile": low_quantile,
            "high_threshold_test": high_threshold_test,
            "low_threshold_test": low_threshold_test,
            "sign_orientation": "dev-set Spearman(score, log10(total_charge)); flip when negative",
        },
        "controls": {
            "scheme": "PCA baseline charge_target_specs; never match on total_charge",
            "specs": controls_cfg["charge_target_specs"],
            "quantile_bins": int(controls_cfg["quantile_bins"]),
            "min_per_class_per_bin": int(controls_cfg["min_per_class_per_bin"]),
            "random_seed": int(controls_cfg["random_seed"]),
            "strictest_convention": "minimum finite matched-control AUROC across charge_target_specs",
        },
        "n_concept_test_events": int(len(charge_test)),
        "n_binary_events": int(binary_test.sum()),
    }

    write_csv(out_dir / "charge_latent_auroc.csv", rows)
    write_json(out_dir / "charge_latent_auroc.json", {"rows": rows, "metadata": metadata})
    print(json.dumps({"output_dir": str(out_dir), "rows": rows}, indent=2), flush=True)


if __name__ == "__main__":
    main()
