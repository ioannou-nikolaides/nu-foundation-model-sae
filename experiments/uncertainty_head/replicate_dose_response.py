#!/usr/bin/env python
"""Uncertainty-head dose response (z -> s z) of the z_bs support latents across dictionary seeds (Appendix C.5).

Tests whether the monotone dose response of the uncertainty head reported for
the seed-1 z_bs latent (973) also holds for the corresponding z_bs support
latents of the other dictionary seeds, using saved layer-8 CLS activations
instead of backbone forward passes.

Inputs: cached CLS activations, the trained uncertainty MLP checkpoint, the
per-seed dictionary checkpoints and the support-latent definitions config.
Outputs: per-seed dose-response tables, verdicts and a Markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nu_foundation_model_sae.sae import TopKSparseAutoencoder

SUPPORT_COORDINATES = {1: 973, 2: 119, 3: 661, 4: 781}
S_VALUES = [0.0, 0.5, 0.8, 1.25, 2.0]
DEFAULT_BRIGHT_THRESHOLD = 160.0
P80_BRIGHT_THRESHOLD = 215.3564
DIM_THRESHOLD = 122.1636962890625
CLASSES = {
    "clean_bright": {"f_aux_max": 0.05, "q_aux_max": 0.05, "total_charge_min": DEFAULT_BRIGHT_THRESHOLD},
    "clean_dim": {
        "f_aux_max": 0.05,
        "q_aux_max": 0.05,
        "total_charge_max": DIM_THRESHOLD,
    },
}
SUMMARY_HEADER = [
    "display_seed",
    "support_coordinate",
    "class",
    "s",
    "M1",
    "M2",
    "M3",
    "control_M1_mean",
    "control_M1_median",
    "control_M1_std",
    "M1_z",
    "monotonicity_spearman",
    "monotone",
]
# Seed-1 uncertainty-head M1 (mean shift in predicted log error) per class and dose s, as reported in the paper (Appendix C.5).
PUBLISHED_CRITERION_M1 = {
    ("clean_bright", 0.0): 0.1772,
    ("clean_bright", 0.5): 0.1143,
    ("clean_bright", 0.8): 0.0524,
    ("clean_bright", 1.25): -0.0782,
    ("clean_bright", 2.0): -0.3945,
    ("clean_dim", 0.0): 0.2085,
    ("clean_dim", 0.5): 0.1228,
    ("clean_dim", 0.8): 0.0538,
    ("clean_dim", 1.25): -0.0761,
    ("clean_dim", 2.0): -0.3613,
}
PUBLISHED_CRITERION_COUNTS = {"clean_bright": 472, "clean_dim": 246}
DEFAULT_CACHE_NPZ = "${NFM_ARTIFACT_ROOT}/uncertainty_head/inputs_causal_test.npz"
DEFAULT_OUT_DIR = "${NFM_ARTIFACT_ROOT}/concept_validation/crossseed_uncertainty_head_dose"


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def _finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_classes(bright_threshold: float = DEFAULT_BRIGHT_THRESHOLD) -> dict[str, dict[str, float]]:
    return {
        "clean_bright": {
            "f_aux_max": 0.05,
            "q_aux_max": 0.05,
            "total_charge_min": float(bright_threshold),
        },
        "clean_dim": {
            "f_aux_max": 0.05,
            "q_aux_max": 0.05,
            "total_charge_max": DIM_THRESHOLD,
        },
    }


def is_default_bright_threshold(bright_threshold: float) -> bool:
    return bool(np.isclose(float(bright_threshold), DEFAULT_BRIGHT_THRESHOLD, rtol=0.0, atol=1e-12))


def threshold_tag(bright_threshold: float) -> str:
    if np.isclose(float(bright_threshold), P80_BRIGHT_THRESHOLD, rtol=0.0, atol=1e-6):
        return "p80"
    text = f"{float(bright_threshold):.6f}".rstrip("0").rstrip(".")
    return "bright" + "".join(ch if ch.isalnum() else "p" for ch in text)


def default_output_dir_for_threshold(bright_threshold: float) -> Path:
    base = _expand_env_path(DEFAULT_OUT_DIR)
    if is_default_bright_threshold(bright_threshold):
        return base
    return base.with_name(f"{base.name}_{threshold_tag(bright_threshold)}")


def _rank_average(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(x.size, dtype=np.float64)
    i = 0
    while i < x.size:
        j = i + 1
        while j < x.size and x[order[j]] == x[order[i]]:
            j += 1
        ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
        i = j
    return ranks


def spearman_np(x: list[float] | np.ndarray, y: list[float] | np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xa) & np.isfinite(ya)
    if int(mask.sum()) < 2:
        return float("nan")
    rx = _rank_average(xa[mask])
    ry = _rank_average(ya[mask])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom == 0.0:
        return float("nan")
    rho = float(np.sum(rx * ry) / denom)
    if np.isclose(rho, 1.0, atol=1e-12):
        return 1.0
    if np.isclose(rho, -1.0, atol=1e-12):
        return -1.0
    return rho


def monotonicity_verdict(s_values: list[float], m1_values: list[float]) -> dict[str, Any]:
    rho = spearman_np(s_values, m1_values)
    monotone = bool(np.isfinite(rho) and abs(float(rho)) == 1.0)
    return {
        "monotonicity_spearman": float(rho),
        "monotone": monotone,
        "sign_matches_seed1": bool(np.isfinite(rho) and float(rho) < 0.0),
    }


def seed_replicates_uncertainty_head_monotonicity(class_verdicts: dict[str, dict[str, Any]]) -> bool:
    return bool(
        all(
            bool(class_verdicts.get(cls, {}).get("monotone"))
            and bool(class_verdicts.get(cls, {}).get("sign_matches_seed1"))
            for cls in CLASSES
        )
    )


def criterion_seed1_reproduction(
    rows: list[dict[str, Any]],
    tolerance: float = 0.005,
    expected: dict[tuple[str, float], float] | None = None,
    expected_counts: dict[str, int] | None = None,
    skip_bright: bool = False,
    bright_threshold: float = DEFAULT_BRIGHT_THRESHOLD,
) -> dict[str, Any]:
    expected = expected or PUBLISHED_CRITERION_M1
    expected_counts = expected_counts or PUBLISHED_CRITERION_COUNTS
    by_key = {(str(r["class"]), float(r["s"])): float(r["M1"]) for r in rows}
    m1_checks = []
    skipped_checks = []
    for key, published in expected.items():
        if skip_bright and key[0] == "clean_bright":
            skipped_checks.append(
                {
                    "type": "M1",
                    "class": key[0],
                    "s": key[1],
                    "reason": (
                        "clean_bright paper value (Appendix C.5) uses total_charge_min=160.0; "
                        f"current bright_threshold={float(bright_threshold):.6f}"
                    ),
                }
            )
            continue
        observed = by_key.get(key, float("nan"))
        diff = abs(observed - float(published)) if np.isfinite(observed) else float("inf")
        m1_checks.append(
            {
                "class": key[0],
                "s": key[1],
                "published_M1": float(published),
                "observed_M1": float(observed),
                "abs_diff": float(diff),
                "passed": bool(diff <= tolerance),
            }
        )

    count_checks = []
    for cls_name, expected_n in expected_counts.items():
        if skip_bright and cls_name == "clean_bright":
            skipped_checks.append(
                {
                    "type": "count",
                    "class": cls_name,
                    "reason": (
                        "clean_bright paper count uses total_charge_min=160.0; "
                        f"current bright_threshold={float(bright_threshold):.6f}"
                    ),
                }
            )
            continue
        observed_values = {
            int(row["n_events"])
            for row in rows
            if str(row.get("class")) == cls_name and "n_events" in row
        }
        observed = next(iter(observed_values)) if len(observed_values) == 1 else None
        count_checks.append(
            {
                "class": cls_name,
                "expected_n_events": int(expected_n),
                "observed_n_events": int(observed) if observed is not None else None,
                "passed": bool(observed == int(expected_n)),
            }
        )
    return {
        "criterion": "seed1_published_intervention_reproduction",
        "tolerance": float(tolerance),
        "bright_threshold": float(bright_threshold),
        "skipped_bright_class_criterions": bool(skip_bright),
        "skipped_checks": skipped_checks,
        "passed": bool(all(c["passed"] for c in m1_checks) and all(c["passed"] for c in count_checks)),
        "checks": m1_checks,
        "count_checks": count_checks,
    }


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_HEADER})


def write_threshold_metadata_csv(path: Path, bright_threshold: float, class_counts: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "value"])
        writer.writeheader()
        writer.writerow({"key": "bright_threshold", "value": f"{float(bright_threshold):.6f}"})
        for name, count in class_counts.items():
            writer.writerow({"key": f"{name}_n_events", "value": int(count)})


def write_markdown_report(path: Path, verdicts: dict[int, dict[str, Any]], bright_threshold: float = DEFAULT_BRIGHT_THRESHOLD) -> None:
    replicated = sum(
        1
        for seed in (2, 3, 4)
        if bool(verdicts.get(seed, {}).get("replicates_uncertainty_head_monotonicity"))
    )
    lines = [
        "# Uncertainty-Head z_bs Dose Response Across Dictionary Seeds",
        "",
        f"Report threshold: clean_bright total_charge_min={float(bright_threshold):.6f}; clean_dim total_charge_max={DIM_THRESHOLD:.13f}.",
        "",
        (
            "Headline: the monotone uncertainty-head dose response replicates in "
            f"{replicated}/3 non-reference seeds (display seeds 2-4), contrasting "
            "with the V-shaped direction-head response for these same latents."
        ),
        "",
        "| display seed | support_coordinate | bright rho | bright monotone | dim rho | dim monotone | replicates |",
        "|---:|---:|---:|:---:|---:|:---:|:---:|",
    ]
    for seed in sorted(verdicts):
        row = verdicts[seed]
        by_class = row.get("classes", {})
        bright = by_class.get("clean_bright", {})
        dim = by_class.get("clean_dim", {})
        lines.append(
            f"| {seed} | {row.get('support_coordinate', '')} | "
            f"{_finite_float(bright.get('monotonicity_spearman')):.3f} | {bool(bright.get('monotone'))} | "
            f"{_finite_float(dim.get('monotonicity_spearman')):.3f} | {bool(dim.get('monotone'))} | "
            f"{bool(row.get('replicates_uncertainty_head_monotonicity'))} |"
        )
    path.write_text("\n".join(lines) + "\n")


def _summarize_prediction(name: str, pred: np.ndarray, masks: dict[str, np.ndarray]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "name": name,
        "n_events": int(pred.size),
        "mean": float(np.mean(pred)),
        "std": float(np.std(pred)),
        "median": float(np.median(pred)),
    }
    for cls, mask in masks.items():
        arr = pred[np.asarray(mask, dtype=bool)]
        out[f"{cls}_n"] = int(arr.size)
        out[f"{cls}_mean"] = float(np.mean(arr)) if arr.size else float("nan")
        out[f"{cls}_std"] = float(np.std(arr)) if arr.size else float("nan")
    return out


def _load_step_harness() -> tuple[Any, Any, Any, Any]:
    from experiments.atlas.replicate_brightness_support import (
        Manifest,
        restore_manifest,
        run_or_load_step,
        write_json,
    )

    return Manifest, restore_manifest, run_or_load_step, write_json


def _expand_env_path(value: str) -> Path:
    return Path(os.path.expandvars(value)).expanduser()


def resolve_device(spec: str) -> Any:
    import torch

    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def load_sae(path: Path, device: Any) -> tuple[Any, Any, Any, dict[str, Any]]:
    import torch

    try:
        ckpt = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    row = ckpt.get("row", {})
    sae = TopKSparseAutoencoder(
        input_dim=int(ckpt["mu"].shape[-1]),
        hidden_dim=int(ckpt["hidden_dim"]),
        k=int(ckpt["k"]),
        aux_k=int(row.get("aux_k", 512)),
        aux_coef=float(row.get("aux_coef", 0.0)),
        dead_steps_threshold=int(row.get("dead_steps_threshold", 256)),
        batch_topk=(row.get("sae_mode", "batchtopk") == "batchtopk"),
        encoder_init_decoder=bool(row.get("encoder_init_decoder", True)),
    ).to(device)
    sae.load_state_dict(ckpt["model_state_dict"])
    sae.eval()
    for p in sae.parameters():
        p.requires_grad = False
    return sae, ckpt["mu"].to(device), ckpt["sigma"].to(device), ckpt


def _load_u_mlp(path: Path, cfg: dict[str, Any], device: Any) -> Any:
    import torch

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    arch = ckpt.get("architecture", {})
    input_dim = int(arch.get("input_dim", cfg.get("mlp", {}).get("input_dim", 256)))
    hidden_dim = int(arch.get("hidden_dim", cfg.get("mlp", {}).get("hidden_dim", 128)))
    dropout = float(arch.get("dropout", cfg.get("mlp", {}).get("dropout", 0.1)))
    model = torch.nn.Sequential(
        torch.nn.Linear(input_dim, hidden_dim),
        torch.nn.GELU(),
        torch.nn.Dropout(dropout),
        torch.nn.Linear(hidden_dim, 1),
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def _load_head_frame(path: Path, device: Any) -> dict[str, Any]:
    import torch

    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(path, map_location=device)
    missing = [key for key in ("mu", "sigma") if key not in ckpt]
    if missing:
        raise RuntimeError(f"uncertainty MLP checkpoint {path} missing keys: {missing}")
    return {"mu": ckpt["mu"].to(device), "sigma": ckpt["sigma"].to(device)}


def _assert_same_frame(name: str, sae_mu: Any, sae_sigma: Any, head_frame: dict[str, Any]) -> dict[str, Any]:
    import torch

    mu = sae_mu.detach().cpu() if hasattr(sae_mu, "detach") else torch.tensor(sae_mu)
    sigma = sae_sigma.detach().cpu() if hasattr(sae_sigma, "detach") else torch.tensor(sae_sigma)
    hmu = head_frame["mu"].detach().cpu() if hasattr(head_frame["mu"], "detach") else torch.tensor(head_frame["mu"])
    hsig = head_frame["sigma"].detach().cpu() if hasattr(head_frame["sigma"], "detach") else torch.tensor(head_frame["sigma"])
    if tuple(mu.shape) != tuple(hmu.shape) or tuple(sigma.shape) != tuple(hsig.shape):
        raise RuntimeError(
            f"{name}: SAE/head frame shape mismatch: mu {tuple(mu.shape)} vs {tuple(hmu.shape)}, "
            f"sigma {tuple(sigma.shape)} vs {tuple(hsig.shape)}"
        )
    mu_diff = float(torch.max(torch.abs(mu - hmu)).item())
    sigma_diff = float(torch.max(torch.abs(sigma - hsig)).item())
    out = {
        "name": name,
        "mu_shape": list(mu.shape),
        "sigma_shape": list(sigma.shape),
        "mu_max_abs_diff": mu_diff,
        "sigma_max_abs_diff": sigma_diff,
        "passed": bool(mu_diff == 0.0 and sigma_diff == 0.0),
    }
    if not out["passed"]:
        raise RuntimeError(f"{name}: SAE/head mu/sigma mismatch: {out}")
    return out


def _load_cached_context(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    missing = [key for key in ("cls_raw", "metrics", "delta_psi") if key not in data]
    if missing:
        raise RuntimeError(f"Cache {path} missing keys: {missing}")
    metrics = data["metrics"].item()
    metrics = {str(key): np.asarray(value) for key, value in metrics.items()}
    delta_psi = np.asarray(data["delta_psi"], dtype=np.float32)
    metrics["delta_psi"] = delta_psi
    if "y" in data:
        metrics["y"] = np.asarray(data["y"])
    cls_raw = np.asarray(data["cls_raw"], dtype=np.float32)
    if cls_raw.ndim != 2:
        raise RuntimeError(f"Cache {path} cls_raw has shape {cls_raw.shape}; expected (n_events, d_model)")
    n_events = int(cls_raw.shape[0])
    bad_lengths = {key: value.shape for key, value in metrics.items() if value.shape[0] != n_events}
    if bad_lengths:
        raise RuntimeError(f"Cache {path} metric length mismatch for n_events={n_events}: {bad_lengths}")
    return {"cls_raw": cls_raw, "metrics": metrics, "delta_psi": delta_psi}


def _encode_cached_cls(sae: Any, cls_raw: np.ndarray, mu: Any, sigma: Any, device: Any, batch_size: int) -> Any:
    import torch

    parts: list[Any] = []
    cls_t = torch.tensor(cls_raw, dtype=torch.float32)
    mu_d = mu.to(device)
    sigma_d = sigma.to(device)
    with torch.no_grad():
        for start in range(0, cls_t.shape[0], batch_size):
            x = cls_t[start:start + batch_size].to(device)
            z = sae.encode((x - mu_d) / sigma_d)
            parts.append(z.detach().cpu())
    return torch.cat(parts, dim=0).float()


def predict_u_mlp_from_z(
    sae: Any,
    z: Any,
    sae_mu: Any,
    sae_sigma: Any,
    head_frame: dict[str, Any],
    u_mlp: Any,
    device: Any,
    batch_size: int,
    return_h_norm: bool = False,
    latent_id: int | None = None,
    scale: float = 1.0,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    import torch

    pred_parts: list[np.ndarray] = []
    h_norm_parts: list[np.ndarray] = []
    mu_d = sae_mu.to(device)
    sigma_d = sae_sigma.to(device)
    head_mu = head_frame["mu"].to(device)
    head_sigma = head_frame["sigma"].to(device)
    with torch.no_grad():
        for start in range(0, z.shape[0], batch_size):
            zb = z[start:start + batch_size].to(device)
            if latent_id is not None:
                zb = zb.clone()
                zb[:, int(latent_id)] = zb[:, int(latent_id)] * float(scale)
            recon = sae.decoder(zb) + sae.pre_bias
            new_cls = recon * sigma_d + mu_d
            h_norm = (new_cls - head_mu) / head_sigma
            out = u_mlp(h_norm).squeeze(-1)
            pred_parts.append(out.detach().cpu().numpy().astype(np.float32))
            if return_h_norm:
                h_norm_parts.append(h_norm.detach().cpu().numpy().astype(np.float32))
    pred = np.concatenate(pred_parts, axis=0)
    if return_h_norm:
        return pred, np.concatenate(h_norm_parts, axis=0)
    return pred


def predict_u_mlp_from_h_norm(
    h_norm: Any,
    u_mlp: Any,
    device: Any,
    batch_size: int,
    z0: Any | None = None,
    latent_id: int | None = None,
    scale: float = 1.0,
    direction: Any | None = None,
) -> np.ndarray:
    import torch

    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, h_norm.shape[0], batch_size):
            hb = h_norm[start:start + batch_size].to(device)
            if latent_id is not None:
                if z0 is None or direction is None:
                    raise ValueError("z0 and direction are required for latent-scaled h_norm prediction")
                hb = hb.clone()
                coeff = ((float(scale) - 1.0) * z0[start:start + batch_size, int(latent_id)]).to(device)
                hb += coeff.unsqueeze(1) * direction.to(device).unsqueeze(0)
            out = u_mlp(hb).squeeze(-1)
            parts.append(out.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def predict_many_scaled_h_norm(
    h_norm: Any,
    u_mlp: Any,
    device: Any,
    batch_size: int,
    z0: Any,
    latent_ids: list[int],
    scale: float,
    directions: dict[int, Any],
) -> dict[int, np.ndarray]:
    import torch

    latent_ids = [int(latent_id) for latent_id in latent_ids]
    direction_t = torch.stack([directions[latent_id] for latent_id in latent_ids], dim=0).to(device)
    parts: list[np.ndarray] = []
    latent_index = torch.tensor(latent_ids, dtype=torch.long)
    with torch.no_grad():
        for start in range(0, h_norm.shape[0], batch_size):
            hb = h_norm[start:start + batch_size].to(device)
            zb = z0[start:start + batch_size, latent_index].to(device)
            coeff = (float(scale) - 1.0) * zb.t().unsqueeze(2)
            h_all = hb.unsqueeze(0) + coeff * direction_t.unsqueeze(1)
            flat = h_all.reshape(-1, h_all.shape[-1])
            out = u_mlp(flat).squeeze(-1).reshape(len(latent_ids), -1)
            parts.append(out.detach().cpu().numpy().astype(np.float32))
    stacked = np.concatenate(parts, axis=1)
    return {latent_id: stacked[i] for i, latent_id in enumerate(latent_ids)}


def _latent_h_norm_direction(sae: Any, latent: int, sae_sigma: Any, head_frame: dict[str, Any]) -> Any:
    sigma = sae_sigma.detach().cpu().reshape(-1).float()
    head_sigma = head_frame["sigma"].detach().cpu().reshape(-1).float()
    decoder_col = sae.decoder.weight[:, int(latent)].detach().cpu().float()
    return decoder_col * (sigma / head_sigma)


def _intervention_auroc_delta(
    baseline_pred: np.ndarray,
    intervened_pred: np.ndarray,
    delta_dev: np.ndarray,
    delta_eval: np.ndarray,
    mask: np.ndarray,
) -> tuple[float, float, float]:
    from sklearn.metrics import roc_auc_score

    p75 = float(np.percentile(delta_dev, 75))
    p25 = float(np.percentile(delta_dev, 25))
    sub = np.asarray(mask, dtype=bool) & ((delta_eval > p75) | (delta_eval < p25))
    if int(sub.sum()) < 2:
        return float("nan"), float("nan"), float("nan")
    y = (delta_eval[sub] > p75).astype(int)
    if np.unique(y).size < 2:
        return float("nan"), float("nan"), float("nan")
    base = float(roc_auc_score(y, baseline_pred[sub]))
    interv = float(roc_auc_score(y, intervened_pred[sub]))
    return interv - base, base, interv


def _intervention_metrics(
    baseline_pred: np.ndarray,
    intervened_pred: np.ndarray,
    delta_dev: np.ndarray,
    delta_eval: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) == 0:
        return {
            "n_events": 0,
            "M1": float("nan"),
            "M2": float("nan"),
            "M3": float("nan"),
            "baseline_auroc": float("nan"),
            "intervened_auroc": float("nan"),
            "baseline_spearman": float("nan"),
            "intervened_spearman": float("nan"),
        }
    m2, base_auc, int_auc = _intervention_auroc_delta(baseline_pred, intervened_pred, delta_dev, delta_eval, m)
    base_rho = spearman_np(baseline_pred[m], delta_eval[m])
    int_rho = spearman_np(intervened_pred[m], delta_eval[m])
    return {
        "n_events": int(m.sum()),
        "M1": float(np.mean(intervened_pred[m] - baseline_pred[m])),
        "M2": m2,
        "M3": float(int_rho - base_rho) if np.isfinite(base_rho) and np.isfinite(int_rho) else float("nan"),
        "baseline_auroc": base_auc,
        "intervened_auroc": int_auc,
        "baseline_spearman": float(base_rho),
        "intervened_spearman": float(int_rho),
    }


def _z_score_intervention(target: float, controls: list[float] | np.ndarray) -> float:
    arr = np.asarray(controls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    mean = float(arr.mean())
    std = float(arr.std(ddof=0))
    if std <= 0:
        return float("inf") if target > mean else (float("-inf") if target < mean else 0.0)
    return (float(target) - mean) / std


def _control_stats_intervention(values: list[float] | np.ndarray, prefix: str) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {f"{prefix}_mean": float("nan"), f"{prefix}_median": float("nan"), f"{prefix}_std": float("nan")}
    return {
        f"{prefix}_mean": float(arr.mean()),
        f"{prefix}_median": float(np.median(arr)),
        f"{prefix}_std": float(arr.std(ddof=0)),
    }


def _metric_lists(control_metrics_list: list[dict[str, float]]) -> dict[str, list[float]]:
    return {metric: [float(cm[metric]) for cm in control_metrics_list] for metric in ("M1", "M2", "M3")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--uncertainty-config",
        type=Path,
        default=Path("experiments/uncertainty_head/configs/uncertainty_head.yaml"),
    )
    ap.add_argument(
        "--cross-seed-config",
        type=Path,
        default=Path("experiments/atlas/configs/concepts/brightness_support_replication.yaml"),
    )
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", default=None, help="Comma-separated display seeds. Must include seed 1 (reproduction check).")
    ap.add_argument(
        "--uncertainty-head-checkpoint",
        type=Path,
        default=_expand_env_path("${NFM_ARTIFACT_ROOT}/uncertainty_head/mlp.pt"),
    )
    ap.add_argument("--cache-npz", type=Path, default=_expand_env_path(DEFAULT_CACHE_NPZ))
    ap.add_argument(
        "--bright-threshold",
        type=float,
        default=DEFAULT_BRIGHT_THRESHOLD,
        help="total_charge_min for bright-clean events. Default preserves the paper criterion (Q_tot >= 160 p.e.).",
    )
    args = ap.parse_args()

    import torch

    from experiments.direction_head.removal_writing_dose import density_exclusion_set
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
    from nu_foundation_model_sae.concept_validation.interventions import select_control_latents
    from nu_foundation_model_sae.io import load_config

    _manifest_cls, restore_manifest, run_or_load_step, write_json = _load_step_harness()

    cfg = load_config(args.uncertainty_config)
    xseed_cfg = load_config(args.cross_seed_config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    batch_size = int(cfg.get("data_batch_size", 256))
    seed = int(cfg.get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)

    bright_threshold = float(args.bright_threshold)
    classes = build_classes(bright_threshold)
    skip_bright_criterions = not is_default_bright_threshold(bright_threshold)
    out_dir = Path(args.output_dir) if args.output_dir is not None else default_output_dir_for_threshold(bright_threshold)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = restore_manifest(out_dir / "manifest.json")

    seed_entries = list(xseed_cfg["seeds"])
    if args.seeds:
        selected = {int(x.strip()) for x in args.seeds.split(",") if x.strip()}
        if 1 not in selected:
            raise SystemExit("Seed 1 must be selected because the seed-1 reproduction check is mandatory.")
        seed_entries = [entry for entry in seed_entries if int(entry["display_seed"]) in selected]
    if not any(int(entry["display_seed"]) == 1 for entry in seed_entries):
        raise SystemExit("Seed 1 is required for the seed-1 reproduction check.")

    cfg.setdefault("intervention", {})
    cfg["intervention"]["classes"] = classes
    cfg["intervention"]["dose_s_values"] = S_VALUES
    cfg["intervention"]["causal_split"] = "causal_test"
    cfg["intervention"]["n_controls"] = 20
    cfg["intervention"]["density_firing_rate_threshold"] = 0.30
    cfg["intervention"]["density_top_decile_frac"] = 0.90
    cfg.setdefault("checkpoints", {})

    print(f"Device: {device}", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Seeds: {[int(e['display_seed']) for e in seed_entries]}", flush=True)
    print(f"Bright threshold: {bright_threshold:.6f}", flush=True)
    if skip_bright_criterions:
        print(
            "Skipping clean_bright seed-1 reproduction checks because --bright-threshold "
            f"{bright_threshold:.6f} differs from the paper default {DEFAULT_BRIGHT_THRESHOLD:.1f}. "
            "clean_dim checks remain enforced.",
            flush=True,
        )
    print(f"uncertainty MLP checkpoint: {args.uncertainty_head_checkpoint}", flush=True)
    print(f"Cache npz: {args.cache_npz}", flush=True)

    u_mlp = _load_u_mlp(Path(args.uncertainty_head_checkpoint), cfg, device)
    head_frame = _load_head_frame(Path(args.uncertainty_head_checkpoint), device)
    cache_ctx = _load_cached_context(Path(args.cache_npz))
    metrics = cache_ctx["metrics"]
    delta_psi = cache_ctx["delta_psi"]
    masks = {name: mask_from_cuts(metrics, cuts) for name, cuts in classes.items()}
    class_counts = {name: int(mask.sum()) for name, mask in masks.items()}
    print(
        "Class counts: " + ", ".join(f"{name}={count}" for name, count in class_counts.items()),
        flush=True,
    )

    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        support_coordinate = int(SUPPORT_COORDINATES[display_seed])
        seed_dir = out_dir / f"seed{display_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        sae, mu, sigma, _sae_ckpt = load_sae(Path(entry["checkpoint"]), device)
        frame_check = _assert_same_frame(f"seed{display_seed}", mu, sigma, head_frame)
        write_json(out_dir / f"seed{display_seed}_frame_check.json", frame_check)
        z0 = _encode_cached_cls(sae, cache_ctx["cls_raw"], mu, sigma, device, batch_size)
        print(f"\n=== Seed {display_seed}, support_coordinate {support_coordinate} ===", flush=True)

        def _dose(sdir: Path) -> dict[str, Any]:
            z_np = z0.numpy().astype(np.float32, copy=False)
            density_excluded = density_exclusion_set(z_np, 0.30, 0.90)
            control_latents = [
                int(x)
                for x in select_control_latents(
                    z_np,
                    support_coordinate,
                    20,
                    "matched_firing_rate",
                    exclude=sorted(density_excluded),
                )
            ]
            baseline_pred, baseline_h_norm = predict_u_mlp_from_z(
                sae,
                z0,
                mu,
                sigma,
                head_frame,
                u_mlp,
                device,
                batch_size,
                return_h_norm=True,
            )
            baseline_h_norm_t = torch.tensor(baseline_h_norm, dtype=torch.float32)
            latent_directions = {
                int(latent): _latent_h_norm_direction(sae, int(latent), sigma, head_frame)
                for latent in [support_coordinate, *control_latents]
            }
            rows: list[dict[str, Any]] = []
            control_rows: list[dict[str, Any]] = []
            intervention_latents = [support_coordinate, *control_latents]
            for s in S_VALUES:
                print(f"[seed {display_seed}] dose support_coordinate={support_coordinate} s={s:g}", flush=True)
                pred_by_latent = predict_many_scaled_h_norm(
                    baseline_h_norm_t,
                    u_mlp,
                    device,
                    batch_size,
                    z0=z0,
                    scale=float(s),
                    latent_ids=intervention_latents,
                    directions=latent_directions,
                )
                pred = pred_by_latent[support_coordinate]
                for cls_name in CLASSES:
                    metrics_row = _intervention_metrics(
                        baseline_pred,
                        pred,
                        delta_psi,
                        delta_psi,
                        masks[cls_name],
                    )
                    control_metrics_list = []
                    for cid in control_latents:
                        cm = _intervention_metrics(
                            baseline_pred,
                            pred_by_latent[cid],
                            delta_psi,
                            delta_psi,
                            masks[cls_name],
                        )
                        control_metrics_list.append(cm)
                    by_metric = _metric_lists(control_metrics_list)
                    row = {
                        "display_seed": display_seed,
                        "support_coordinate": support_coordinate,
                        "class": cls_name,
                        "s": float(s),
                        **metrics_row,
                        **_control_stats_intervention(by_metric["M1"], "control_M1"),
                        **_control_stats_intervention(by_metric["M2"], "control_M2"),
                        **_control_stats_intervention(by_metric["M3"], "control_M3"),
                        "M1_z": _z_score_intervention(metrics_row["M1"], by_metric["M1"]),
                        "M2_z": _z_score_intervention(metrics_row["M2"], by_metric["M2"]),
                        "M3_z": _z_score_intervention(metrics_row["M3"], by_metric["M3"]),
                    }
                    rows.append(row)
                    for ci, (cid, cm) in enumerate(zip(control_latents, control_metrics_list, strict=True)):
                        control_rows.append(
                            {
                                "display_seed": display_seed,
                                "support_coordinate": support_coordinate,
                                "class": cls_name,
                                "s": float(s),
                                "control_id": ci,
                                "control_latent": cid,
                                "M1": cm["M1"],
                                "M2": cm["M2"],
                                "M3": cm["M3"],
                            }
                        )

            out = {
                "display_seed": display_seed,
                "support_coordinate": support_coordinate,
                "bright_threshold": bright_threshold,
                "control_latents": control_latents,
                "density_excluded_count": int(len(density_excluded)),
                "baseline_prediction_stats": _summarize_prediction("noop_sae_roundtrip", baseline_pred, masks),
                "rows": rows,
                "control_rows": control_rows,
            }
            write_json(sdir / "dose.json", out)
            write_json(seed_dir / "dose.json", out)
            return out

        dose = run_or_load_step(f"seed{display_seed}_dose", _dose, manifest, out_dir)
        if dose is None:
            raise SystemExit(f"Seed {display_seed} dose step failed.")

        if display_seed == 1:
            criterion = criterion_seed1_reproduction(
                dose["rows"],
                skip_bright=skip_bright_criterions,
                bright_threshold=bright_threshold,
            )
            write_json(seed_dir / "seed1_reproduction_criterion.json", criterion)
            write_json(out_dir / "seed1_reproduction_criterion.json", criterion)
            if not criterion["passed"]:
                write_json(seed_dir / "CRITERION_FAILED.json", criterion)
                (seed_dir / "CRITERION_FAILED.txt").write_text(json.dumps(criterion, indent=2, default=_json_default) + "\n")
                (out_dir / "CRITERION_FAILED.txt").write_text(json.dumps(criterion, indent=2, default=_json_default) + "\n")
                raise SystemExit(f"Seed 1 reproduction criterion failed; see {seed_dir / 'CRITERION_FAILED.txt'}")

        def _verdict(sdir: Path) -> dict[str, Any]:
            class_verdicts: dict[str, dict[str, Any]] = {}
            for cls_name in CLASSES:
                cls_rows = sorted(
                    [row for row in dose["rows"] if str(row["class"]) == cls_name],
                    key=lambda row: float(row["s"]),
                )
                m1_values = [float(row["M1"]) for row in cls_rows]
                verdict = monotonicity_verdict([float(row["s"]) for row in cls_rows], m1_values)
                verdict["any_s_effect_z_pass"] = bool(
                    any(np.isfinite(float(row["M1_z"])) and abs(float(row["M1_z"])) >= 2.0 for row in cls_rows)
                )
                verdict["s_values"] = [float(row["s"]) for row in cls_rows]
                verdict["M1_values"] = m1_values
                class_verdicts[cls_name] = verdict
            out = {
                "display_seed": display_seed,
                "support_coordinate": support_coordinate,
                "classes": class_verdicts,
                "replicates_uncertainty_head_monotonicity": seed_replicates_uncertainty_head_monotonicity(class_verdicts),
            }
            write_json(sdir / "verdict.json", out)
            write_json(seed_dir / "verdict.json", out)
            return out

        verdict = run_or_load_step(f"seed{display_seed}_verdict", _verdict, manifest, out_dir)
        if verdict is None:
            raise SystemExit(f"Seed {display_seed} verdict step failed.")

    def _summary(sdir: Path) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        verdicts: dict[int, dict[str, Any]] = {}
        for entry in seed_entries:
            display_seed = int(entry["display_seed"])
            dose = manifest.data.get("payloads", {}).get(f"seed{display_seed}_dose")
            verdict = manifest.data.get("payloads", {}).get(f"seed{display_seed}_verdict")
            if not dose or not verdict:
                continue
            verdicts[display_seed] = verdict
            by_class = verdict["classes"]
            for row in dose["rows"]:
                cls_name = str(row["class"])
                out_row = dict(row)
                out_row["monotonicity_spearman"] = by_class[cls_name]["monotonicity_spearman"]
                out_row["monotone"] = by_class[cls_name]["monotone"]
                rows.append(out_row)
        csv_path = out_dir / "crossseed_uncertainty_head_dose_summary.csv"
        md_path = out_dir / "crossseed_uncertainty_head_dose_report.md"
        write_summary_csv(csv_path, rows)
        write_markdown_report(md_path, verdicts, bright_threshold)
        out = {"rows": len(rows), "summary_csv": str(csv_path), "report_md": str(md_path)}
        write_threshold_metadata_csv(out_dir / "crossseed_uncertainty_head_dose_thresholds.csv", bright_threshold, class_counts)
        write_json(
            out_dir / "metadata.json",
            {
                "bright_threshold": bright_threshold,
                "classes": classes,
                "class_counts": class_counts,
                "skipped_bright_class_criterions": skip_bright_criterions,
            },
        )
        write_json(sdir / "summary.json", out)
        return out

    summary = run_or_load_step("summary", _summary, manifest, out_dir)
    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest._flush()
    print(json.dumps(summary, indent=2, default=_json_default), flush=True)


if __name__ == "__main__":
    main()
