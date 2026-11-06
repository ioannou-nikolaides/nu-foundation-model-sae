#!/usr/bin/env python
"""Uncertainty-head study for the frozen PolarBERT direction model (Sec. 4.3, Appendix C.5).

Builds fault-tolerant caches and trains two scalar regressors (the linear
U_lin and the MLP U_MLP) for the frozen direction head's per-event angular
error:

    y = log(delta_psi_deg + 1)

Further steps compute the selection and readout-span checks, the removal,
writing and dose-response interventions through SAE latents (M1 = mean shift in
predicted log error), and the verdict. All steps run under the same
fault-tolerant step harness.

Inputs: a YAML config (see configs/uncertainty_head.yaml) and an output
directory. Outputs: per-step directories with CSV/JSON summaries, checkpoints
and a manifest.json status file.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------------------
# Fault-tolerant step harness + manifest
# ---------------------------------------------------------------------------

class Manifest:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, Any] = {"steps": {}, "sanity": {}, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        self._flush()

    def _flush(self) -> None:
        # Best-effort only: when many processes share one out_dir/manifest.json,
        # independent Manifest instances race on the same ".tmp" path.
        # manifest.json is a human-readable status file that no code path
        # reads back, so a lost or garbled update must not abort already
        # completed work; swallow and log instead of raising.
        self.data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            tmp = self.path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(self.data, indent=2, default=str))
            tmp.replace(self.path)
        except OSError as exc:  # noqa: BLE001
            print(f"[manifest] non-fatal flush race on {self.path}: {exc}", flush=True)

    def set_step(self, name: str, status: str, **info: Any) -> None:
        self.data["steps"][name] = {"status": status, **info}
        self._flush()

    def set_sanity(self, name: str, **info: Any) -> None:
        self.data["sanity"][name] = info
        self._flush()


def run_step(name: str, fn: Callable[[], Any], manifest: Manifest, out_dir: Path) -> Any:
    """Run one step guarded: log start, catch any exception, write a partial
    marker, update the manifest, and return None on failure so the run continues."""
    sdir = out_dir / name
    sdir.mkdir(parents=True, exist_ok=True)
    print(f"\n{'='*70}\n[step] {name} START\n{'='*70}", flush=True)
    t0 = time.time()
    try:
        result = fn(sdir)
        dt = time.time() - t0
        manifest.set_step(name, "done", seconds=round(dt, 1))
        print(f"[step] {name} DONE in {dt:.1f}s", flush=True)
        return result
    except Exception as exc:  # noqa: BLE001 -- long run must never abort
        dt = time.time() - t0
        tb = traceback.format_exc()
        (sdir / "FAILED.txt").write_text(tb)
        manifest.set_step(name, "failed", seconds=round(dt, 1), error=str(exc))
        print(f"[step] {name} FAILED in {dt:.1f}s: {exc}\n{tb}", flush=True)
        return None


def _safe_savez(path: Path, **arrays: Any) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(path)


# ---------------------------------------------------------------------------
# Small local utilities
# ---------------------------------------------------------------------------

def _json_write(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str))


def _truth_from_directions(directions: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = directions.cpu().numpy() if hasattr(directions, "cpu") else np.asarray(directions)
    az = d[:, 0].astype(np.float64)
    zen = d[:, 1].astype(np.float64)
    truth = np.stack(
        [np.sin(zen) * np.cos(az), np.sin(zen) * np.sin(az), np.cos(zen)],
        axis=1,
    ).astype(np.float32)
    return truth, np.cos(zen).astype(np.float32), az.astype(np.float32)


def _metrics_with_direction(aux: dict[str, np.ndarray], delta_psi: np.ndarray, cos_zenith: np.ndarray, azimuth: np.ndarray) -> dict[str, np.ndarray]:
    metrics = {k: np.asarray(v) for k, v in aux.items()}
    metrics["delta_psi"] = np.asarray(delta_psi, dtype=np.float32)
    metrics["cos_zenith"] = np.asarray(cos_zenith, dtype=np.float32)
    metrics["abs_cos_zenith"] = np.abs(metrics["cos_zenith"]).astype(np.float32)
    metrics["azimuth"] = np.asarray(azimuth, dtype=np.float32)
    metrics["zenith"] = np.arccos(np.clip(metrics["cos_zenith"], -1.0, 1.0)).astype(np.float32)
    return metrics


def _object_array_dict(d: dict[str, np.ndarray]) -> np.ndarray:
    return np.array(d, dtype=object)


def _binary_error_contrast(delta_dev: np.ndarray, delta_eval: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p75 = float(np.percentile(delta_dev, 75))
    p25 = float(np.percentile(delta_dev, 25))
    pos_dev = delta_dev > p75
    neg_dev = delta_dev < p25
    pos_eval = delta_eval > p75
    neg_eval = delta_eval < p25
    return p75, p25, pos_dev, neg_dev, pos_eval, neg_eval


def _auroc_for_error_contrast(scores: np.ndarray, delta_dev: np.ndarray, delta_eval: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    _p75, _p25, _pos_dev, _neg_dev, pos_eval, neg_eval = _binary_error_contrast(delta_dev, delta_eval)
    binary_eval = pos_eval | neg_eval
    y_eval = pos_eval[binary_eval].astype(int)
    return float(roc_auc_score(y_eval, scores[binary_eval]))


def _predict_mlp(model: Any, x: np.ndarray, device: Any, batch_size: int) -> np.ndarray:
    import torch

    model.eval()
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x.shape[0], batch_size):
            xb = torch.tensor(x[start:start + batch_size], dtype=torch.float32, device=device)
            parts.append(model(xb).reshape(-1).detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts)


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(-1)
    return v / (np.linalg.norm(v) + 1e-12)


def _sample_indices(n_total: int, n_sample: int, seed: int) -> np.ndarray:
    n = min(int(n_sample), int(n_total))
    return np.sort(np.random.default_rng(seed).choice(n_total, size=n, replace=False))


def _top1_from_rows(J: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _U, S, Vt = np.linalg.svd(J.astype(np.float64), full_matrices=False)
    denom = float(np.sum(S ** 2))
    spectrum = (S ** 2) / denom if denom > 0 else np.zeros_like(S)
    return _unit(Vt[0]), S, spectrum


def _summarize_array(x: np.ndarray, prefix: str = "") -> dict[str, float]:
    arr = np.asarray(x, dtype=np.float64)
    return {
        f"{prefix}mean": float(np.mean(arr)),
        f"{prefix}std": float(np.std(arr)),
        f"{prefix}p10": float(np.percentile(arr, 10)),
        f"{prefix}median": float(np.median(arr)),
        f"{prefix}p90": float(np.percentile(arr, 90)),
    }


def _fig_selection_dev_vs_test(path: Path, spectrum: np.ndarray, captured: np.ndarray):
    return None

def _fig_readout_span_bars(path: Path, rows: list[dict[str, Any]]):
    return None

def _write_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _append_csv_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    fieldnames = list(rows[0].keys())
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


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
    from nu_foundation_model_sae.concept_validation.response_profile import _spearman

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
    base_rho = _spearman(baseline_pred[m], delta_eval[m])
    int_rho = _spearman(intervened_pred[m], delta_eval[m])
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


def _intervention_pass(
    m1: float,
    z: float,
    sign: str | None,
    m1_abs_threshold: float,
    z_threshold: float,
    extra_ok: bool = True,
) -> dict[str, Any]:
    effect_ok = bool(np.isfinite(m1) and abs(float(m1)) >= m1_abs_threshold)
    z_ok = _intervention_z_ok(z, sign, z_threshold)
    if sign == "positive":
        sign_ok = bool(np.isfinite(m1) and float(m1) > 0)
    elif sign == "negative":
        sign_ok = bool(np.isfinite(m1) and float(m1) < 0)
    else:
        sign_ok = True
    passed = bool(effect_ok and z_ok and sign_ok and extra_ok)
    return {
        "pass": passed,
        "effect_ok": effect_ok,
        "z_ok": z_ok,
        "sign_ok": sign_ok,
        "extra_ok": bool(extra_ok),
    }


def _intervention_z_ok(z: float, sign: str | None, z_threshold: float) -> bool:
    """Apply the control-normalized criterion in the predicted direction."""
    if not np.isfinite(z):
        return False
    if sign == "positive":
        return bool(float(z) >= z_threshold)
    if sign == "negative":
        return bool(float(z) <= -z_threshold)
    return bool(abs(float(z)) >= z_threshold)


def _make_u_mlp_patch_hook(
    sae: Any,
    mu: Any,
    sigma: Any,
    ops: list[tuple[int, str, float]],
    device: Any,
    captured_cls: list[Any],
) -> Any:
    import torch

    mu_d = mu.to(device)
    sigma_d = sigma.to(device)

    def hook(module: Any, inp: Any, out: torch.Tensor) -> torch.Tensor:
        cls = out[:, 0, :]
        z = sae.encode((cls - mu_d) / sigma_d)
        z = z.clone()
        for latent_id, mode, value in ops:
            if mode == "zero":
                z[:, int(latent_id)] = 0.0
            elif mode == "set":
                z[:, int(latent_id)] = float(value)
            elif mode == "scale":
                z[:, int(latent_id)] = z[:, int(latent_id)] * float(value)
            else:
                raise ValueError(f"Unsupported patch mode: {mode!r}")
        recon = sae.decoder(z) + sae.pre_bias
        new_cls = recon * sigma_d + mu_d
        captured_cls.append(new_cls.detach().cpu())
        patched = out.clone()
        patched[:, 0, :] = new_cls
        return patched

    return hook


def _patch_and_read_u_mlp(
    backbone: Any,
    u_mlp: Any,
    sae: Any,
    layer: int,
    mu: Any,
    sigma: Any,
    fid_x: Any,
    fid_l: Any,
    ops: list[tuple[int, str, float]],
    device: Any,
    batch_size: int,
) -> np.ndarray:
    """Write or remove SAE latents at the validated residual hook site, then read the uncertainty MLP.

    This mirrors ``concept_validation.interventions._make_patch_hook`` /
    ``patch_latents`` through encode -> modify z -> decode -> write back, but
    captures the modified CLS residual and evaluates the uncertainty MLP
    directly instead of forwarding a direction head.
    """
    import torch

    block = backbone.transformer_blocks[layer - 1]
    captured: list[torch.Tensor] = []
    hook_fn = _make_u_mlp_patch_hook(sae, mu, sigma, ops, device, captured)
    handle = block.register_forward_hook(hook_fn)
    try:
        with torch.no_grad():
            for start in range(0, fid_x.shape[0], batch_size):
                before = len(captured)
                xb = fid_x[start:start + batch_size].to(device)
                lb = fid_l[start:start + batch_size].to(device)
                _ = backbone((xb, lb))
                if len(captured) != before + 1:
                    raise RuntimeError("uncertainty MLP patch hook did not capture exactly one CLS batch")
    finally:
        handle.remove()

    cls = torch.cat(captured, dim=0).float()
    mu_cpu = mu.detach().cpu() if hasattr(mu, "detach") else torch.tensor(mu, dtype=torch.float32)
    sigma_cpu = sigma.detach().cpu() if hasattr(sigma, "detach") else torch.tensor(sigma, dtype=torch.float32)
    h_norm = ((cls - mu_cpu) / sigma_cpu).numpy().astype(np.float32)
    return _predict_mlp(u_mlp, h_norm, device, batch_size)


def _collect_fidelity_aux_metrics_intervention(fid_x: Any, fid_l: Any) -> dict[str, np.ndarray]:
    from nu_foundation_model_sae.data import batch_auxiliary_metrics

    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], 512):
        xb = fid_x[start:start + 512].cpu().numpy()
        lb = fid_l[start:start + 512].cpu().numpy()
        for key, value in batch_auxiliary_metrics(xb, lb, y=None).items():
            parts.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


def _collect_fid_latents_intervention(
    backbone: Any,
    fid_x: Any,
    fid_l: Any,
    sae: Any,
    mu: Any,
    sigma: Any,
    layer: int,
    device: Any,
    batch_size: int,
) -> np.ndarray:
    import torch

    from experiments.atlas.validate_readouts import encode_sae
    from nu_foundation_model_sae.data import ActivationCache

    acts: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start:start + batch_size].to(device)
            lb = fid_l[start:start + batch_size].to(device)
            with ActivationCache(backbone) as cache:
                _ = backbone((xb, lb))
                cls_stack = cache.residual_stack(token_idx=0).cpu()
            acts.append(cls_stack[layer])
    return encode_sae(sae, torch.cat(acts, dim=0).float(), mu, sigma, device, batch_size)


def _resolve_donor_level_intervention(z_dev: np.ndarray, metrics_dev: dict[str, np.ndarray], cuts: dict[str, Any], latent: int) -> dict[str, Any]:
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts

    mask = mask_from_cuts(metrics_dev, cuts)
    vals = z_dev[mask, int(latent)]
    nonzero = vals[vals > 0]
    if nonzero.size == 0:
        return {"value": 0.0, "defined": False, "n_nonzero": 0}
    return {"value": float(np.median(nonzero)), "defined": True, "n_nonzero": int(nonzero.size)}


def _load_response_scores_intervention(path: Path) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            latent = int(row.get("latent", row.get("latent_id", "")))
            out[latent] = {
                "latent": latent,
                "ams": float(row.get("ams", row.get("aux_monotonic_score", "nan"))),
                "chms": float(row.get("chms", row.get("charge_monotonic_score", "nan"))),
            }
            for name in ("firing_rate", "firing"):
                if row.get(name) not in (None, ""):
                    out[latent]["profile_firing_rate"] = float(row[name])
                    break
    return out


def _load_profile_firing_intervention(profile_dir: Path, variable: str) -> dict[int, float]:
    path = profile_dir / "per_bin_stats.csv"
    if not path.exists():
        return {}
    weighted: dict[int, float] = {}
    counts: dict[int, int] = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row.get("variable") != variable:
                continue
            latent = int(row["latent"])
            n_events = int(float(row["n_events"]))
            weighted[latent] = weighted.get(latent, 0.0) + n_events * float(row["firing_rate"])
            counts[latent] = counts.get(latent, 0) + n_events
    return {latent: weighted[latent] / counts[latent] for latent in weighted if counts[latent] > 0}


def _resolve_intervention_families(cfg: dict[str, Any]) -> dict[str, list[int]]:
    s3 = cfg.get("intervention", {})
    fam_cfg = s3.get("families", {})
    families = {
        "clean_pair": [int(x) for x in fam_cfg.get("clean_pair", [640, 1006])],
        "clean_core": [int(x) for x in fam_cfg.get("clean_core", [174, 418, 640, 751, 761])],
        "clean_family": [int(x) for x in fam_cfg.get("clean_family", [])],
        "aux_family": [int(x) for x in fam_cfg.get("aux_family", [])],
    }
    if families["clean_family"] and families["aux_family"]:
        return {k: sorted(v) for k, v in families.items()}

    response_path = Path(str(s3.get("response_scores", ""))).expanduser()
    if not response_path.exists():
        missing = [name for name in ("clean_family", "aux_family") if not families[name]]
        raise RuntimeError(
            "Interventions require full family id lists for "
            f"{missing}. Populate intervention.families in the YAML or make "
            f"response_scores available at {response_path}."
        )
    scores = _load_response_scores_intervention(response_path)
    family_def = s3.get("family_definitions", {})
    clean_thr = float(family_def.get("clean_ams_max", -0.85))
    aux_thr = float(family_def.get("aux_ams_min", 0.85))
    chms_thr = float(family_def.get("charge_tracking_chms_min", 0.85))
    explicit_excluded = {int(x) for x in family_def.get("explicit_excluded_latents", [973])}
    excluded = {
        latent
        for latent, row in scores.items()
        if latent in explicit_excluded or (float(row["chms"]) >= chms_thr and float(row["ams"]) > clean_thr)
    }
    if not families["clean_family"]:
        raw_clean = sorted(latent for latent, row in scores.items() if float(row["ams"]) <= clean_thr)
        families["clean_family"] = [latent for latent in raw_clean if latent not in excluded]
    if not families["aux_family"]:
        families["aux_family"] = sorted(latent for latent, row in scores.items() if float(row["ams"]) >= aux_thr)
    if not fam_cfg.get("clean_core"):
        profile_firing = {
            latent: row["profile_firing_rate"]
            for latent, row in scores.items()
            if "profile_firing_rate" in row
        }
        if not profile_firing:
            profile_firing = _load_profile_firing_intervention(
                response_path.parent,
                str(family_def.get("profile_firing_variable", "f_aux")),
            )
        min_fr = float(family_def.get("clean_core_min_firing_rate", 0.05))
        families["clean_core"] = [
            latent for latent in families["clean_family"]
            if float(profile_firing.get(latent, float("nan"))) >= min_fr
        ]
    return {k: sorted(v) for k, v in families.items()}


def _fig_intervention_heatmap(path: Path, rows: list[dict[str, Any]]):
    return None

def _fig_973_dose(path: Path, dose_rows: list[dict[str, Any]]):
    return None

def _fmt_step4(value: Any, ndigits: int = 4) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(x):
        return str(x)
    return f"{x:.{ndigits}g}"


def _step4_pass(verdicts: dict[str, Any], name: str) -> bool:
    return bool(verdicts.get(name, {}).get("pass", False))


def _build_step4_verdict(C: dict[str, Any]) -> dict[str, Any]:
    missing = [name for name in ("training", "readout_span", "intervention") if C.get(name) is None]
    if missing:
        return {
            "status": "skipped",
            "reason": f"missing upstream step result(s): {', '.join(missing)}",
        }

    training = C["training"]
    readout_span = C["readout_span"]
    intervention = C["intervention"]
    verdicts = intervention.get("verdicts")
    if not isinstance(verdicts, dict):
        return {
            "status": "skipped",
            "reason": "missing C['intervention']['verdicts']; cannot apply the verdict decision tree",
        }

    for name in ("zero_640", "zero_195"):
        if name not in verdicts:
            return {
                "status": "skipped",
                "reason": f"missing required removal verdict {name!r}; cannot apply the verdict decision tree",
            }

    family_names = ("zero_clean_pair", "zero_clean_family", "zero_aux_family", "zero_clean_core")
    writing_names = (
        "E1_aux_to_clean_640",
        "E1_aux_to_clean_640_zero195",
        "E2_clean_to_aux_195",
        "E2_clean_to_aux_195_zero640_1006",
    )
    dose_names = ("dose_973_clean_bright", "dose_973_clean_dim")

    singles_pass = _step4_pass(verdicts, "zero_640") or _step4_pass(verdicts, "zero_195")
    family_passes = {name: _step4_pass(verdicts, name) for name in family_names if name in verdicts}
    families_pass = any(family_passes.values())
    if singles_pass:
        branch = "H1"
        branch_label = "full head-relative causality: the direction-inert read-outs are causal for the consumer that needs them"
        branch_reason = "zero_640 or zero_195 removal passed"
    elif families_pass:
        branch = "H1f"
        branch_label = "distributed code: head-relative causality holds at family granularity"
        branch_reason = "single removals failed, but at least one family removal passed"
    else:
        branch = "H2"
        branch_label = "even the consuming head bypasses the sparse coordinates; read-out/mechanism split is head-independent at this site"
        branch_reason = "single and family removals failed"

    writing_passes = {name: _step4_pass(verdicts, name) for name in writing_names if name in verdicts}
    dose_passes = {name: _step4_pass(verdicts, name) for name in dose_names if name in verdicts}
    writing_passed = sorted(name for name, passed in writing_passes.items() if passed)
    deviations: list[str] = []
    if not singles_pass and writing_passed:
        deviations.append(
            "single-removal branch condition failed, but writing verdict(s) passed: "
            + ", ".join(writing_passed)
        )
    if branch == "H2" and writing_passed:
        deviations.append(
            "primary removals chose H2, while writing verdict(s) support causal transfer: "
            + ", ".join(writing_passed)
        )
    # A branch in (H1, H1f) with all writings failing is deliberately not
    # flagged as a deviation. Writing donor values is a strictly harder bar
    # than removal, and non-confirmation is not contradiction: for a
    # distributed-code (H1f) result, single-latent donor writes are expected
    # to underperform a family-level removal.
    mixed_signal = bool(deviations)

    zero_640 = verdicts["zero_640"]
    zero_195 = verdicts["zero_195"]
    readout_span_summary = readout_span["readout_span"]
    evidence = (
        "uncertainty MLP concept_test AUROC="
        f"{_fmt_step4(training['u_mlp']['concept_test_auroc'])} vs B1="
        f"{_fmt_step4(training['context']['B1_cls_256d_test_auroc_reproduced'])}; "
        "readout_span uncertainty MLP top1 R2="
        f"{_fmt_step4(readout_span_summary['u_mlp_top1_named_span_R2'])}, "
        "U-lin R2="
        f"{_fmt_step4(readout_span_summary['u_lin_named_span_R2'])}, "
        "named directions="
        f"{readout_span_summary['n_named_directions']}; "
        "Intervention thresholds M1_abs>="
        f"{_fmt_step4(intervention['thresholds']['m1_abs_threshold'])}, z>="
        f"{_fmt_step4(intervention['thresholds']['z_threshold'])}; "
        "zero_640 pass="
        f"{zero_640['pass']} (M1={_fmt_step4(zero_640['M1'])}, z={_fmt_step4(zero_640['M1_z'])}), "
        "zero_195 pass="
        f"{zero_195['pass']} (M1={_fmt_step4(zero_195['M1'])}, z={_fmt_step4(zero_195['M1_z'])}), "
        "family passes="
        f"{family_passes}, writing passes={writing_passes}, dose passes={dose_passes}; "
        f"branch={branch} because {branch_reason}."
    )

    return {
        "status": "done",
        "branch": branch,
        "branch_label": branch_label,
        "branch_reason": branch_reason,
        "singles_pass": singles_pass,
        "families_pass": families_pass,
        "single_removal_passes": {
            "zero_640": _step4_pass(verdicts, "zero_640"),
            "zero_195": _step4_pass(verdicts, "zero_195"),
        },
        "family_removal_passes": family_passes,
        "writings": writing_passes,
        "dose_response": dose_passes,
        "readout_span": readout_span_summary,
        "mixed_signal": mixed_signal,
        "deviation_note": " ".join(deviations) if deviations else "",
        "evidence": evidence,
    }


# ---------------------------------------------------------------------------
# Caches (computed once, checkpointed)
# ---------------------------------------------------------------------------

def build_caches(cfg: dict[str, Any], out_dir: Path, manifest: Manifest) -> dict[str, Any]:
    """Compute and checkpoint every expensive input once. Each sub-block is guarded
    so a partial cache still lets later steps run on whatever is available."""
    import torch

    from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device
    from experiments.functionally_trained_dictionaries.train_dictionary import head_from_cls
    from nu_foundation_model_sae.cache import collect_or_load_split
    from nu_foundation_model_sae.fidelity import angular_error_deg, build_directional_head
    from nu_foundation_model_sae.io import load_polarbert_model
    from nu_foundation_model_sae.splits import SPLITS

    device = resolve_device(cfg.get("device", "auto"))
    layer = int(cfg["layer"])
    data_dir = Path(cfg["paths"]["data_dir"])
    cache_root = Path(cfg["paths"]["cache_root"])
    seed = int(cfg.get("random_seed", 123))
    batch_size = int(cfg["data_batch_size"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    cdir = out_dir / "caches"
    cdir.mkdir(parents=True, exist_ok=True)
    C: dict[str, Any] = {
        "device": device,
        "layer": layer,
        "cdir": cdir,
        "splits": {},
        "checkpoints": {},
    }

    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = False
    backbone.eval()
    head.eval()
    C["head"] = head
    C["backbone"] = backbone

    sae, mu, sigma, sae_ckpt = load_sae(Path(cfg["paths"]["activation_sae"]), device)
    for p in sae.parameters():
        p.requires_grad = False
    C["sae"], C["mu"], C["sigma"], C["sae_ckpt"] = sae, mu, sigma, sae_ckpt
    encode_sae_splits = set(cfg.get("cache", {}).get("encode_sae_splits", ["concept_dev", "concept_test", "causal_test"]))

    def collect(split: str) -> dict[str, Any]:
        acts, directions, charges, lengths, aux, meta = collect_or_load_split(
            model=backbone,
            data_dir=data_dir,
            split_name=split,
            layers=[layer],
            batch_size=batch_size,
            device=device,
            output_root=cache_root,
            use_cache=True,
            random_seed=seed,
        )
        return {
            "h_raw": acts[layer].float(),
            "directions": directions,
            "charges": charges,
            "lengths": lengths,
            "aux": aux,
            "meta": meta,
        }

    def head_pred(h_raw_t: torch.Tensor) -> np.ndarray:
        outs: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, h_raw_t.shape[0], batch_size):
                out = head_from_cls(head, h_raw_t[start:start + batch_size].to(device))
                outs.append(out.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(outs)

    def _guard(label: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"[cache] {label} FAILED (continuing): {exc}\n{traceback.format_exc()}", flush=True)
            manifest.data.setdefault("cache_failures", {})[label] = str(exc)
            manifest._flush()

    for split in SPLITS:
        def _split_cache(split_name: str = split) -> None:
            print(f"[cache] preparing split {split_name}", flush=True)
            raw = collect(split_name)
            h_raw = raw["h_raw"]
            h_norm = ((h_raw - mu.detach().cpu()) / sigma.detach().cpu()).numpy().astype(np.float32)
            truth, cos_zenith, azimuth = _truth_from_directions(raw["directions"])
            pred = head_pred(h_raw)
            delta_psi = angular_error_deg(torch.tensor(pred), torch.tensor(truth)).cpu().numpy().astype(np.float32)
            y = np.log(delta_psi.astype(np.float64) + float(cfg.get("target", {}).get("log_offset_deg", 1.0))).astype(np.float32)
            metrics = _metrics_with_direction(raw["aux"], delta_psi, cos_zenith, azimuth)
            split_data: dict[str, Any] = {
                "h_norm": h_norm,
                "cls_raw": h_raw.cpu().numpy().astype(np.float32),
                "delta_psi": delta_psi,
                "y": y,
                "truth": truth,
                "pred": pred,
                "cos_zenith": cos_zenith,
                "azimuth": azimuth,
                "metrics": metrics,
                "meta": raw["meta"],
            }
            savez_payload: dict[str, Any] = {
                "h_norm": h_norm,
                "cls_raw": split_data["cls_raw"],
                "delta_psi": delta_psi,
                "y": y,
                "truth": truth,
                "pred": pred,
                "cos_zenith": cos_zenith,
                "azimuth": azimuth,
                "metrics": _object_array_dict(metrics),
            }
            if split_name in encode_sae_splits:
                z = encode_sae(sae, h_raw.cpu(), mu, sigma, device, batch_size)
                split_data["z"] = z
                savez_payload["z"] = z
            C["splits"][split_name] = split_data
            _safe_savez(cdir / f"{split_name}.npz", **savez_payload)
            print(
                f"[cache] {split_name}: n={delta_psi.size} mean_delta_psi={float(np.mean(delta_psi)):.3f} "
                f"z={'yes' if 'z' in split_data else 'no'}",
                flush=True,
            )

        _guard(split, _split_cache)

    manifest.data["cached_splits"] = sorted(C["splits"])
    manifest.data["cache_npz_dir"] = str(cdir)
    manifest.data["activation_sae_hidden_dim"] = int(sae_ckpt.get("hidden_dim", -1)) if isinstance(sae_ckpt, dict) else None
    manifest._flush()
    return C


# ---------------------------------------------------------------------------
# Consistency checks (logged, non-fatal)
# ---------------------------------------------------------------------------

def sanity_checks(cfg: dict[str, Any], C: dict[str, Any], manifest: Manifest) -> None:
    from experiments.uncertainty_head.compare_error_readouts import (
        BASELINE_TOLERANCE_DEG,
        PUBLISHED_640_TOLERANCE,
        PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG,
        logistic_auroc,
    )

    def _guard(label: str, fn) -> None:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001
            print(f"[sanity] {label} FAILED (continuing): {exc}\n{traceback.format_exc()}", flush=True)
            manifest.set_sanity(label, error=str(exc), ok=False)

    def _delta_psi_baseline() -> None:
        delta = C["splits"]["causal_test"]["delta_psi"]
        observed = float(np.mean(delta))
        ok = bool(abs(observed - PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG) <= BASELINE_TOLERANCE_DEG)
        manifest.set_sanity(
            "delta_psi_cache_correctness",
            observed_mean_deg=observed,
            published_mean_deg=PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG,
            tolerance_deg=BASELINE_TOLERANCE_DEG,
            ok=ok,
        )
        print(f"[sanity] causal_test delta_psi mean={observed:.3f} paper={PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG:.3f} ok={ok}", flush=True)

    def _b1_reproduction() -> None:
        dev = C["splits"]["concept_dev"]
        test = C["splits"]["concept_test"]
        p75, p25, pos_dev, neg_dev, pos_test, neg_test = _binary_error_contrast(dev["delta_psi"], test["delta_psi"])
        binary_dev = pos_dev | neg_dev
        binary_test = pos_test | neg_test
        y_dev = pos_dev[binary_dev].astype(int)
        y_test = pos_test[binary_test].astype(int)
        b1 = logistic_auroc(dev["cls_raw"][binary_dev], y_dev, test["cls_raw"][binary_test], y_test, seed=int(cfg.get("random_seed", 123)))
        published = float(cfg.get("sanity", {}).get("b1_test_auroc", 0.925))
        ok = bool(abs(float(b1["test_auroc"]) - published) <= PUBLISHED_640_TOLERANCE)
        manifest.set_sanity(
            "reproduce_B1_cls_256d",
            p75_delta_psi=p75,
            p25_delta_psi=p25,
            published_test_auroc=published,
            tolerance=PUBLISHED_640_TOLERANCE,
            ok=ok,
            **b1,
        )
        print(f"[sanity] B1 cls AUROC test={b1['test_auroc']:.4f} paper={published:.3f} ok={ok}", flush=True)

    def _frozen_review() -> None:
        backbone_req = sum(int(p.requires_grad) for p in C["backbone"].parameters())
        head_req = sum(int(p.requires_grad) for p in C["head"].parameters())
        ok = bool(backbone_req == 0 and head_req == 0)
        manifest.set_sanity(
            "frozen_parameter_review",
            backbone_params_requiring_grad=backbone_req,
            head_params_requiring_grad=head_req,
            ok=ok,
        )
        print(f"[sanity] frozen review backbone={backbone_req} head={head_req} ok={ok}", flush=True)

    _guard("delta_psi_cache_correctness", _delta_psi_baseline)
    _guard("reproduce_B1_cls_256d", _b1_reproduction)
    _guard("frozen_parameter_review", _frozen_review)


# ---------------------------------------------------------------------------
# Uncertainty-head training + held-out evaluation
# ---------------------------------------------------------------------------

def training_train(C: dict[str, Any], cfg: dict[str, Any], manifest: Manifest) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        import torch
        from sklearn.linear_model import Ridge

        from experiments.uncertainty_head.compare_error_readouts import logistic_auroc
        from experiments.event_selection.evaluate_selection import (
            EFFICIENCY_GRID,
            HEADLINE_EFFICIENCIES,
            PUBLISHED_PROBE_AUROCS,
            bootstrap_median_ci,
            fit_probe,
            plot_metric_vs_efficiency,
            random_band,
            score_probe,
            sweep_curve,
            unified_cut_score,
        )
        from nu_foundation_model_sae.concept_validation.reports import write_csv
        from nu_foundation_model_sae.concept_validation.response_profile import _spearman

        required = ["sae_train", "sae_reconstruction_val", "concept_dev", "concept_test", "causal_test"]
        missing = [s for s in required if s not in C["splits"]]
        if missing:
            raise RuntimeError(f"missing required split caches: {missing}")
        if "z" not in C["splits"]["concept_dev"] or "z" not in C["splits"]["causal_test"]:
            raise RuntimeError("Uncertainty-head training requires SAE codes for concept_dev and causal_test")

        seed = int(cfg.get("random_seed", 123))
        np.random.seed(seed)
        torch.manual_seed(seed)
        device = C["device"]
        train = C["splits"]["sae_train"]
        val = C["splits"]["sae_reconstruction_val"]
        dev = C["splits"]["concept_dev"]
        test = C["splits"]["concept_test"]
        causal = C["splits"]["causal_test"]

        print("[training] fitting U-lin ridge grid", flush=True)
        ridge_rows: list[dict[str, Any]] = []
        best_alpha = None
        best_val_spearman = -float("inf")
        for alpha in [float(a) for a in cfg["ridge"]["alphas"]]:
            model = Ridge(alpha=alpha)
            model.fit(train["h_norm"], train["y"])
            pred_val = model.predict(val["h_norm"]).astype(np.float32)
            rho = _spearman(pred_val, val["delta_psi"])
            ridge_rows.append({"alpha": alpha, "val_spearman": rho})
            if np.isfinite(rho) and rho > best_val_spearman:
                best_val_spearman = float(rho)
                best_alpha = alpha
        if best_alpha is None:
            raise RuntimeError("U-lin ridge grid produced no finite validation Spearman")
        u_lin = Ridge(alpha=best_alpha)
        u_lin.fit(train["h_norm"], train["y"])
        pred_val_lin = u_lin.predict(val["h_norm"]).astype(np.float32)
        pred_test_lin = u_lin.predict(test["h_norm"]).astype(np.float32)
        pred_dev_lin = u_lin.predict(dev["h_norm"]).astype(np.float32)
        pred_causal_lin = u_lin.predict(causal["h_norm"]).astype(np.float32)
        write_csv(sdir / "u_lin_alpha_grid.csv", ridge_rows)
        lin_ckpt = sdir / "u_lin_ridge.npz"
        _safe_savez(
            lin_ckpt,
            coef_=u_lin.coef_.astype(np.float32),
            intercept_=np.asarray([u_lin.intercept_], dtype=np.float32),
            alpha=np.asarray([best_alpha], dtype=np.float32),
            mu=C["mu"].detach().cpu().numpy().astype(np.float32),
            sigma=C["sigma"].detach().cpu().numpy().astype(np.float32),
            architecture=np.array({"model": "sklearn.linear_model.Ridge", "input_frame": "canonical_activation_sae_h_norm"}, dtype=object),
            hyperparameters=np.array({"alphas": cfg["ridge"]["alphas"]}, dtype=object),
        )

        print("[training] training uncertainty MLP", flush=True)
        mlp_cfg = cfg["mlp"]
        tr_cfg = cfg["training"]
        u_mlp = torch.nn.Sequential(
            torch.nn.Linear(int(mlp_cfg["input_dim"]), int(mlp_cfg["hidden_dim"])),
            torch.nn.GELU(),
            torch.nn.Dropout(float(mlp_cfg["dropout"])),
            torch.nn.Linear(int(mlp_cfg["hidden_dim"]), 1),
        ).to(device)
        opt = torch.optim.AdamW(
            u_mlp.parameters(),
            lr=float(tr_cfg["lr"]),
            weight_decay=float(tr_cfg.get("weight_decay", 0.0)),
        )
        loss_fn = torch.nn.MSELoss()
        x_train = torch.tensor(train["h_norm"], dtype=torch.float32)
        y_train = torch.tensor(train["y"], dtype=torch.float32)
        n = x_train.shape[0]
        train_batch = int(tr_cfg["batch_size"])
        eval_batch = int(cfg["data_batch_size"])
        best_state: dict[str, Any] | None = None
        best_epoch = -1
        best_val = -float("inf")
        epochs_since_improve = 0
        stopped_epoch = int(tr_cfg["epochs"]) - 1
        history: list[dict[str, Any]] = []
        min_delta = float(tr_cfg.get("min_delta_spearman", 1e-6))
        patience = int(tr_cfg["patience"])

        for epoch in range(int(tr_cfg["epochs"])):
            u_mlp.train()
            perm = torch.randperm(n)
            loss_sum = 0.0
            n_batches = 0
            for start in range(0, n, train_batch):
                idx = perm[start:start + train_batch]
                xb = x_train[idx].to(device)
                yb = y_train[idx].to(device)
                pred = u_mlp(xb).reshape(-1)
                loss = loss_fn(pred, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_sum += float(loss.detach())
                n_batches += 1
            pred_val_mlp = _predict_mlp(u_mlp, val["h_norm"], device, eval_batch)
            val_spearman = _spearman(pred_val_mlp, val["delta_psi"])
            val_mse = float(np.mean((pred_val_mlp - val["y"]) ** 2))
            row = {
                "epoch": epoch,
                "train_mse": loss_sum / max(1, n_batches),
                "val_mse": val_mse,
                "val_spearman": float(val_spearman),
                "best_val_spearman": float(max(best_val, val_spearman if np.isfinite(val_spearman) else -float("inf"))),
                "epochs_since_improve": epochs_since_improve,
            }
            history.append(row)
            if int(tr_cfg.get("log_interval", 1)) > 0 and (epoch % int(tr_cfg.get("log_interval", 1)) == 0 or epoch == int(tr_cfg["epochs"]) - 1):
                print(f"  epoch {epoch:4d} train_mse={row['train_mse']:.6f} val_mse={val_mse:.6f} val_spearman={val_spearman:.5f}", flush=True)
            if np.isfinite(val_spearman) and val_spearman > best_val + min_delta:
                best_val = float(val_spearman)
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in u_mlp.state_dict().items()}
                epochs_since_improve = 0
            else:
                epochs_since_improve += 1
            history[-1]["epochs_since_improve"] = epochs_since_improve
            if epochs_since_improve >= patience:
                stopped_epoch = epoch
                print(f"[training] uncertainty MLP early stopping at epoch {epoch} (patience={patience})", flush=True)
                break
        if best_state is not None:
            u_mlp.load_state_dict(best_state)
        pred_val_mlp = _predict_mlp(u_mlp, val["h_norm"], device, eval_batch)
        pred_test_mlp = _predict_mlp(u_mlp, test["h_norm"], device, eval_batch)
        pred_dev_mlp = _predict_mlp(u_mlp, dev["h_norm"], device, eval_batch)
        pred_causal_mlp = _predict_mlp(u_mlp, causal["h_norm"], device, eval_batch)
        mlp_ckpt = sdir / "u_mlp.pt"
        torch.save(
            {
                "model_state_dict": u_mlp.state_dict(),
                "mu": C["mu"].detach().cpu(),
                "sigma": C["sigma"].detach().cpu(),
                "architecture": {
                    "type": "nn.Sequential",
                    "layers": ["Linear(256, 128)", "GELU", "Dropout(0.1)", "Linear(128, 1)"],
                    "input_dim": int(mlp_cfg["input_dim"]),
                    "hidden_dim": int(mlp_cfg["hidden_dim"]),
                    "dropout": float(mlp_cfg["dropout"]),
                },
                "hyperparameters": dict(tr_cfg),
                "target": "log(delta_psi_deg + 1)",
                "best_epoch": best_epoch,
                "stopped_epoch": stopped_epoch,
                "best_val_spearman": best_val,
                "history": history,
            },
            mlp_ckpt,
        )
        write_csv(sdir / "u_mlp_training_history.csv", history)

        p75, p25, pos_dev, neg_dev, pos_test, neg_test = _binary_error_contrast(dev["delta_psi"], test["delta_psi"])
        binary_dev = pos_dev | neg_dev
        binary_test = pos_test | neg_test
        y_dev_binary = pos_dev[binary_dev].astype(int)
        y_test_binary = pos_test[binary_test].astype(int)
        b1 = logistic_auroc(dev["cls_raw"][binary_dev], y_dev_binary, test["cls_raw"][binary_test], y_test_binary, seed=seed)
        published_b1 = float(PUBLISHED_PROBE_AUROCS.get("B1_cls_256d", 0.925))
        published_b4 = float(PUBLISHED_PROBE_AUROCS.get("B4_confounds_5d", 0.787))

        metrics = {
            "U_lin": {
                "sae_reconstruction_val_spearman": float(_spearman(pred_val_lin, val["delta_psi"])),
                "sae_reconstruction_val_mse_log_target": float(np.mean((pred_val_lin - val["y"]) ** 2)),
                "concept_test_spearman": float(_spearman(pred_test_lin, test["delta_psi"])),
                "concept_test_auroc": _auroc_for_error_contrast(pred_test_lin, dev["delta_psi"], test["delta_psi"]),
            },
            "U_mlp": {
                "sae_reconstruction_val_spearman": float(_spearman(pred_val_mlp, val["delta_psi"])),
                "sae_reconstruction_val_mse_log_target": float(np.mean((pred_val_mlp - val["y"]) ** 2)),
                "concept_test_spearman": float(_spearman(pred_test_mlp, test["delta_psi"])),
                "concept_test_auroc": _auroc_for_error_contrast(pred_test_mlp, dev["delta_psi"], test["delta_psi"]),
            },
        }

        probes = {
            "B1": fit_probe(dev["cls_raw"][binary_dev], y_dev_binary, seed=seed),
            "B2": fit_probe(dev["z"][binary_dev], y_dev_binary, seed=seed),
        }
        variables: dict[str, dict[str, Any]] = {
            "total_charge": {
                "panel": "A",
                "direction": "high",
                "score": {s: C["splits"][s]["metrics"]["total_charge"] for s in ("concept_dev", "causal_test")},
            },
            "latent_640": {
                "panel": "B",
                "direction": "high",
                "score": {s: C["splits"][s]["z"][:, 640] for s in ("concept_dev", "causal_test")},
            },
            "B2_sae_1024d": {
                "panel": "B",
                "direction": "low",
                "score": {
                    "concept_dev": score_probe(*probes["B2"], dev["z"]),
                    "causal_test": score_probe(*probes["B2"], causal["z"]),
                },
            },
            "B1_cls_256d": {
                "panel": "B",
                "direction": "low",
                "score": {
                    "concept_dev": score_probe(*probes["B1"], dev["cls_raw"]),
                    "causal_test": score_probe(*probes["B1"], causal["cls_raw"]),
                },
            },
            "U_lin": {
                "panel": "B",
                "direction": "low",
                "score": {"concept_dev": pred_dev_lin, "causal_test": pred_causal_lin},
            },
            "U_mlp": {
                "panel": "B",
                "direction": "low",
                "score": {"concept_dev": pred_dev_mlp, "causal_test": pred_causal_mlp},
            },
        }

        sign_rows = []
        sign_deadband = float(cfg.get("sanity", {}).get("sign_deadband", 0.02))
        for name, var in variables.items():
            raw_rho = _spearman(var["score"]["concept_dev"], dev["delta_psi"])
            cut_rho = _spearman(unified_cut_score(var, "concept_dev"), dev["delta_psi"])
            sign_rows.append({
                "variable": name,
                "direction": var["direction"],
                "raw_spearman_vs_delta_psi": raw_rho,
                "unified_cut_spearman_vs_delta_psi": cut_rho,
                "ok_for_quality_cut": bool(cut_rho <= sign_deadband),
            })
        write_csv(sdir / "F1_sign_verification.csv", sign_rows)

        panel_of = {name: var["panel"] for name, var in variables.items()}
        dp_causal = causal["delta_psi"]
        no_cut = {
            "median_delta_psi": float(np.median(dp_causal)),
            "mean_delta_psi": float(np.mean(dp_causal)),
            "frac_lt10deg": float(np.mean(dp_causal < 10.0)),
            "n": int(dp_causal.size),
        }
        curves: dict[str, list[dict[str, Any]]] = {}
        all_rows: list[dict[str, Any]] = []
        headline = [float(x) for x in cfg.get("training", {}).get("headline_efficiencies", HEADLINE_EFFICIENCIES)]
        n_boot = int(cfg.get("training", {}).get("bootstrap_samples", 1000))
        for name, var in variables.items():
            cs_dev = unified_cut_score(var, "concept_dev")
            cs_causal = unified_cut_score(var, "causal_test")
            rows = sweep_curve(cs_dev, cs_causal, dp_causal, EFFICIENCY_GRID)
            curves[name] = rows
            for row in rows:
                out = {"variable": name, "panel": var["panel"], **row, "median_ci_lo": float("nan"), "median_ci_hi": float("nan")}
                if any(abs(float(row["efficiency_target"]) - e) < 1e-9 for e in headline):
                    thr = float(row["threshold"])
                    mask = np.ones(cs_causal.size, dtype=bool) if float(row["efficiency_target"]) >= 100.0 else cs_causal >= thr
                    lo, hi = bootstrap_median_ci(dp_causal[mask], n_boot=n_boot, seed=seed)
                    out["median_ci_lo"] = lo
                    out["median_ci_hi"] = hi
                all_rows.append(out)
        all_rows.insert(0, {
            "variable": "no_cut",
            "panel": "-",
            "efficiency_target": 100.0,
            "efficiency_actual": 100.0,
            "threshold": float("nan"),
            "n_retained": no_cut["n"],
            "median_delta_psi": no_cut["median_delta_psi"],
            "mean_delta_psi": no_cut["mean_delta_psi"],
            "frac_lt10deg": no_cut["frac_lt10deg"],
            "median_ci_lo": float("nan"),
            "median_ci_hi": float("nan"),
        })
        write_csv(sdir / "F1_resolution_vs_efficiency.csv", all_rows)
        bands = {
            float(e): random_band(
                dp_causal,
                float(e),
                n_trials=int(cfg.get("training", {}).get("random_band_trials", 100)),
                seed=seed,
            )
            for e in headline
        }
        plot_metric_vs_efficiency(
            sdir / "F1_resolution_vs_efficiency",
            curves,
            panel_of,
            "median_delta_psi",
            "Median Delta psi (deg)",
            no_cut,
            bands,
            "Angular resolution vs. selection efficiency (causal_test)",
        )

        summary = {
            "primary_model": "U_mlp",
            "target": "log(delta_psi_deg + 1)",
            "u_lin": {
                "checkpoint": str(lin_ckpt),
                "chosen_alpha": float(best_alpha),
                **metrics["U_lin"],
            },
            "u_mlp": {
                "checkpoint": str(mlp_ckpt),
                "best_epoch": int(best_epoch),
                "stopped_epoch": int(stopped_epoch),
                "patience": int(patience),
                "best_val_spearman": float(best_val),
                **metrics["U_mlp"],
            },
            "error_contrast": {
                "p75_from_concept_dev": float(p75),
                "p25_from_concept_dev": float(p25),
            },
            "context": {
                "B1_cls_256d_test_auroc_published": published_b1,
                "B1_cls_256d_test_auroc_reproduced": float(b1["test_auroc"]),
                "B4_confounds_5d_test_auroc_published": published_b4,
                "U_lin_minus_B1_auroc": float(metrics["U_lin"]["concept_test_auroc"] - published_b1),
                "U_mlp_minus_B1_auroc": float(metrics["U_mlp"]["concept_test_auroc"] - published_b1),
                "U_lin_minus_B4_auroc": float(metrics["U_lin"]["concept_test_auroc"] - published_b4),
                "U_mlp_minus_B4_auroc": float(metrics["U_mlp"]["concept_test_auroc"] - published_b4),
            },
            "outputs": {
                "figure_png": str(sdir / "F1_resolution_vs_efficiency.png"),
                "figure_pdf": str(sdir / "F1_resolution_vs_efficiency.pdf"),
                "table_csv": str(sdir / "F1_resolution_vs_efficiency.csv"),
            },
        }
        _json_write(sdir / "summary.json", summary)
        print(json.dumps(summary, indent=2, default=str), flush=True)
        C["checkpoints"]["u_lin"] = lin_ckpt
        C["checkpoints"]["u_mlp"] = mlp_ckpt
        C["training"] = summary
        manifest.data["training_summary"] = summary
        manifest._flush()
        return summary

    return _run


# ---------------------------------------------------------------------------
# Uncertainty MLP scalar selection + held-out/readout_span checks
# ---------------------------------------------------------------------------

def _load_u_mlp(C: dict[str, Any], cfg: dict[str, Any]):
    import torch

    device = C["device"]
    ckpt_path = C.get("checkpoints", {}).get("u_mlp")
    if ckpt_path is None:
        raise RuntimeError("Selection requires C['checkpoints']['u_mlp'] from ")
    try:
        ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(Path(ckpt_path), map_location=device)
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


def _u_mlp_jacobians(model: Any, h_norm: np.ndarray, idx: np.ndarray, device: Any, batch_size: int) -> np.ndarray:
    import torch
    from torch.func import jacrev, vmap

    # The uncertainty MLP has a scalar output, so each per-event Jacobian is one
    # 256-d gradient vector: local rank 1 by construction, not an empirical finding.
    def scalar_head(hn):
        return model(hn.unsqueeze(0)).reshape(())

    jac_fn = vmap(jacrev(scalar_head))
    hn_t = torch.tensor(h_norm, dtype=torch.float32, device=device)
    parts: list[np.ndarray] = []
    for start in range(0, idx.size, batch_size):
        jb = jac_fn(hn_t[idx[start:start + batch_size]])
        parts.append(jb.detach().cpu().numpy().astype(np.float32))
    J = np.squeeze(np.concatenate(parts, axis=0))
    if J.ndim == 1:
        J = J.reshape(1, -1)
    if not (J.ndim == 2 and J.shape[1] == h_norm.shape[1]):
        raise RuntimeError(f"unexpected uncertainty MLP Jacobian shape {J.shape}; want (n,{h_norm.shape[1]})")
    return J.astype(np.float32)


def _u_mlp_fd_spot_check(
    model: Any,
    h_norm: np.ndarray,
    device: Any,
    n_events: int,
    n_dims: int,
    eps: float,
    seed: int,
) -> dict[str, Any]:
    import torch
    from torch.func import jacrev

    def scalar_head(hn):
        return model(hn.unsqueeze(0)).reshape(())

    rng = np.random.default_rng(seed)
    idx = _sample_indices(h_norm.shape[0], n_events, seed)
    hn = torch.tensor(h_norm[idx], dtype=torch.float32, device=device)
    maxdisc = 0.0
    for i in range(hn.shape[0]):
        ga = jacrev(scalar_head)(hn[i]).detach().cpu().numpy()
        dims = rng.choice(h_norm.shape[1], size=min(n_dims, h_norm.shape[1]), replace=False)
        for d in dims:
            e = torch.zeros(h_norm.shape[1], dtype=hn.dtype, device=device)
            e[int(d)] = eps
            fd = ((scalar_head(hn[i] + e) - scalar_head(hn[i] - e)) / (2 * eps)).detach().cpu().item()
            maxdisc = max(maxdisc, float(abs(float(ga[int(d)]) - fd)))
    return {
        "n_events": int(idx.size),
        "dims_per_event": int(min(n_dims, h_norm.shape[1])),
        "eps": float(eps),
        "max_discrepancy": float(maxdisc),
        "ok": bool(maxdisc < 1e-3),
    }


def _named_context_from_uncertainty_cache(C: dict[str, Any]) -> dict[str, Any]:
    dev = C["splits"]["concept_dev"]
    metrics = dev.get("metrics", {})
    bank_cols: list[np.ndarray] = []
    bank_names: list[str] = []
    for name in ("total_charge", "log_total_charge", "n_pulses", "f_aux", "q_aux"):
        if name in metrics:
            col = np.asarray(metrics[name], dtype=np.float32).reshape(-1)
            if col.shape[0] == dev["h_norm"].shape[0]:
                bank_names.append(name)
                bank_cols.append(col)
    dev_bank = np.stack(bank_cols, axis=1) if bank_cols else np.zeros((dev["h_norm"].shape[0], 0), dtype=np.float32)
    return {
        "h_norm_dev": dev["h_norm"],
        "dev": {"aux": metrics},
        "bank_names": bank_names,
        "dev_bank": dev_bank,
        "cos_zenith_dev": dev["cos_zenith"],
        "azimuth_dev": dev["azimuth"],
        "delta_psi_dev": dev["delta_psi"],
        "mu": C["mu"],
        "sigma": C["sigma"],
    }


def _projection_r2(v: np.ndarray, Q: np.ndarray) -> float:
    if Q.size == 0 or Q.shape[1] == 0:
        return 0.0
    u = _unit(v)
    return float(np.sum((Q.T @ u) ** 2))


def _per_named_abscos(v: np.ndarray, C_named: np.ndarray, names: list[str]) -> list[dict[str, Any]]:
    u = _unit(v)
    rows = [{"name": nm, "abs_cos": float(abs(u @ C_named[:, j]))} for j, nm in enumerate(names)]
    return sorted(rows, key=lambda r: -float(r["abs_cos"]))


def readout_span_analysis(C: dict[str, Any], cfg: dict[str, Any], manifest: Manifest) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        from experiments.direction_head.compute_head_aligned_sensitivity import _named_directions, _ortho_basis

        required = ["concept_dev", "concept_test"]
        missing = [s for s in required if s not in C["splits"]]
        if missing:
            raise RuntimeError(f"missing required split caches: {missing}")

        seed = int(cfg.get("random_seed", 123))
        s2 = cfg.get("readout_span", {})
        n_jac = int(s2.get("n_jacobian", 8000))
        jac_batch = int(s2.get("jac_batch", 512))
        top_k = int(s2.get("top_k", 16))
        device = C["device"]
        u_mlp = _load_u_mlp(C, cfg)
        dev = C["splits"]["concept_dev"]
        test = C["splits"]["concept_test"]

        print("[readout_span] computing uncertainty MLP scalar-output Jacobians on concept_dev", flush=True)
        idx_dev = _sample_indices(dev["h_norm"].shape[0], n_jac, seed)
        Jdev = _u_mlp_jacobians(u_mlp, dev["h_norm"], idx_dev, device, jac_batch)
        _safe_savez(sdir / "jacobian_dev.npz", J=Jdev, idx=idx_dev)

        try:
            fd = _u_mlp_fd_spot_check(
                u_mlp,
                dev["h_norm"],
                device,
                int(s2.get("fd_n_events", 100)),
                int(s2.get("fd_dims_per_event", 8)),
                float(s2.get("fd_eps", 1e-3)),
                seed,
            )
            manifest.set_sanity("u_mlp_jacobian_fd", **fd)
        except Exception as exc:  # noqa: BLE001
            fd = {"error": str(exc), "ok": False}
            manifest.set_sanity("u_mlp_jacobian_fd", **fd)

        _U, Sdev, Vtdev = np.linalg.svd(Jdev.astype(np.float64), full_matrices=False)
        denom = float(np.sum(Sdev ** 2))
        spectrum_dev = (Sdev ** 2) / denom if denom > 0 else np.zeros_like(Sdev)
        top_dirs = Vtdev[:min(top_k, Vtdev.shape[0])].astype(np.float32)
        _safe_savez(
            sdir / "jacobian_geometry.npz",
            singular_values=Sdev.astype(np.float32),
            spectrum=spectrum_dev.astype(np.float32),
            top_directions=top_dirs,
        )
        v1_dev = _unit(top_dirs[0])

        print("[readout_span] computing held-out uncertainty MLP Jacobians on concept_test", flush=True)
        idx_test = _sample_indices(test["h_norm"].shape[0], n_jac, seed + 1)
        Jtest = _u_mlp_jacobians(u_mlp, test["h_norm"], idx_test, device, jac_batch)
        _safe_savez(sdir / "jacobian_test.npz", J=Jtest, idx=idx_test)
        v1_test, Stest, spectrum_test = _top1_from_rows(Jtest)
        cos_dev_test = float(abs(v1_dev @ v1_test))
        angle_dev_test = float(np.degrees(np.arccos(np.clip(cos_dev_test, 0.0, 1.0))))
        den_test = np.sum(Jtest.astype(np.float64) ** 2, axis=1)
        captured = ((Jtest.astype(np.float64) @ v1_dev) ** 2) / np.maximum(den_test, 1e-30)

        rng = np.random.default_rng(seed)
        perm = rng.permutation(Jdev.shape[0])
        half = Jdev.shape[0] // 2
        v1_half_a, _Sa, _spa = _top1_from_rows(Jdev[perm[:half]])
        v1_half_b, _Sb, _spb = _top1_from_rows(Jdev[perm[half:]])
        split_half_cos = float(abs(v1_half_a @ v1_half_b))
        split_half_angle = float(np.degrees(np.arccos(np.clip(split_half_cos, 0.0, 1.0))))
        boot_cos = []
        boot_top1 = []
        for _ in range(int(s2.get("bootstrap_trials", 200))):
            bi = rng.integers(0, Jdev.shape[0], size=Jdev.shape[0])
            vb, _Sb, spb = _top1_from_rows(Jdev[bi])
            boot_cos.append(float(abs(vb @ v1_dev)))
            boot_top1.append(float(spb[0]) if spb.size else float("nan"))
        boot_cos_arr = np.asarray(boot_cos, dtype=np.float64)
        boot_top1_arr = np.asarray(boot_top1, dtype=np.float64)

        heldout = {
            "n_dev": int(Jdev.shape[0]),
            "n_test": int(Jtest.shape[0]),
            "local_rank_note": "uncertainty MLP has scalar output, so each per-event Jacobian is one gradient vector: local rank 1 by construction, not a finding.",
            "dev_spectrum": {
                "cum_var_top1": float(spectrum_dev[:1].sum()),
                "cum_var_top4": float(spectrum_dev[:4].sum()),
                "cum_var_top8": float(spectrum_dev[:8].sum()),
                "cum_var_top16": float(spectrum_dev[:16].sum()),
                "top16": spectrum_dev[:16].tolist(),
            },
            "test_spectrum": {
                "cum_var_top1": float(spectrum_test[:1].sum()),
                "cum_var_top4": float(spectrum_test[:4].sum()),
                "cum_var_top8": float(spectrum_test[:8].sum()),
                "cum_var_top16": float(spectrum_test[:16].sum()),
                "top16": spectrum_test[:16].tolist(),
                "singular_values_top16": Stest[:16].tolist(),
            },
            "dev_vs_test_top1": {
                "abs_cos": cos_dev_test,
                "principal_angle_deg": angle_dev_test,
            },
            "concept_test_fraction_captured_by_prespecified_dev_top1": _summarize_array(captured),
            "split_half_dev_top1": {
                "abs_cos": split_half_cos,
                "principal_angle_deg": split_half_angle,
            },
            "bootstrap_dev_top1": {
                "trials": int(boot_cos_arr.size),
                **_summarize_array(boot_cos_arr, "abs_cos_"),
                **_summarize_array(boot_top1_arr, "top1_var_"),
            },
            "fd_spot_check": fd,
        }
        _safe_savez(
            sdir / "heldout_selection.npz",
            J_test=Jtest,
            idx_test=idx_test,
            captured_fraction=captured.astype(np.float32),
            test_singular_values=Stest.astype(np.float32),
            test_spectrum=spectrum_test.astype(np.float32),
            bootstrap_abs_cos=boot_cos_arr.astype(np.float32),
            bootstrap_top1_var=boot_top1_arr.astype(np.float32),
        )
        _json_write(sdir / "readout_span_or_selection_heldout.json", heldout)
        _fig_selection_dev_vs_test(sdir / "F2_selection_dev_vs_test.png", spectrum_dev, captured)

        print("[readout_span] building named-direction matrix using causal-basis helper", flush=True)
        named_context = _named_context_from_uncertainty_cache(C)
        dicts = {"activation": (C["sae"], C["mu"], C["sigma"])}
        named = _named_directions(cfg, named_context, dicts)
        C_named = named["C"]
        names = named["names"]
        Q_named = _ortho_basis(C_named)
        u_mlp_r2 = _projection_r2(v1_dev, Q_named)
        u_mlp_per = _per_named_abscos(v1_dev, C_named, names) if C_named.shape[1] else []

        lin_ckpt = C.get("checkpoints", {}).get("u_lin")
        if lin_ckpt is None:
            raise RuntimeError("Selection requires C['checkpoints']['u_lin'] from ")
        lin_npz = np.load(Path(lin_ckpt), allow_pickle=True)
        u_lin_axis = _unit(lin_npz["coef_"])
        u_lin_r2 = _projection_r2(u_lin_axis, Q_named)
        u_lin_per = _per_named_abscos(u_lin_axis, C_named, names) if C_named.shape[1] else []

        readout_span_rows = [
            {
                "model": "uncertainty MLP top-1 selection",
                "named_span_R2": u_mlp_r2,
                "max_named_abs_cos": float(u_mlp_per[0]["abs_cos"]) if u_mlp_per else float("nan"),
                "top_named": u_mlp_per[:10],
            },
            {
                "model": "U-lin ridge axis",
                "named_span_R2": u_lin_r2,
                "max_named_abs_cos": float(u_lin_per[0]["abs_cos"]) if u_lin_per else float("nan"),
                "top_named": u_lin_per[:10],
            },
            {
                # Direction-head reference from the head-aligned sensitivity basis
                # (Appendix A.3): top-4 named-span R2 = 0.587, with physics-probe
                # max |cos| < 0.06 and overlap carried mostly by generic PCA axes.
                "model": "Direction head top causal subspace (paper, Appendix A.3)",
                "named_span_R2": 0.587,
                "max_physics_named_abs_cos_less_than": 0.06,
                "note": "Reference row from the direction-head analysis; not recomputed here.",
            },
        ]
        readout_span = {
            "named_matrix": {
                "n_directions": int(C_named.shape[1]),
                "rank": int(Q_named.shape[1]),
                "names": names,
                "source": "experiments.direction_head.compute_head_aligned_sensitivity._named_directions with uncertainty-cache metrics only; no pulse-bank recollection.",
            },
            "u_mlp": {
                "top1_named_span_R2": u_mlp_r2,
                "per_named_abs_cos": u_mlp_per,
            },
            "u_lin": {
                "named_span_R2": u_lin_r2,
                "per_named_abs_cos": u_lin_per,
            },
            "direction_head_reference": readout_span_rows[2],
            "comparison_rows": readout_span_rows,
        }
        _safe_savez(
            sdir / "named_directions.npz",
            C_named=C_named,
            names=np.asarray(names, dtype=object),
            Q_named=Q_named.astype(np.float32),
            u_mlp_v1=v1_dev.astype(np.float32),
            u_lin_axis=u_lin_axis.astype(np.float32),
        )
        _json_write(sdir / "readout_span_or_selection_readout_span.json", readout_span)
        _fig_readout_span_bars(sdir / "F3_readout_span_bars.png", readout_span_rows)

        summary = {
            "step": "readout_span_analysis",
            "primary_axis": "uncertainty MLP aggregation top-1 right singular vector of scalar-output Jacobians",
            "local_rank_note": heldout["local_rank_note"],
            "dev_spectrum": heldout["dev_spectrum"],
            "dev_vs_test_top1": heldout["dev_vs_test_top1"],
            "concept_test_fraction_captured_by_prespecified_dev_top1": heldout["concept_test_fraction_captured_by_prespecified_dev_top1"],
            "split_half_dev_top1": heldout["split_half_dev_top1"],
            "bootstrap_dev_top1": heldout["bootstrap_dev_top1"],
            "readout_span": {
                "u_mlp_top1_named_span_R2": u_mlp_r2,
                "u_lin_named_span_R2": u_lin_r2,
                "direction_head_reference_named_span_R2": 0.587,
                "direction_head_reference_max_physics_named_abs_cos_less_than": 0.06,
                "n_named_directions": int(C_named.shape[1]),
                "rank_named_span": int(Q_named.shape[1]),
            },
            "outputs": {
                "jacobian_dev": str(sdir / "jacobian_dev.npz"),
                "jacobian_geometry": str(sdir / "jacobian_geometry.npz"),
                "figure_F2": str(sdir / "F2_selection_dev_vs_test.png"),
                "figure_F3": str(sdir / "F3_readout_span_bars.png"),
            },
        }
        _json_write(sdir / "summary.json", summary)
        C["readout_span"] = summary
        manifest.data["readout_span_summary"] = summary
        manifest._flush()
        print(json.dumps(summary, indent=2, default=str), flush=True)
        return summary

    return _run


# ---------------------------------------------------------------------------
# Uncertainty MLP causal interventions through SAE latents
# ---------------------------------------------------------------------------

def _intervention_task_names() -> list[str]:
    return [
        "zero_640",
        "zero_1006",
        "zero_195",
        "zero_973_clean_bright",
        "zero_973_clean_dim",
        "zero_946",
        "zero_clean_pair",
        "zero_clean_family",
        "zero_aux_family",
        "zero_clean_core",
        "E1_aux_to_clean_640",
        "E1_aux_to_clean_640_zero195",
        "E2_clean_to_aux_195",
        "E2_clean_to_aux_195_zero640_1006",
        "dose_973_clean_bright",
        "dose_973_clean_dim",
    ]


def _intervention_fine_run_specs() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    dose_s_values = [0.0, 0.5, 0.8, 1.25, 2.0]
    for task_name in _intervention_task_names():
        if task_name.startswith("dose_973_"):
            for s in dose_s_values:
                specs.append({
                    "unit": "dose",
                    "task_name": task_name,
                    "s": float(s),
                    "role": "target",
                    "control_index": None,
                })
                for ci in range(20):
                    specs.append({
                        "unit": "dose",
                        "task_name": task_name,
                        "s": float(s),
                        "role": "control",
                        "control_index": ci,
                    })
        else:
            specs.append({
                "unit": "named",
                "task_name": task_name,
                "role": "target",
                "control_index": None,
            })
            for ci in range(20):
                specs.append({
                    "unit": "named",
                    "task_name": task_name,
                    "role": "control",
                    "control_index": ci,
                })
    return specs


def _intervention_setup(
    C: dict[str, Any],
    cfg: dict[str, Any],
    manifest: Manifest,
    sdir: Path,
    *,
    write_shared_artifacts: bool = True,
) -> dict[str, Any]:
    import torch

    from experiments.direction_head.removal_writing_dose import density_exclusion_set
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
    from nu_foundation_model_sae.fidelity import angular_error_deg, collect_fidelity_set
    from nu_foundation_model_sae.splits import effective_window_size, resolve_split

    required = ["concept_dev", "causal_test"]
    missing = [s for s in required if s not in C["splits"]]
    if missing:
        raise RuntimeError(f"missing required split caches: {missing}")
    for split in required:
        if "z" not in C["splits"][split]:
            raise RuntimeError(f"Interventions require SAE codes for {split}")

    s3 = cfg.get("intervention", {})
    device = C["device"]
    layer = int(C["layer"])
    batch_size = int(cfg["data_batch_size"])
    seed = int(cfg.get("random_seed", 123))
    data_dir = Path(cfg["paths"]["data_dir"])

    u_mlp = _load_u_mlp(C, cfg)
    backbone = C["backbone"]
    sae = C["sae"]
    mu = C["mu"]
    sigma = C["sigma"]
    dev = C["splits"]["concept_dev"]
    causal_cached = C["splits"]["causal_test"]

    split_name = str(s3.get("causal_split", "causal_test"))
    c_start, c_end = resolve_split(split_name)
    split_events = effective_window_size(c_start, c_end, batch_size)
    n_fidelity = int(s3.get("n_fidelity_events") or split_events)
    n_fidelity = min(n_fidelity, split_events)
    np.random.seed(seed)
    torch.manual_seed(seed)
    print(f"[intervention] collecting fidelity tensors for {split_name} [{c_start},{c_end}) n={n_fidelity}", flush=True)
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
        C["head"], data_dir, n_fidelity, batch_size, device, start=c_start, end=c_end
    )
    fid_aux = _collect_fidelity_aux_metrics_intervention(fid_x, fid_l)
    delta_fid = angular_error_deg(fid_base.to(device), fid_truths.to(device)).detach().cpu().numpy().astype(np.float32)
    y_fid = np.log(delta_fid.astype(np.float64) + float(cfg.get("target", {}).get("log_offset_deg", 1.0))).astype(np.float32)
    if write_shared_artifacts:
        _safe_savez(
            sdir / "intervention_fidelity_set.npz",
            fid_x_shape=np.asarray(fid_x.shape),
            fid_l_shape=np.asarray(fid_l.shape),
            delta_psi=delta_fid,
        )

    class_cfg = s3.get("classes", {})
    masks = {name: mask_from_cuts(fid_aux, cuts) for name, cuts in class_cfg.items()}
    masks["all_events"] = np.ones(fid_x.shape[0], dtype=bool)
    print(
        "[intervention] class counts: "
        + ", ".join(f"{name}={int(mask.sum())}" for name, mask in masks.items() if name != "all_events"),
        flush=True,
    )

    print("[intervention] encoding SAE latents for the exact fidelity-set events", flush=True)
    z_fid = _collect_fid_latents_intervention(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)
    density_excluded = density_exclusion_set(
        z_fid,
        float(s3.get("density_firing_rate_threshold", 0.30)),
        float(s3.get("density_top_decile_frac", 0.90)),
    )
    families = _resolve_intervention_families(cfg)
    family_sources = {
        "clean_pair": "intervention config; family removal clean_pair={640,1006}",
        "clean_core": "intervention config; family removal / removal-writing configs",
        "clean_family": (
            "intervention config hardcoded list"
            if s3.get("families", {}).get("clean_family")
            else f"resolved from response_scores artifact {s3.get('response_scores')}"
        ),
        "aux_family": (
            "intervention config hardcoded list"
            if s3.get("families", {}).get("aux_family")
            else f"resolved from response_scores artifact {s3.get('response_scores')}"
        ),
    }

    print("[intervention] computing SAE-roundtrip uncertainty MLP baseline (ops=[])", flush=True)
    baseline_pred = _patch_and_read_u_mlp(
        backbone, u_mlp, sae, layer, mu, sigma, fid_x, fid_l, [], device, batch_size
    )
    cached_n = min(baseline_pred.size, causal_cached["y"].shape[0])
    truth_aligned = bool(
        cached_n == fid_truths.shape[0]
        and causal_cached["truth"].shape[0] >= cached_n
        and np.allclose(causal_cached["truth"][:cached_n], fid_truths.cpu().numpy()[:cached_n], atol=1e-5)
    )
    noop_floor_cached = float(np.mean(baseline_pred[:cached_n] - causal_cached["y"][:cached_n])) if cached_n else float("nan")
    noop_floor_internal = float(np.mean(baseline_pred - y_fid))
    manifest.set_sanity(
        "uncertainty_head_noop_patch",
        mean_baseline_minus_cached_y=noop_floor_cached,
        mean_baseline_minus_fidelity_y=noop_floor_internal,
        n_compared_cached_y=int(cached_n),
        truth_alignment_allclose=truth_aligned,
        ok=True,
        note="Logged non-fatal SAE reconstruction noise floor for M1.",
    )
    if write_shared_artifacts:
        _safe_savez(
            sdir / "baseline_predictions.npz",
            baseline_pred=baseline_pred.astype(np.float32),
            delta_psi=delta_fid.astype(np.float32),
            y_fidelity=y_fid.astype(np.float32),
        )

    donor_levels = {
        "clean_640": _resolve_donor_level_intervention(dev["z"], dev["metrics"], class_cfg["clean"], 640),
        "aux_195": _resolve_donor_level_intervention(dev["z"], dev["metrics"], class_cfg["auxiliary_dominated"], 195),
    }
    if write_shared_artifacts:
        _write_csv_rows(
            sdir / "donor_levels.csv",
            [
                {"name": name, "latent": int(name.split("_")[-1]), **info}
                for name, info in donor_levels.items()
            ],
        )

    return {
        "C": C,
        "cfg": cfg,
        "manifest": manifest,
        "sdir": sdir,
        "s3": s3,
        "device": device,
        "layer": layer,
        "batch_size": batch_size,
        "seed": seed,
        "n_controls": int(s3.get("n_controls", 20)),
        "ctrl_seed": int(s3.get("control_random_seed", 42)),
        "m1_abs_threshold": float(s3.get("m1_abs_threshold", 0.02)),
        "z_threshold": float(s3.get("z_threshold", 2.0)),
        "dose_s_values": [float(x) for x in s3.get("dose_s_values", [0.0, 0.5, 0.8, 1.25, 2.0])],
        "u_mlp": u_mlp,
        "backbone": backbone,
        "sae": sae,
        "mu": mu,
        "sigma": sigma,
        "dev": dev,
        "fid_x": fid_x,
        "fid_l": fid_l,
        "delta_fid": delta_fid,
        "masks": masks,
        "z_fid": z_fid,
        "density_excluded": density_excluded,
        "families": families,
        "family_sources": family_sources,
        "baseline_pred": baseline_pred,
        "noop_floor_cached": noop_floor_cached,
        "noop_floor_internal": noop_floor_internal,
        "truth_aligned": truth_aligned,
        "class_cfg": class_cfg,
        "donor_levels": donor_levels,
    }


def _intervention_summary_context(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "step": "intervention_interventions",
        "baseline": {
            "definition": "ops=[] SAE encode/decode roundtrip read by uncertainty MLP",
            "noop_floor_mean_baseline_minus_cached_y": ctx["noop_floor_cached"],
            "noop_floor_mean_baseline_minus_fidelity_y": ctx["noop_floor_internal"],
            "truth_alignment_allclose_with_cached_causal": ctx["truth_aligned"],
        },
        "thresholds": {
            "m1_abs_threshold": ctx["m1_abs_threshold"],
            "z_threshold": ctx["z_threshold"],
            "family_requires_abs_m1_exceeds_single": True,
            "dose_requires_monotone_curve_and_any_effect_z_pass": True,
        },
        "families": ctx["families"],
        "family_sources": ctx["family_sources"],
        "class_cuts": ctx["class_cfg"],
        "donor_levels": ctx["donor_levels"],
        "density_excluded_count": len(ctx["density_excluded"]),
    }


def _intervention_empty_accumulator(event_path: Path) -> dict[str, Any]:
    if event_path.exists():
        event_path.unlink()
    return {
        "event_path": event_path,
        "metric_rows": [],
        "control_rows": [],
        "summary_rows": [],
        "verdicts": {},
        "dose_rows_for_plot": [],
    }


def _intervention_control_groups_for(ctx: dict[str, Any], latents: list[int], exclude_extra: set[int], run_seed: int) -> list[list[int]]:
    from nu_foundation_model_sae.concept_validation.interventions import (
        select_control_groups,
        select_control_latents,
    )

    exclude = sorted(set(latents) | exclude_extra | ctx["density_excluded"] | {973})
    if len(latents) == 1:
        return [[int(x)] for x in select_control_latents(
            ctx["z_fid"], int(latents[0]), ctx["n_controls"], "matched_firing_rate", exclude=exclude
        )]
    return select_control_groups(
        ctx["z_fid"],
        [int(x) for x in latents],
        ctx["n_controls"],
        mode="matched_firing_rate",
        exclude_latents=exclude,
        rng_seed=run_seed,
    )


def _intervention_ops_for_controls(template_ops: list[tuple[int, str, float]], groups: list[list[int]]) -> list[list[tuple[int, str, float]]]:
    out: list[list[tuple[int, str, float]]] = []
    for group in groups:
        if len(group) != len(template_ops):
            raise RuntimeError(f"control group size {len(group)} != op count {len(template_ops)}")
        out.append([(int(group[i]), template_ops[i][1], float(template_ops[i][2])) for i in range(len(template_ops))])
    return out


def _intervention_record_metric_rows(accum: dict[str, Any], row: dict[str, Any], controls_by_metric: dict[str, list[float]]) -> None:
    for metric in ("M1", "M2", "M3"):
        accum["metric_rows"].append({
            "intervention": row["intervention"],
            "class": row["class"],
            "s": row.get("s", ""),
            "metric": metric,
            "role": row["role"],
            "value": row[metric],
            "control_mean": row.get(f"control_{metric}_mean", float("nan")),
            "control_median": row.get(f"control_{metric}_median", float("nan")),
            "control_std": row.get(f"control_{metric}_std", float("nan")),
            "z_vs_controls": row.get(f"{metric}_z", float("nan")),
            "m1_relative_to_noop_floor": row.get("M1_relative_to_noop_floor", float("nan")) if metric == "M1" else float("nan"),
            "pass": row.get("pass", False),
            "monotonicity_spearman": row.get("monotonicity_spearman", float("nan")),
            "monotone": row.get("monotone", ""),
            "n_events": row.get("n_events", 0),
            "control_values": " ".join(
                "nan" if not np.isfinite(v) else f"{float(v):.8g}"
                for v in controls_by_metric.get(metric, [])
            ),
        })


def _intervention_named_spec(task_name: str, ctx: dict[str, Any]) -> dict[str, Any]:
    families = ctx["families"]
    clean_donor_640 = float(ctx["donor_levels"]["clean_640"]["value"])
    aux_donor_195 = float(ctx["donor_levels"]["aux_195"]["value"])
    specs = {
        "zero_640": {"cls": "clean_bright", "ops": [(640, "zero", 0.0)], "sign": "positive", "seed": 1},
        "zero_1006": {"cls": "clean_bright", "ops": [(1006, "zero", 0.0)], "sign": None, "seed": 2},
        "zero_195": {"cls": "auxiliary_dominated", "ops": [(195, "zero", 0.0)], "sign": "negative", "seed": 3},
        "zero_973_clean_bright": {"cls": "clean_bright", "ops": [(973, "zero", 0.0)], "sign": None, "seed": 4},
        "zero_973_clean_dim": {"cls": "clean_dim", "ops": [(973, "zero", 0.0)], "sign": None, "seed": 5},
        "zero_946": {"cls": "clean_bright", "ops": [(946, "zero", 0.0)], "sign": None, "seed": 6},
        "zero_clean_pair": {
            "cls": "clean_bright",
            "ops": [(latent, "zero", 0.0) for latent in families["clean_pair"]],
            "sign": None,
            "seed": 7,
            "reference": "zero_640",
        },
        "zero_clean_family": {
            "cls": "clean_bright",
            "ops": [(latent, "zero", 0.0) for latent in families["clean_family"]],
            "sign": None,
            "seed": 8,
            "reference": "zero_640",
        },
        "zero_aux_family": {
            "cls": "auxiliary_dominated",
            "ops": [(latent, "zero", 0.0) for latent in families["aux_family"]],
            "sign": None,
            "seed": 9,
            "reference": "zero_195",
        },
        "zero_clean_core": {
            "cls": "clean_bright",
            "ops": [(latent, "zero", 0.0) for latent in families["clean_core"]],
            "sign": None,
            "seed": 10,
            "reference": "zero_640",
        },
        "E1_aux_to_clean_640": {"cls": "auxiliary_dominated", "ops": [(640, "set", clean_donor_640)], "sign": "negative", "seed": 11},
        "E1_aux_to_clean_640_zero195": {
            "cls": "auxiliary_dominated",
            "ops": [(640, "set", clean_donor_640), (195, "zero", 0.0)],
            "sign": "negative",
            "seed": 12,
        },
        "E2_clean_to_aux_195": {"cls": "clean", "ops": [(195, "set", aux_donor_195)], "sign": "positive", "seed": 13},
        "E2_clean_to_aux_195_zero640_1006": {
            "cls": "clean",
            "ops": [(195, "set", aux_donor_195), (640, "zero", 0.0), (1006, "zero", 0.0)],
            "sign": "positive",
            "seed": 14,
        },
    }
    if task_name not in specs:
        raise KeyError(task_name)
    return specs[task_name]


def _intervention_reference_m1(ctx: dict[str, Any], reference_name: str) -> float:
    spec = _intervention_named_spec(reference_name, ctx)
    metrics = _intervention_raw_metrics(ctx, spec["ops"], spec["cls"])
    return float(metrics["M1"])


def _intervention_raw_result(
    ctx: dict[str, Any],
    ops: list[tuple[int, str, float]],
    cls_name: str,
) -> tuple[dict[str, float], np.ndarray]:
    pred = _patch_and_read_u_mlp(
        ctx["backbone"],
        ctx["u_mlp"],
        ctx["sae"],
        ctx["layer"],
        ctx["mu"],
        ctx["sigma"],
        ctx["fid_x"],
        ctx["fid_l"],
        ops,
        ctx["device"],
        ctx["batch_size"],
    )
    metrics = _intervention_metrics(
        ctx["baseline_pred"],
        pred,
        ctx["dev"]["delta_psi"],
        ctx["delta_fid"],
        ctx["masks"][cls_name],
    )
    return metrics, pred


def _intervention_raw_metrics(
    ctx: dict[str, Any],
    ops: list[tuple[int, str, float]],
    cls_name: str,
) -> dict[str, float]:
    metrics, _pred = _intervention_raw_result(ctx, ops, cls_name)
    return metrics


def _intervention_metric_lists(control_metrics_list: list[dict[str, float]]) -> dict[str, list[float]]:
    return {
        metric: [float(cm[metric]) for cm in control_metrics_list]
        for metric in ("M1", "M2", "M3")
    }


def _intervention_control_rows_for_named(
    task_name: str,
    cls_name: str,
    groups: list[list[int]],
    ctrl_ops: list[list[tuple[int, str, float]]],
    control_metrics_list: list[dict[str, float]],
) -> list[dict[str, Any]]:
    return [
        {
            "intervention": task_name,
            "class": cls_name,
            "control_id": ci,
            "control_latents": " ".join(str(int(x)) for x in groups[ci]),
            "ops": str(cop),
            "n_events": cm["n_events"],
            "M1": cm["M1"],
            "M2": cm["M2"],
            "M3": cm["M3"],
        }
        for ci, (cop, cm) in enumerate(zip(ctrl_ops, control_metrics_list, strict=True))
    ]


def _intervention_assemble_named_row(
    task_name: str,
    ctx: dict[str, Any],
    target_metrics: dict[str, float],
    control_metrics_list: list[dict[str, float]],
    reference_abs: float | None = None,
) -> dict[str, Any]:
    spec = _intervention_named_spec(task_name, ctx)
    cls_name = spec["cls"]
    ops = spec["ops"]
    sign = spec["sign"]
    metrics = target_metrics
    latents = [int(op[0]) for op in ops]
    ctrl_metrics_by_name = _intervention_metric_lists(control_metrics_list)
    m1_z = _z_score_intervention(metrics["M1"], ctrl_metrics_by_name["M1"])
    metric_z = {metric: _z_score_intervention(metrics[metric], ctrl_metrics_by_name[metric]) for metric in ("M1", "M2", "M3")}
    extra_ok = True
    if reference_abs is not None:
        extra_ok = bool(np.isfinite(metrics["M1"]) and abs(float(metrics["M1"])) > abs(float(reference_abs)))
    pass_info = _intervention_pass(metrics["M1"], m1_z, sign, ctx["m1_abs_threshold"], ctx["z_threshold"], extra_ok=extra_ok)
    return {
        "intervention": task_name,
        "class": cls_name,
        "role": "target",
        "target_latents": " ".join(str(int(x)) for x in latents),
        "ops": str(ops),
        "predicted_sign": sign or "",
        **metrics,
        "M1_relative_to_noop_floor": float(metrics["M1"] - ctx["noop_floor_cached"])
        if np.isfinite(metrics["M1"]) and np.isfinite(ctx["noop_floor_cached"]) else float("nan"),
        **_control_stats_intervention(ctrl_metrics_by_name["M1"], "control_M1"),
        **_control_stats_intervention(ctrl_metrics_by_name["M2"], "control_M2"),
        **_control_stats_intervention(ctrl_metrics_by_name["M3"], "control_M3"),
        "M1_z": metric_z["M1"],
        "M2_z": metric_z["M2"],
        "M3_z": metric_z["M3"],
        "family_exceeds_single_reference": extra_ok,
        "reference_abs_M1": float(reference_abs) if reference_abs is not None else float("nan"),
        **pass_info,
    }


def _intervention_run_named_task(
    task_name: str,
    ctx: dict[str, Any],
    accum: dict[str, Any],
    *,
    reference_abs: float | None = None,
) -> dict[str, Any]:
    spec = _intervention_named_spec(task_name, ctx)
    cls_name = spec["cls"]
    ops = spec["ops"]
    print(f"[intervention] {task_name} on {cls_name}: ops={ops}", flush=True)
    metrics, pred = _intervention_raw_result(ctx, ops, cls_name)
    mask = ctx["masks"][cls_name]
    latents = [int(op[0]) for op in ops]
    groups = _intervention_control_groups_for(ctx, latents, set(latents), ctx["ctrl_seed"] + int(spec["seed"]))
    ctrl_ops = _intervention_ops_for_controls(ops, groups)
    control_metrics_list = [_intervention_raw_metrics(ctx, cop, cls_name) for cop in ctrl_ops]
    ctrl_metrics_by_name = _intervention_metric_lists(control_metrics_list)
    accum["control_rows"].extend(
        _intervention_control_rows_for_named(task_name, cls_name, groups, ctrl_ops, control_metrics_list)
    )
    row = _intervention_assemble_named_row(task_name, ctx, metrics, control_metrics_list, reference_abs=reference_abs)
    accum["summary_rows"].append(row)
    _intervention_record_metric_rows(accum, row, ctrl_metrics_by_name)
    accum["verdicts"][task_name] = row
    _append_csv_rows(accum["event_path"], [
        {
            "intervention": task_name,
            "event_index": int(i),
            "baseline_pred": float(ctx["baseline_pred"][i]),
            "intervened_pred": float(pred[i]),
            "delta_pred": float(pred[i] - ctx["baseline_pred"][i]),
            "in_class": bool(mask[i]),
        }
        for i in range(pred.size)
    ])
    return row


def _intervention_dose_control_latents(ctx: dict[str, Any]) -> list[int]:
    dose_control_groups = _intervention_control_groups_for(ctx, [973], {973}, ctx["ctrl_seed"] + 100)
    return [int(g[0]) for g in dose_control_groups]


def _intervention_control_rows_for_dose(
    cls_name: str,
    s: float,
    dose_control_latents: list[int],
    control_metrics_list: list[dict[str, float]],
) -> list[dict[str, Any]]:
    return [
        {
            "intervention": "dose_973",
            "class": cls_name,
            "s": s,
            "control_id": ci,
            "control_latents": str(cid),
            "ops": str([(cid, "scale", s)]),
            "n_events": cm["n_events"],
            "M1": cm["M1"],
            "M2": cm["M2"],
            "M3": cm["M3"],
        }
        for ci, (cid, cm) in enumerate(zip(dose_control_latents, control_metrics_list, strict=True))
    ]


def _intervention_assemble_dose_row(
    cls_name: str,
    ctx: dict[str, Any],
    s: float,
    target_metrics: dict[str, float],
    control_metrics_list: list[dict[str, float]],
) -> dict[str, Any]:
    metrics = target_metrics
    ctrl_by_metric = _intervention_metric_lists(control_metrics_list)
    metric_z = {metric: _z_score_intervention(metrics[metric], ctrl_by_metric[metric]) for metric in ("M1", "M2", "M3")}
    return {
        "intervention": "dose_973",
        "class": cls_name,
        "role": "target",
        "s": s,
        "target_latents": "973",
        "ops": str([(973, "scale", s)]),
        "predicted_sign": "monotone",
        **metrics,
        "M1_relative_to_noop_floor": float(metrics["M1"] - ctx["noop_floor_cached"])
        if np.isfinite(metrics["M1"]) and np.isfinite(ctx["noop_floor_cached"]) else float("nan"),
        **_control_stats_intervention(ctrl_by_metric["M1"], "control_M1"),
        **_control_stats_intervention(ctrl_by_metric["M2"], "control_M2"),
        **_control_stats_intervention(ctrl_by_metric["M3"], "control_M3"),
        "M1_z": metric_z["M1"],
        "M2_z": metric_z["M2"],
        "M3_z": metric_z["M3"],
        "pass": False,
        "effect_ok": bool(np.isfinite(metrics["M1"]) and abs(float(metrics["M1"])) >= ctx["m1_abs_threshold"]),
        "z_ok": bool(np.isfinite(metric_z["M1"]) and metric_z["M1"] >= ctx["z_threshold"]),
        "sign_ok": True,
        "extra_ok": False,
    }


def _intervention_assemble_dose_verdict(
    cls_name: str,
    ctx: dict[str, Any],
    per_s_target_metrics: dict[float, dict[str, float]],
    per_s_control_metrics: dict[float, list[dict[str, float]]],
) -> dict[str, Any]:
    local_rows = [
        _intervention_assemble_dose_row(cls_name, ctx, float(s), per_s_target_metrics[float(s)], per_s_control_metrics[float(s)])
        for s in ctx["dose_s_values"]
    ]
    target_m1_curve = [float(per_s_target_metrics[float(s)]["M1"]) for s in ctx["dose_s_values"]]
    s_arr = np.asarray(ctx["dose_s_values"], dtype=np.float64)
    m1_arr = np.asarray(target_m1_curve, dtype=np.float64)
    order = np.argsort(s_arr)
    diffs = np.diff(m1_arr[order])
    monotone = bool(np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9))
    if s_arr.size >= 2 and np.isfinite(m1_arr).sum() >= 2:
        from scipy.stats import spearmanr

        rho = float(spearmanr(s_arr, m1_arr, nan_policy="omit").statistic)
    else:
        rho = float("nan")
    any_effect_z = any(bool(r.get("effect_ok") and r.get("z_ok")) for r in local_rows)
    dose_pass = bool(monotone and any_effect_z)
    return {
        "intervention": "dose_973",
        "class": cls_name,
        "monotonicity_spearman": rho,
        "monotone": monotone,
        "any_effect_and_z_pass": any_effect_z,
        "pass": dose_pass,
        "s_values": ctx["dose_s_values"],
        "M1_values": target_m1_curve,
    }


def _intervention_finalize_dose_rows_and_metrics(
    accum: dict[str, Any],
    cls_name: str,
    rows: list[dict[str, Any]],
    verdict: dict[str, Any],
) -> None:
    rho = verdict["monotonicity_spearman"]
    monotone = verdict["monotone"]
    for row in rows:
        row["monotonicity_spearman"] = rho
        row["monotone"] = monotone
        row["extra_ok"] = monotone
        row["pass"] = bool(row["effect_ok"] and row["z_ok"] and monotone)
    dose_summary_by_s = {float(row["s"]): row for row in rows if "s" in row}
    for row in accum["metric_rows"]:
        if row.get("intervention") == "dose_973" and row.get("class") == cls_name and row.get("s") != "":
            src = dose_summary_by_s.get(float(row["s"]))
            if src is not None:
                row["pass"] = src["pass"]
                row["monotonicity_spearman"] = rho
                row["monotone"] = monotone


def _intervention_run_dose_task(task_name: str, ctx: dict[str, Any], accum: dict[str, Any]) -> dict[str, Any]:
    cls_name = task_name.removeprefix("dose_973_")
    if cls_name not in ("clean_bright", "clean_dim"):
        raise KeyError(task_name)
    dose_control_latents = _intervention_dose_control_latents(ctx)
    per_s_target_metrics: dict[float, dict[str, float]] = {}
    per_s_control_metrics: dict[float, list[dict[str, float]]] = {}
    local_rows: list[dict[str, Any]] = []
    for s in ctx["dose_s_values"]:
        print(f"[intervention] dose 973 s={s:g} on {cls_name}", flush=True)
        metrics, pred = _intervention_raw_result(ctx, [(973, "scale", s)], cls_name)
        mask = ctx["masks"][cls_name]
        control_metrics_list = [_intervention_raw_metrics(ctx, [(cid, "scale", s)], cls_name) for cid in dose_control_latents]
        ctrl_by_metric = _intervention_metric_lists(control_metrics_list)
        per_s_target_metrics[float(s)] = metrics
        per_s_control_metrics[float(s)] = control_metrics_list
        accum["control_rows"].extend(
            _intervention_control_rows_for_dose(cls_name, float(s), dose_control_latents, control_metrics_list)
        )
        row = _intervention_assemble_dose_row(cls_name, ctx, float(s), metrics, control_metrics_list)
        accum["summary_rows"].append(row)
        accum["dose_rows_for_plot"].append(row)
        local_rows.append(row)
        _intervention_record_metric_rows(accum, row, ctrl_by_metric)
        _append_csv_rows(accum["event_path"], [
            {
                "intervention": f"dose_973_s{s:g}_{cls_name}",
                "event_index": int(i),
                "baseline_pred": float(ctx["baseline_pred"][i]),
                "intervened_pred": float(pred[i]),
                "delta_pred": float(pred[i] - ctx["baseline_pred"][i]),
                "in_class": bool(mask[i]),
            }
            for i in range(pred.size)
        ])

    verdict = _intervention_assemble_dose_verdict(cls_name, ctx, per_s_target_metrics, per_s_control_metrics)
    accum["verdicts"][f"dose_973_{cls_name}"] = verdict
    _intervention_finalize_dose_rows_and_metrics(accum, cls_name, local_rows, verdict)
    return verdict


def _intervention_run_task(
    task_name: str,
    ctx: dict[str, Any],
    accum: dict[str, Any],
    *,
    references: dict[str, float] | None = None,
    independent_references: bool = False,
) -> Any:
    if task_name.startswith("dose_973_"):
        return _intervention_run_dose_task(task_name, ctx, accum)
    spec = _intervention_named_spec(task_name, ctx)
    reference_abs = None
    reference_name = spec.get("reference")
    if reference_name is not None:
        if references is not None and reference_name in references:
            reference_abs = references[reference_name]
        elif independent_references:
            reference_abs = _intervention_reference_m1(ctx, str(reference_name))
        else:
            raise RuntimeError(f"missing intervention reference {reference_name!r} for {task_name!r}")
    return _intervention_run_named_task(task_name, ctx, accum, reference_abs=reference_abs)


def _intervention_fine_run_ops(ctx: dict[str, Any], run_spec: dict[str, Any]) -> tuple[list[tuple[int, str, float]], str]:
    task_name = str(run_spec["task_name"])
    role = str(run_spec["role"])
    control_index = run_spec.get("control_index")
    if str(run_spec["unit"]) == "named":
        spec = _intervention_named_spec(task_name, ctx)
        cls_name = str(spec["cls"])
        ops = spec["ops"]
        if role == "target":
            return ops, cls_name
        if role != "control" or control_index is None:
            raise RuntimeError(f"invalid named fine run spec: {run_spec}")
        latents = [int(op[0]) for op in ops]
        groups = _intervention_control_groups_for(ctx, latents, set(latents), ctx["ctrl_seed"] + int(spec["seed"]))
        ctrl_ops = _intervention_ops_for_controls(ops, groups)
        ci = int(control_index)
        if ci < 0 or ci >= len(ctrl_ops):
            raise RuntimeError(f"control_index {ci} out of range for {task_name}")
        return ctrl_ops[ci], cls_name

    if str(run_spec["unit"]) == "dose":
        cls_name = task_name.removeprefix("dose_973_")
        if cls_name not in ("clean_bright", "clean_dim"):
            raise KeyError(task_name)
        s = float(run_spec["s"])
        if role == "target":
            return [(973, "scale", s)], cls_name
        if role != "control" or control_index is None:
            raise RuntimeError(f"invalid dose fine run spec: {run_spec}")
        dose_control_latents = _intervention_dose_control_latents(ctx)
        ci = int(control_index)
        if ci < 0 or ci >= len(dose_control_latents):
            raise RuntimeError(f"control_index {ci} out of range for {task_name}")
        return [(dose_control_latents[ci], "scale", s)], cls_name

    raise RuntimeError(f"invalid fine run unit: {run_spec}")


def intervention_fine_run(
    C: dict[str, Any],
    cfg: dict[str, Any],
    manifest: Manifest,
    run_index: int,
) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        specs = _intervention_fine_run_specs()
        if run_index < 0 or run_index >= len(specs):
            raise RuntimeError(f"--intervention-run-index {run_index} out of range 0..{len(specs) - 1}")
        run_spec = dict(specs[run_index])
        fine_dir = sdir / "fine_runs"
        fine_dir.mkdir(parents=True, exist_ok=True)
        ctx = _intervention_setup(C, cfg, manifest, sdir, write_shared_artifacts=False)
        ops, cls_name = _intervention_fine_run_ops(ctx, run_spec)
        print(f"[intervention] fine run {run_index}: {run_spec} ops={ops}", flush=True)
        metrics = _intervention_raw_metrics(ctx, ops, cls_name)
        result = {
            "run_index": run_index,
            **run_spec,
            "class": cls_name,
            "ops": str(ops),
            **metrics,
        }
        _json_write(fine_dir / f"{run_index}.json", result)
        print(json.dumps(result, indent=2, default=str), flush=True)
        return result

    return _run


def _intervention_raw_metrics_from_blob(blob: dict[str, Any]) -> dict[str, float]:
    return {
        "n_events": int(blob["n_events"]),
        "M1": float(blob["M1"]),
        "M2": float(blob["M2"]),
        "M3": float(blob["M3"]),
        "baseline_auroc": float(blob["baseline_auroc"]),
        "intervened_auroc": float(blob["intervened_auroc"]),
        "baseline_spearman": float(blob["baseline_spearman"]),
        "intervened_spearman": float(blob["intervened_spearman"]),
    }


def intervention_fine_aggregation(C: dict[str, Any], cfg: dict[str, Any], manifest: Manifest) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        specs = _intervention_fine_run_specs()
        fine_dir = sdir / "fine_runs"
        missing = [idx for idx in range(len(specs)) if not (fine_dir / f"{idx}.json").exists()]
        if missing:
            raise RuntimeError(
                "Fine intervention aggregation missing expected run JSON files: "
                + ", ".join(str(fine_dir / f"{idx}.json") for idx in missing)
            )

        ctx = _intervention_setup(C, cfg, manifest, sdir, write_shared_artifacts=False)
        blobs = {idx: json.loads((fine_dir / f"{idx}.json").read_text()) for idx in range(len(specs))}
        accum = _intervention_empty_accumulator(sdir / "intervention_event_deltas.csv")

        for task_name in _intervention_task_names():
            if task_name.startswith("dose_973_"):
                cls_name = task_name.removeprefix("dose_973_")
                dose_control_latents = _intervention_dose_control_latents(ctx)
                per_s_target_metrics: dict[float, dict[str, float]] = {}
                per_s_control_metrics: dict[float, list[dict[str, float]]] = {}
                local_rows: list[dict[str, Any]] = []
                for s in ctx["dose_s_values"]:
                    matching = [
                        (idx, blob)
                        for idx, blob in blobs.items()
                        if blob["task_name"] == task_name and float(blob["s"]) == float(s)
                    ]
                    target_blobs = [blob for _idx, blob in matching if blob["role"] == "target"]
                    control_blobs = sorted(
                        [blob for _idx, blob in matching if blob["role"] == "control"],
                        key=lambda b: int(b["control_index"]),
                    )
                    if len(target_blobs) != 1 or len(control_blobs) != ctx["n_controls"]:
                        raise RuntimeError(f"incomplete fine dose metrics for {task_name} s={s:g}")
                    target_metrics = _intervention_raw_metrics_from_blob(target_blobs[0])
                    control_metrics_list = [_intervention_raw_metrics_from_blob(blob) for blob in control_blobs]
                    per_s_target_metrics[float(s)] = target_metrics
                    per_s_control_metrics[float(s)] = control_metrics_list
                    accum["control_rows"].extend(
                        _intervention_control_rows_for_dose(cls_name, float(s), dose_control_latents, control_metrics_list)
                    )
                    row = _intervention_assemble_dose_row(cls_name, ctx, float(s), target_metrics, control_metrics_list)
                    ctrl_by_metric = _intervention_metric_lists(control_metrics_list)
                    accum["summary_rows"].append(row)
                    accum["dose_rows_for_plot"].append(row)
                    local_rows.append(row)
                    _intervention_record_metric_rows(accum, row, ctrl_by_metric)
                verdict = _intervention_assemble_dose_verdict(cls_name, ctx, per_s_target_metrics, per_s_control_metrics)
                accum["verdicts"][f"dose_973_{cls_name}"] = verdict
                _intervention_finalize_dose_rows_and_metrics(accum, cls_name, local_rows, verdict)
                continue

            spec = _intervention_named_spec(task_name, ctx)
            cls_name = str(spec["cls"])
            ops = spec["ops"]
            latents = [int(op[0]) for op in ops]
            groups = _intervention_control_groups_for(ctx, latents, set(latents), ctx["ctrl_seed"] + int(spec["seed"]))
            ctrl_ops = _intervention_ops_for_controls(ops, groups)
            matching = [blob for blob in blobs.values() if blob["task_name"] == task_name]
            target_blobs = [blob for blob in matching if blob["role"] == "target"]
            control_blobs = sorted(
                [blob for blob in matching if blob["role"] == "control"],
                key=lambda b: int(b["control_index"]),
            )
            if len(target_blobs) != 1 or len(control_blobs) != ctx["n_controls"]:
                raise RuntimeError(f"incomplete fine named metrics for {task_name}")
            target_metrics = _intervention_raw_metrics_from_blob(target_blobs[0])
            control_metrics_list = [_intervention_raw_metrics_from_blob(blob) for blob in control_blobs]
            ctrl_metrics_by_name = _intervention_metric_lists(control_metrics_list)
            accum["control_rows"].extend(
                _intervention_control_rows_for_named(task_name, cls_name, groups, ctrl_ops, control_metrics_list)
            )
            reference_abs = None
            reference_name = spec.get("reference")
            if reference_name is not None:
                reference_abs = _intervention_reference_m1(ctx, str(reference_name))
            row = _intervention_assemble_named_row(task_name, ctx, target_metrics, control_metrics_list, reference_abs=reference_abs)
            accum["summary_rows"].append(row)
            _intervention_record_metric_rows(accum, row, ctrl_metrics_by_name)
            accum["verdicts"][task_name] = row

        return _intervention_write_summary_artifacts(C, manifest, sdir, _intervention_summary_context(ctx), accum)

    return _run


def _intervention_write_summary_artifacts(
    C: dict[str, Any],
    manifest: Manifest,
    sdir: Path,
    context: dict[str, Any],
    accum: dict[str, Any],
) -> dict[str, Any]:
    _write_csv_rows(sdir / "intervention_metrics.csv", accum["metric_rows"])
    _write_csv_rows(sdir / "intervention_controls.csv", accum["control_rows"])
    _write_csv_rows(sdir / "intervention_summary_rows.csv", accum["summary_rows"])
    _fig_intervention_heatmap(sdir / "F4_intervention_verdict_heatmap.png", accum["summary_rows"])
    _fig_973_dose(sdir / "F5_973_dose_response.png", accum["dose_rows_for_plot"])

    summary = {
        **context,
        "verdicts": accum["verdicts"],
        "outputs": {
            "metrics_csv": str(sdir / "intervention_metrics.csv"),
            "controls_csv": str(sdir / "intervention_controls.csv"),
            "event_deltas_csv": str(accum["event_path"]),
            "summary_rows_csv": str(sdir / "intervention_summary_rows.csv"),
            "figure_F4": str(sdir / "F4_intervention_verdict_heatmap.png"),
            "figure_F5": str(sdir / "F5_973_dose_response.png"),
        },
    }
    _json_write(sdir / "intervention_summary.json", summary)
    C["intervention"] = summary
    manifest.data["intervention_summary"] = summary
    manifest._flush()
    print(json.dumps(summary, indent=2, default=str), flush=True)
    return summary


def intervention_interventions(C: dict[str, Any], cfg: dict[str, Any], manifest: Manifest) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        ctx = _intervention_setup(C, cfg, manifest, sdir, write_shared_artifacts=True)
        accum = _intervention_empty_accumulator(sdir / "intervention_event_deltas.csv")
        references: dict[str, float] = {}
        for task_name in _intervention_task_names():
            result = _intervention_run_task(task_name, ctx, accum, references=references)
            if task_name in {"zero_640", "zero_195"}:
                references[task_name] = float(result["M1"])
        return _intervention_write_summary_artifacts(C, manifest, sdir, _intervention_summary_context(ctx), accum)

    return _run


def intervention_task_intervention(
    C: dict[str, Any],
    cfg: dict[str, Any],
    manifest: Manifest,
    task_index: int,
) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        task_names = _intervention_task_names()
        if task_index < 0 or task_index >= len(task_names):
            raise RuntimeError(f"--intervention-task-index {task_index} out of range 0..{len(task_names) - 1}")
        task_name = task_names[task_index]
        tasks_dir = sdir / "tasks"
        tasks_dir.mkdir(parents=True, exist_ok=True)
        ctx = _intervention_setup(C, cfg, manifest, sdir, write_shared_artifacts=False)
        event_path = tasks_dir / f"{task_name}_event_deltas.csv"
        accum = _intervention_empty_accumulator(event_path)
        _intervention_run_task(task_name, ctx, accum, independent_references=True)
        _write_csv_rows(tasks_dir / f"{task_name}_metrics.csv", accum["metric_rows"])
        _write_csv_rows(tasks_dir / f"{task_name}_controls.csv", accum["control_rows"])
        result = {
            "task_name": task_name,
            "task_index": task_index,
            "intervention_context": _intervention_summary_context(ctx),
            "summary_rows": accum["summary_rows"],
            "metric_rows": accum["metric_rows"],
            "control_rows": accum["control_rows"],
            "verdicts": accum["verdicts"],
            "dose_rows_for_plot": accum["dose_rows_for_plot"],
            "outputs": {
                "event_deltas_csv": str(event_path),
                "metrics_csv": str(tasks_dir / f"{task_name}_metrics.csv"),
                "controls_csv": str(tasks_dir / f"{task_name}_controls.csv"),
            },
        }
        _json_write(tasks_dir / f"{task_name}.json", result)
        print(json.dumps(result, indent=2, default=str), flush=True)
        return result

    return _run


def _read_csv_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def intervention_aggregation(C: dict[str, Any], cfg: dict[str, Any], manifest: Manifest) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        tasks_dir = sdir / "tasks"
        expected = _intervention_task_names()
        missing = [name for name in expected if not (tasks_dir / f"{name}.json").exists()]
        if missing:
            raise RuntimeError(
                "Intervention aggregation missing expected task JSON files: "
                + ", ".join(str(tasks_dir / f"{name}.json") for name in missing)
            )

        context: dict[str, Any] | None = None
        accum = _intervention_empty_accumulator(sdir / "intervention_event_deltas.csv")
        event_rows: list[dict[str, Any]] = []
        for name in expected:
            blob = json.loads((tasks_dir / f"{name}.json").read_text())
            if context is None:
                context = blob["intervention_context"]
            accum["summary_rows"].extend(blob.get("summary_rows", []))
            accum["metric_rows"].extend(blob.get("metric_rows", []))
            accum["control_rows"].extend(blob.get("control_rows", []))
            accum["dose_rows_for_plot"].extend(blob.get("dose_rows_for_plot", []))
            accum["verdicts"].update(blob.get("verdicts", {}))
            event_csv = Path(str(blob.get("outputs", {}).get("event_deltas_csv", tasks_dir / f"{name}_event_deltas.csv")))
            event_rows.extend(_read_csv_rows(event_csv))

        if context is None:
            raise RuntimeError("Intervention aggregation found no task context")
        _write_csv_rows(accum["event_path"], event_rows)
        return _intervention_write_summary_artifacts(C, manifest, sdir, context, accum)

    return _run


# ---------------------------------------------------------------------------
# Verdict decision tree
# ---------------------------------------------------------------------------

def step4_verdict(C: dict[str, Any], manifest: Manifest) -> Callable[[Path], dict[str, Any]]:
    def _run(sdir: Path) -> dict[str, Any]:
        verdict = _build_step4_verdict(C)
        _json_write(sdir / "step4_verdict.json", verdict)

        if verdict.get("status") == "skipped":
            manifest.data["step4_verdict_branch"] = "skipped"
            manifest.data["step4_verdict_reason"] = verdict.get("reason", "")
            manifest._flush()
            print(f"[step4] skipped: {verdict.get('reason', '')}", flush=True)
            return verdict

        branch = str(verdict["branch"])
        evidence = str(verdict["evidence"])
        manifest.data["step4_verdict_branch"] = branch
        manifest.data["step4_verdict_evidence"] = evidence
        manifest._flush()
        print(f"[step4] branch={branch}", flush=True)
        print(f"[step4] evidence: {evidence}", flush=True)
        C["step4"] = verdict
        return verdict

    return _run


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

FULL_STAGE_ORDER = [
    "caches",
    "sanity",
    "training_train",
    "readout_span_analysis",
    "intervention_interventions",
    "step4_verdict",
]


def _parse_step_list(value: str) -> set[str]:
    steps = {part.strip() for part in value.split(",") if part.strip()}
    unknown = sorted(steps - set(FULL_STAGE_ORDER))
    if unknown:
        raise SystemExit(f"Unknown --steps value(s): {', '.join(unknown)}")
    return steps


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _load_training_checkpoints_from_disk(C: dict[str, Any], out_dir: Path) -> None:
    checkpoints = C.setdefault("checkpoints", {})
    u_mlp = out_dir / "training_train" / "u_mlp.pt"
    u_lin = out_dir / "training_train" / "u_lin_ridge.npz"
    if u_mlp.exists() and checkpoints.get("u_mlp") is None:
        checkpoints["u_mlp"] = u_mlp
    if u_lin.exists() and checkpoints.get("u_lin") is None:
        checkpoints["u_lin"] = u_lin


def _load_prior_step_summaries_from_disk(C: dict[str, Any], out_dir: Path) -> None:
    for key, rel in (
        ("training", Path("training_train") / "summary.json"),
        ("readout_span", Path("readout_span_analysis") / "summary.json"),
        ("intervention", Path("intervention_interventions") / "intervention_summary.json"),
    ):
        if C.get(key) is None:
            payload = _load_json_if_exists(out_dir / rel)
            if payload is not None:
                C[key] = payload


def _finish_manifest(manifest: Manifest, out_dir: Path) -> None:
    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest._flush()
    done = [k for k, v in manifest.data["steps"].items() if v.get("status") == "done"]
    failed = [k for k, v in manifest.data["steps"].items() if v.get("status") == "failed"]
    print(json.dumps({"done": done, "failed": failed, "out_dir": str(out_dir)}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--steps", default=",".join(FULL_STAGE_ORDER))
    intervention_mode = ap.add_mutually_exclusive_group()
    intervention_mode.add_argument("--intervention-task-index", type=int, default=None)
    intervention_mode.add_argument("--intervention-run-index", type=int, default=None)
    intervention_mode.add_argument("--intervention-aggregation", action="store_true")
    intervention_mode.add_argument("--intervention-fine-aggregation", action="store_true")
    args = ap.parse_args()

    from nu_foundation_model_sae.io import load_config
    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(out_dir / "manifest.json")
    print(f"Output: {out_dir}", flush=True)
    requested = _parse_step_list(args.steps)

    # Caches are the one hard dependency: guard them, and if they fail entirely
    # each step also fails safe (and is recorded) rather than aborting.
    C = run_step("caches", lambda sdir: build_caches(cfg, out_dir, manifest), manifest, out_dir) if requested else None
    if C is None:
        manifest.set_step("ALL", "aborted", reason="cache build failed; see caches/FAILED.txt")
        print("Cache build failed; steps cannot run. Manifest recorded.", flush=True)
        return

    later_requested = bool(requested - {"caches", "sanity"})
    if (
        "sanity" in requested
        or later_requested
        or args.intervention_task_index is not None
        or args.intervention_run_index is not None
        or args.intervention_aggregation
        or args.intervention_fine_aggregation
    ):
        run_step("sanity", lambda sdir: sanity_checks(cfg, C, manifest), manifest, out_dir)

    if args.intervention_task_index is not None:
        _load_training_checkpoints_from_disk(C, out_dir)
        run_step("intervention_interventions", intervention_task_intervention(C, cfg, manifest, args.intervention_task_index), manifest, out_dir)
        _finish_manifest(manifest, out_dir)
        return

    if args.intervention_run_index is not None:
        _load_training_checkpoints_from_disk(C, out_dir)
        run_step("intervention_interventions", intervention_fine_run(C, cfg, manifest, args.intervention_run_index), manifest, out_dir)
        _finish_manifest(manifest, out_dir)
        return

    if args.intervention_aggregation:
        run_step("intervention_interventions", intervention_aggregation(C, cfg, manifest), manifest, out_dir)
        _finish_manifest(manifest, out_dir)
        return

    if args.intervention_fine_aggregation:
        _load_training_checkpoints_from_disk(C, out_dir)
        run_step("intervention_interventions", intervention_fine_aggregation(C, cfg, manifest), manifest, out_dir)
        _finish_manifest(manifest, out_dir)
        return

    if "training_train" in requested:
        run_step("training_train", training_train(C, cfg, manifest), manifest, out_dir)

    if "readout_span_analysis" in requested:
        if "training_train" not in requested:
            _load_training_checkpoints_from_disk(C, out_dir)
        run_step("readout_span_analysis", readout_span_analysis(C, cfg, manifest), manifest, out_dir)

    if "intervention_interventions" in requested:
        if "training_train" not in requested:
            _load_training_checkpoints_from_disk(C, out_dir)
        run_step("intervention_interventions", intervention_interventions(C, cfg, manifest), manifest, out_dir)

    if "step4_verdict" in requested:
        _load_prior_step_summaries_from_disk(C, out_dir)
        run_step("step4_verdict", step4_verdict(C, manifest), manifest, out_dir)

    _finish_manifest(manifest, out_dir)


if __name__ == "__main__":
    main()
