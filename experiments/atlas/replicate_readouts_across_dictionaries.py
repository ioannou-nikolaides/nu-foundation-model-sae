#!/usr/bin/env python
"""Cross-seed replication of headline clean/auxiliary SAE latents.

This is a thin orchestration layer over the existing concept-validation pieces:
isolation rankings, feature-validation matched controls, and single-latent SAE
causal ablations. It adds seed looping, decoder-cosine analog matching, f_aux
landscape counts, and cross-seed summary/report outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.direction_head.remove_latent_families import _advance_icecube_dataset_rng
from experiments.atlas.validate_readouts import (
    collect_activations_and_aux_metrics,
    encode_sae,
    load_sae,
    rank_latents,
    resolve_device,
)
from nu_foundation_model_sae.concept_validation.feature_validation import validate_feature_arrays
from nu_foundation_model_sae.concept_validation.interventions import (
    ablate_latent,
    select_control_latents,
)
from nu_foundation_model_sae.concept_validation.matching import matching_schemes
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import (
    angular_error_deg,
    build_directional_head,
    collect_fidelity_set,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


SEED1_LATENTS = {"clean_primary": 640, "clean_secondary": 1006, "auxiliary": 195}


def _read_csv_one(path: Path) -> dict[str, str]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else {}


def _collect_fidelity_aux_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], 512):
        xb = fid_x[start:start + 512].cpu().numpy()
        lb = fid_l[start:start + 512].cpu().numpy()
        for key, value in batch_auxiliary_metrics(xb, lb, y=None).items():
            parts.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


@torch.no_grad()
def collect_fid_latents(
    backbone: torch.nn.Module,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    sae: Any,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    layer: int,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    acts: list[torch.Tensor] = []
    for start in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[start:start + batch_size].to(device)
        lb = fid_l[start:start + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            cls_stack = cache.residual_stack(token_idx=0).cpu()
        acts.append(cls_stack[layer])
    return encode_sae(sae, torch.cat(acts, dim=0).float(), mu, sigma, device, batch_size)


def concept_specs() -> dict[str, dict[str, Any]]:
    common_controls = {
        "match_on": ["n_pulses", "total_charge", "zenith"],
        "optional_match_on": ["azimuth", "n_non_aux"],
        "random_seed": 123,
        "quantile_bins": 8,
        "min_per_class_per_bin": 5,
    }
    artifact_checks = {
        "variables": [
            "f_aux", "q_aux", "n_pulses", "total_charge", "zenith", "azimuth",
            "n_aux", "n_non_aux", "angular_error", "padding_fraction", "original_n_pulses",
        ],
        "prespecified_length_checks": [127],
        "n_pulses_bins": [[0, 32], [33, 64], [65, 96], [97, 127]],
    }
    return {
        "clean": {
            "concept_name": "clean_dominated",
            "positive_class": {"name": "clean_f05_q05", "cuts": {"f_aux_max": 0.05, "q_aux_max": 0.05}},
            "negative_class": {"name": "auxiliary_dominated_auxiliary_fraction_80_auxiliary_charge_fraction_80", "cuts": {"f_aux_min": 0.80, "q_aux_min": 0.80}},
            "isolation_concept": {
                "positive": {"name": "clean_f05_q05", "f_aux_max": 0.05, "q_aux_max": 0.05},
                "negative": {"name": "auxiliary_dominated_auxiliary_fraction_80_auxiliary_charge_fraction_80", "f_aux_min": 0.80, "q_aux_min": 0.80},
                "strongly_noisy_f_aux_min": 0.80,
            },
            "controls": common_controls,
            "artifact_checks": artifact_checks,
            "success_min_test_auroc": 0.85,
            "causal_positive_subset": "clean_f05_q05",
            "causal_negative_subset": "auxiliary_dominated_auxiliary_fraction_80_auxiliary_charge_fraction_80",
        },
        "auxiliary": {
            "concept_name": "auxiliary_dominated_dominated",
            "positive_class": {"name": "auxiliary_dominated_f90_auxiliary_charge_fraction_80", "cuts": {"f_aux_min": 0.90, "q_aux_min": 0.80}},
            "negative_class": {"name": "clean_f05_q05", "cuts": {"f_aux_max": 0.05, "q_aux_max": 0.05}},
            "isolation_concept": {
                "positive": {"name": "auxiliary_dominated_f90_auxiliary_charge_fraction_80", "f_aux_min": 0.90, "q_aux_min": 0.80},
                "negative": {"name": "clean_f05_q05", "f_aux_max": 0.05, "q_aux_max": 0.05},
                "strongly_noisy_f_aux_min": 0.90,
            },
            "controls": common_controls,
            "artifact_checks": artifact_checks,
            "success_min_test_auroc": 0.75,
            "causal_positive_subset": "auxiliary_dominated_f90_auxiliary_charge_fraction_80",
            "causal_negative_subset": "clean_f05_q05",
        },
    }


def isolation_cfg(base_cfg: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    return {
        **base_cfg,
        "concept_name": spec["concept_name"],
        "concept": spec["isolation_concept"],
        "ranking": {
            "top_latents": 20,
            "top_events_per_latent": 50,
            "enrichment_quantiles": [0.01, 0.05, 0.10],
            "min_raw_auroc": 0.75,
            "min_control_auroc": 0.65,
            "min_top1_enrichment": 3.0,
        },
        "controls": {
            "enabled": True,
            "random_seed": 123,
            "quantile_bins": 8,
            "min_per_class_per_bin": 5,
            "specs": {
                "n_pulses": ["n_pulses"],
                "total_charge": ["total_charge"],
                "zenith": ["zenith"],
                "n_non_aux": ["n_non_aux"],
                "size_charge": ["n_pulses", "total_charge"],
                "size_charge_zenith": ["n_pulses", "total_charge", "zenith"],
            },
        },
    }


def validation_cfg(base_cfg: dict[str, Any], spec: dict[str, Any], latent: int, out_dir: Path) -> dict[str, Any]:
    return {
        **base_cfg,
        "experiment_name": f"cross_seed_latent_{latent}_{spec['concept_name']}",
        "latent_id": int(latent),
        "concept_name": spec["concept_name"],
        "positive_class": spec["positive_class"],
        "negative_class": spec["negative_class"],
        "controls": spec["controls"],
        "artifact_checks": spec["artifact_checks"],
        "top_event_inspection": {"top_k": [50, 100]},
        "bootstrap": {"enabled": True, "n_bootstrap": 1000, "random_seed": 123},
        "causal_ablation": {"enabled": False},
        "thresholds": {"min_survival_auroc": 0.75},
        "plots": {"enabled": False},
        "paths": {**base_cfg["paths"], "output_dir": str(out_dir)},
    }


def metric_masks(metrics: dict[str, np.ndarray], spec: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts

    return (
        mask_from_cuts(metrics, spec["positive_class"]["cuts"]),
        mask_from_cuts(metrics, spec["negative_class"]["cuts"]),
    )


def matched_evaluable_pass(matched_rows: list[dict[str, Any]]) -> tuple[bool, float, int, str]:
    evaluable = [r for r in matched_rows if int(r.get("n_matched_pairs", 0)) > 0 and math.isfinite(float(r.get("auroc", float("nan"))))]
    if not evaluable:
        return False, float("nan"), 0, ""
    min_ctrl = min(float(r["auroc"]) for r in evaluable)
    return all(bool(r["survives"]) for r in evaluable), min_ctrl, len(evaluable), ",".join(r["scheme"] for r in evaluable)


def _control_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "max": float("nan")}
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": float(finite.std(ddof=0)),
        "max": float(finite.max()),
    }


def _z(target: float, controls: list[float]) -> float:
    arr = np.asarray(controls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    std = float(arr.std(ddof=0))
    if std <= 0:
        return float("inf") if target > float(arr.mean()) else float("nan")
    return (target - float(arr.mean())) / std


def causal_single_latent(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_truths: torch.Tensor,
    fid_base: torch.Tensor,
    fid_aux_metrics: dict[str, np.ndarray],
    z_causal: np.ndarray,
    latent: int,
    spec: dict[str, Any],
    device: torch.device,
    batch_size: int,
    out_path: Path,
) -> dict[str, Any]:
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts

    pos_name = spec["causal_positive_subset"]
    neg_name = spec["causal_negative_subset"]
    masks = {
        pos_name: mask_from_cuts(fid_aux_metrics, spec["positive_class"]["cuts"]),
        neg_name: mask_from_cuts(fid_aux_metrics, spec["negative_class"]["cuts"]),
        "all_events": np.ones(fid_x.shape[0], dtype=bool),
    }
    baseline_err = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()

    def rows_for(delta: np.ndarray, shift: np.ndarray, ablation_type: str, ablated_latent: int) -> list[dict[str, Any]]:
        out = []
        for subset, mask in masks.items():
            vals = delta[mask]
            out.append({
                "ablated_latent": int(ablated_latent),
                "ablation_type": ablation_type,
                "subset": subset,
                "n_events": int(mask.sum()),
                "mean_baseline_ang_err": float(np.mean(baseline_err[mask])) if mask.any() else float("nan"),
                "mean_ablated_ang_err": float(np.mean(baseline_err[mask] + vals)) if mask.any() else float("nan"),
                "mean_delta_ang_err": float(np.mean(vals)) if vals.size else float("nan"),
                "mean_prediction_shift": float(np.mean(shift[mask])) if mask.any() else float("nan"),
                "delta_p95": float(np.percentile(vals, 95)) if vals.size else float("nan"),
                "delta_p99": float(np.percentile(vals, 99)) if vals.size else float("nan"),
                "frac_delta_gt5": float(np.mean(vals > 5.0)) if vals.size else float("nan"),
            })
        return out

    rows: list[dict[str, Any]] = []
    delta_t, shift_t = ablate_latent(
        backbone, head_model, sae, layer, mu, sigma,
        fid_x, fid_l, fid_base, fid_truths,
        latent, "zero", device, batch_size,
    )
    rows.extend(rows_for(delta_t, shift_t, "target", latent))

    control_ids = select_control_latents(z_causal, latent, 20, "matched_firing_rate")
    ctrl_pos: list[float] = []
    ctrl_diff: list[float] = []
    for cid in control_ids:
        delta_c, shift_c = ablate_latent(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x, fid_l, fid_base, fid_truths,
            int(cid), "zero", device, batch_size,
        )
        rows.extend(rows_for(delta_c, shift_c, "control", int(cid)))
        pos_delta = float(np.mean(delta_c[masks[pos_name]]))
        neg_delta = float(np.mean(delta_c[masks[neg_name]]))
        ctrl_pos.append(pos_delta)
        ctrl_diff.append(pos_delta - neg_delta)

    target_pos = float(np.mean(delta_t[masks[pos_name]]))
    target_neg = float(np.mean(delta_t[masks[neg_name]]))
    target_diff = target_pos - target_neg
    z_pos = _z(target_pos, ctrl_pos)
    z_diff = _z(target_diff, ctrl_diff)
    concept_causal = bool(target_pos >= 0.05 and z_pos >= 2.0 and target_diff > 0 and z_diff >= 2.0)
    if concept_causal:
        verdict = "concept-causal"
    elif target_diff <= 0 or target_pos < target_neg:
        verdict = "anti-selective-or-null"
    else:
        verdict = "null"
    summary = {
        "ablated_latent": int(latent),
        "ablation_type": "summary",
        "subset": "summary",
        "n_events": int(fid_x.shape[0]),
        "target_delta_positive": target_pos,
        "target_delta_negative": target_neg,
        "target_selectivity_delta": target_diff,
        "z_positive_vs_controls": z_pos,
        "z_selectivity_vs_controls": z_diff,
        "control_positive_mean": _control_stats(ctrl_pos)["mean"],
        "control_positive_median": _control_stats(ctrl_pos)["median"],
        "control_positive_std": _control_stats(ctrl_pos)["std"],
        "control_positive_max": _control_stats(ctrl_pos)["max"],
        "status": verdict,
        "concept_causal": concept_causal,
        "control_latents": " ".join(map(str, control_ids)),
    }
    rows.append(summary)
    write_csv(out_path, rows)
    return summary


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        idx = np.flatnonzero(inv == group)
        ranks[idx] = ranks[idx].mean()
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3:
        return float("nan")
    rx = _rankdata(x[finite])
    ry = _rankdata(y[finite])
    if float(np.std(rx)) == 0.0 or float(np.std(ry)) == 0.0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def f_aux_landscape_counts(z_dev: np.ndarray, metrics_dev: dict[str, np.ndarray], n_bins: int = 10) -> tuple[int, int, np.ndarray]:
    f_aux = metrics_dev["f_aux"]
    qs = np.unique(np.quantile(f_aux[np.isfinite(f_aux)], np.linspace(0, 1, n_bins + 1)))
    codes = np.digitize(f_aux, qs[1:-1], right=True) if len(qs) > 2 else np.zeros_like(f_aux, dtype=int)
    centers = np.array([float(np.mean(f_aux[codes == b])) if np.any(codes == b) else float("nan") for b in range(n_bins)])
    means = np.full((n_bins, z_dev.shape[1]), np.nan, dtype=np.float64)
    for b in range(n_bins):
        mask = codes == b
        if mask.any():
            means[b] = z_dev[mask].mean(axis=0)
    ams = np.array([_spearman(centers, means[:, j]) for j in range(z_dev.shape[1])])
    return int(np.sum(ams <= -0.85)), int(np.sum(ams >= 0.85)), ams


def decoder_matrix_in_seed1_frame(sae: Any, sigma: torch.Tensor, seed1_sigma: torch.Tensor) -> np.ndarray:
    dec = sae.decoder.weight.detach().cpu().numpy().astype(np.float64)  # (input_dim, hidden_dim)
    sig = sigma.detach().cpu().numpy().astype(np.float64).reshape(-1, 1)
    sig1 = seed1_sigma.detach().cpu().numpy().astype(np.float64).reshape(-1, 1)
    return dec * (sig / np.maximum(sig1, 1e-12))


def cosine_best(seed_dec: np.ndarray, seed1_dec: np.ndarray, seed1_latent: int) -> tuple[int, float]:
    target = seed1_dec[:, seed1_latent]
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    mat = seed_dec / np.maximum(np.linalg.norm(seed_dec, axis=0, keepdims=True), 1e-12)
    sims = target @ mat
    idx = int(np.argmax(sims))
    return idx, float(sims[idx])


def functional_candidates(rows: list[dict[str, Any]], contrast: str) -> list[dict[str, Any]]:
    surv = [r for r in rows if bool(r.get("survives_controls", False))]
    if contrast == "clean":
        return surv[:2]
    return surv[:1]


def write_markdown_report(out_dir: Path, summary_rows: list[dict[str, Any]], seed_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Cross-Seed Replication of Headline SAE Latents",
        "",
        "SAE architecture: exp=4, k=16, L8 CLS. Discovery uses `concept_dev`, held-out",
        "validation uses `concept_test`, and causal ablation uses the historical 8,192-event",
        "`causal_test` sample needed to reproduce the published numbers.",
        "",
        "## Seed Checkpoints",
        "",
        "| display seed | checkpoint seed | dead latents | val R2 raw | fidelity recovered | checkpoint |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in seed_rows:
        lines.append(
            f"| {row['display_seed']} | {row['checkpoint_seed']} | {row['dead_latents']} | "
            f"{float(row['val_r2_raw']):.5f} | {float(row['fid_recovered']):.5f} | `{row['checkpoint']}` |"
        )
    lines += [
        "",
        "## Summary",
        "",
        "| display seed | contrast | role | functional latent | test AUROC | min ctrl AUROC | causal Δ+ | causal verdict | geom best | geom cosine | same? | landscape clean/aux | replicated? |",
        "|---:|---|---|---:|---:|---:|---:|---|---:|---:|:---:|---:|:---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['display_seed']} | {row['contrast']} | {row['role']} | {row['analog_latent']} | "
            f"{float(row['test_auroc']):.3f} | {float(row['min_ctrl_auroc']):.3f} | "
            f"{float(row['causal_delta_positive']):.4f} | {row['causal_verdict']} | "
            f"{row['geom_best_latent']} | {float(row['geom_best_cosine']):.3f} | "
            f"{row['functional_equals_geometric']} | {row['clean_monotonic_count']}/{row['aux_monotonic_count']} | "
            f"{row['replicated']} |"
        )
    lines += [
        "",
        "## Frozen Criteria",
        "",
        "- Clean replication: held-out AUROC >= 0.85, all evaluable matched-control schemes survive, causal ablation is not concept-causal.",
        "- Auxiliary replication: held-out AUROC >= 0.75, all evaluable matched-control schemes survive, causal ablation is null or anti-causal.",
        "- Landscape replication: at least 100 f_aux-clean-monotonic and at least 100 f_aux-auxiliary-monotonic latents at |ams| >= 0.85.",
        "",
        "Rows for secondary clean latents are reported for analog tracking but do not by themselves determine the per-seed clean replication criterion.",
    ]
    (out_dir / "cross_seed_report.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seeds", default=None, help="Comma-separated display_seed values from config.")
    parser.add_argument("--skip-seed1-sanity", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    layer = int(cfg["activations"].get("layer", 8))
    seed = int(cfg.get("random_seed", cfg["activations"].get("random_seed", 123)))
    out_dir = args.output_dir or cfg["paths"]["output_dir"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seed_entries = cfg["seeds"]
    if args.seeds:
        selected = {int(x.strip()) for x in args.seeds.split(",") if x.strip()}
        seed_entries = [s for s in seed_entries if int(s["display_seed"]) in selected]
    if not seed_entries:
        raise SystemExit("No seeds selected.")

    print(f"Device: {device}")
    print(f"Output: {out_dir}")
    print(f"Seeds: {[s['display_seed'] for s in seed_entries]}")

    base_cfg = {
        **cfg,
        "paths": cfg["paths"],
        "activations": cfg["activations"],
        "plots": {"enabled": False},
    }
    np.random.seed(seed)
    torch.manual_seed(seed)
    backbone = load_polarbert_model(
        Path(cfg["paths"]["checkpoint"]),
        cfg,
        device,
        cfg.get("checkpoint_kind", "auto"),
    )
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found; causal ablation unavailable.")

    # Collect split activations once; SAE encoding is per checkpoint.
    split_tensors: dict[str, tuple[torch.Tensor, dict[str, np.ndarray]]] = {}
    for split in ("concept_dev", "concept_test"):
        start, end = resolve_split(split)
        np.random.seed(seed)
        torch.manual_seed(seed)
        print(f"Collecting {split} activations [{start},{end})...")
        acts, metrics = collect_activations_and_aux_metrics(
            backbone, Path(cfg["paths"]["data_dir"]), layer, None, batch_size, device, start=start, end=end,
        )
        split_tensors[split] = (acts, metrics)

    # Reproduce the historical causal sample used by validate_feature.py.
    c_start, c_end = resolve_split("causal_test")
    causal_n = int(cfg["causal_ablation"].get("n_events", 8192))
    np.random.seed(seed)
    replay_split = cfg["causal_ablation"].get("rng_replay_advance_split")
    if replay_split:
        r_start, r_end = resolve_split(str(replay_split))
        _advance_icecube_dataset_rng(Path(cfg["paths"]["data_dir"]), r_start, r_end, batch_size)
    print(f"Collecting causal fidelity sample n={causal_n} from causal_test...")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
        head, Path(cfg["paths"]["data_dir"]), causal_n, batch_size, device, start=c_start, end=c_end,
    )
    fid_aux = _collect_fidelity_aux_metrics(fid_x, fid_l)

    specs = concept_specs()
    seed1_entry = next((s for s in seed_entries if int(s["display_seed"]) == 1), None)
    if seed1_entry is None and not args.skip_seed1_sanity:
        raise SystemExit("Seed1 must be selected unless --skip-seed1-sanity is set.")

    loaded: dict[int, dict[str, Any]] = {}
    seed_rows: list[dict[str, Any]] = []
    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        ckpt_path = Path(entry["checkpoint"])
        sae, mu, sigma, ckpt = load_sae(ckpt_path, device)
        metrics_row = _read_csv_one(Path(entry["metrics_csv"])) if entry.get("metrics_csv") else {}
        dead = int(float(metrics_row.get("dead_latents", 0)))
        seed_rows.append({
            "display_seed": display_seed,
            "checkpoint_seed": int(entry["checkpoint_seed"]),
            "dead_latents": dead,
            "val_r2_raw": float(metrics_row.get("val_r2_raw", float("nan"))),
            "fid_recovered": float(metrics_row.get("fid_recovered", float("nan"))),
            "checkpoint": str(ckpt_path),
        })
        if dead != 0:
            raise SystemExit(f"Seed {display_seed} checkpoint has {dead} dead latents.")
        loaded[display_seed] = {"entry": entry, "sae": sae, "mu": mu, "sigma": sigma, "ckpt": ckpt}

    seed1 = loaded[1]
    seed1_dec = decoder_matrix_in_seed1_frame(seed1["sae"], seed1["sigma"], seed1["sigma"])

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []

    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        seed_dir = out_dir / f"seed_{display_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        obj = loaded[display_seed]
        sae, mu, sigma = obj["sae"], obj["mu"], obj["sigma"]
        print(f"\n=== Seed {display_seed} (checkpoint seed {entry['checkpoint_seed']}) ===")

        z_by_split: dict[str, np.ndarray] = {}
        for split, (acts, _metrics) in split_tensors.items():
            z_by_split[split] = encode_sae(sae, acts, mu, sigma, device, batch_size)
        clean_count, aux_count, ams = f_aux_landscape_counts(z_by_split["concept_dev"], split_tensors["concept_dev"][1])
        write_csv(seed_dir / "f_aux_response_scores.csv", [
            {"latent": i, "aux_monotonic_score": float(v)}
            for i, v in enumerate(ams)
        ])
        z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)

        seed_dec = decoder_matrix_in_seed1_frame(sae, sigma, seed1["sigma"])

        contrast_candidates: dict[str, list[dict[str, Any]]] = {}
        isolation_by_contrast: dict[str, list[dict[str, Any]]] = {}
        for contrast, spec in specs.items():
            cdir = seed_dir / contrast
            cdir.mkdir(parents=True, exist_ok=True)
            iso_cfg = isolation_cfg(base_cfg, spec)
            iso_rows, iso_controls = rank_latents(z_by_split["concept_dev"], split_tensors["concept_dev"][1], iso_cfg)
            isolation_by_contrast[contrast] = iso_rows
            write_csv(cdir / "isolation_latent_rankings.csv", iso_rows)
            write_csv(cdir / "isolation_matched_controls.csv", iso_controls)
            contrast_candidates[contrast] = functional_candidates(iso_rows, contrast)

        analog_plan: list[tuple[str, str, int, int | None]] = []
        clean_cands = contrast_candidates["clean"]
        analog_plan.append(("clean", "clean_primary", SEED1_LATENTS["clean_primary"], int(clean_cands[0]["latent"]) if clean_cands else None))
        analog_plan.append(("clean", "clean_secondary", SEED1_LATENTS["clean_secondary"], int(clean_cands[1]["latent"]) if len(clean_cands) > 1 else None))
        aux_cands = contrast_candidates["auxiliary"]
        analog_plan.append(("auxiliary", "auxiliary", SEED1_LATENTS["auxiliary"], int(aux_cands[0]["latent"]) if aux_cands else None))

        for contrast, role, seed1_latent, latent in analog_plan:
            spec = specs[contrast]
            geom_best, geom_cos = cosine_best(seed_dec, seed1_dec, seed1_latent)
            func_cos = float("nan")
            if latent is not None:
                target = seed1_dec[:, seed1_latent]
                a = target / max(float(np.linalg.norm(target)), 1e-12)
                b = seed_dec[:, latent] / max(float(np.linalg.norm(seed_dec[:, latent])), 1e-12)
                func_cos = float(a @ b)

            if latent is None:
                row = {
                    "display_seed": display_seed, "checkpoint_seed": int(entry["checkpoint_seed"]),
                    "contrast": contrast, "role": role, "analog_latent": "",
                    "dev_auroc": float("nan"), "test_auroc": float("nan"),
                    "min_ctrl_auroc": float("nan"), "top1_enrichment": float("nan"),
                    "firing_rate": float("nan"), "decoder_cosine_to_seed1_analog": func_cos,
                    "geom_best_latent": geom_best, "geom_best_cosine": geom_cos,
                    "functional_equals_geometric": False,
                    "causal_delta_positive": float("nan"), "causal_verdict": "missing",
                    "clean_monotonic_count": clean_count, "aux_monotonic_count": aux_count,
                    "landscape_bimodal": bool(clean_count >= 100 and aux_count >= 100),
                    "replicated": False,
                }
                summary_rows.append(row)
                continue

            latent_dir = seed_dir / contrast / f"latent_{latent}_{role}"
            vcfg = validation_cfg(base_cfg, spec, latent, latent_dir)
            result = validate_feature_arrays(
                z_by_split["concept_test"],
                split_tensors["concept_test"][1],
                vcfg,
                latent_dir,
                model_components=None,
            )
            assoc = result["association"]
            matched_ok, min_ctrl, n_eval, eval_schemes = matched_evaluable_pass(result["matched_controls"])
            causal_summary = causal_single_latent(
                backbone, head, sae, layer, mu, sigma,
                fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal,
                latent, spec, device, batch_size, latent_dir / "causal_ablation.csv",
            )
            iso_row = next(r for r in isolation_by_contrast[contrast] if int(r["latent"]) == latent)
            is_concept_causal = bool(causal_summary["concept_causal"])
            if contrast == "clean" and role == "clean_primary":
                replicated = bool(
                    float(assoc["auroc"]) >= spec["success_min_test_auroc"]
                    and matched_ok
                    and not is_concept_causal
                    and clean_count >= 100 and aux_count >= 100
                )
            elif contrast == "auxiliary":
                replicated = bool(
                    float(assoc["auroc"]) >= spec["success_min_test_auroc"]
                    and matched_ok
                    and not is_concept_causal
                    and clean_count >= 100 and aux_count >= 100
                )
            else:
                replicated = bool(not is_concept_causal)

            row = {
                "display_seed": display_seed,
                "checkpoint_seed": int(entry["checkpoint_seed"]),
                "contrast": contrast,
                "role": role,
                "analog_latent": int(latent),
                "dev_auroc": float(iso_row["auroc"]),
                "dev_min_control_auroc": float(iso_row["min_control_auroc"]),
                "test_auroc": float(assoc["auroc"]),
                "min_ctrl_auroc": min_ctrl,
                "n_evaluable_control_schemes": n_eval,
                "evaluable_control_schemes": eval_schemes,
                "matched_controls_all_evaluable_survive": matched_ok,
                "top1_enrichment": float(assoc.get("top1_enrichment", float("nan"))),
                "firing_rate": float(assoc["firing_rate"]),
                "decoder_cosine_to_seed1_analog": func_cos,
                "geom_best_latent": geom_best,
                "geom_best_cosine": geom_cos,
                "functional_equals_geometric": bool(int(latent) == int(geom_best)),
                "causal_delta_positive": float(causal_summary["target_delta_positive"]),
                "causal_delta_negative": float(causal_summary["target_delta_negative"]),
                "causal_z_positive": float(causal_summary["z_positive_vs_controls"]),
                "causal_z_selectivity": float(causal_summary["z_selectivity_vs_controls"]),
                "causal_verdict": str(causal_summary["status"]),
                "clean_monotonic_count": clean_count,
                "aux_monotonic_count": aux_count,
                "landscape_bimodal": bool(clean_count >= 100 and aux_count >= 100),
                "replicated": replicated,
            }
            summary_rows.append(row)
            detail_rows.append({**row, "validation_dir": str(latent_dir)})

        write_json(seed_dir / "seed_summary.json", {"summary_rows": [r for r in summary_rows if r["display_seed"] == display_seed]})

        if display_seed == 1 and not args.skip_seed1_sanity:
            by_key = {(r["contrast"], r["role"]): r for r in summary_rows if r["display_seed"] == 1}
            checks = [
                ("clean", "clean_primary", 640, 0.913, 0.911, 0.057),
                ("auxiliary", "auxiliary", 195, None, 0.840, 0.156),
            ]
            for contrast, role, expected_latent, expected_dev, expected_test, expected_delta in checks:
                r = by_key[(contrast, role)]
                if int(r["analog_latent"]) != expected_latent:
                    raise SystemExit(f"Seed1 sanity failed: {role} latent {r['analog_latent']} != {expected_latent}")
                if expected_dev is not None and abs(float(r["dev_auroc"]) - expected_dev) > 0.01:
                    raise SystemExit(f"Seed1 sanity failed: {role} dev AUROC {r['dev_auroc']} != {expected_dev}")
                if abs(float(r["test_auroc"]) - expected_test) > 0.01:
                    raise SystemExit(f"Seed1 sanity failed: {role} test AUROC {r['test_auroc']} != {expected_test}")
                if abs(float(r["causal_delta_positive"]) - expected_delta) > 0.01:
                    raise SystemExit(f"Seed1 sanity failed: {role} causal {r['causal_delta_positive']} != {expected_delta}")
            print("Seed1 sanity checks passed.")

    write_csv(out_dir / "cross_seed_summary.csv", summary_rows)
    write_csv(out_dir / "seed_checkpoint_summary.csv", seed_rows)
    write_json(out_dir / "metadata.json", {"cfg": cfg, "seed_rows": seed_rows})
    write_markdown_report(out_dir, summary_rows, seed_rows)
    print(json.dumps({"out_dir": str(out_dir), "rows": len(summary_rows)}, indent=2))


if __name__ == "__main__":
    main()
