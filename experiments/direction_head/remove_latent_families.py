#!/usr/bin/env python
"""Family-level removal of SAE latents on the held-out causal split (Appendix C.1).

Removes (zeroes) groups of latents (clean-pair, clean-family, auxiliary-pair, auxiliary-family,
clean-core) jointly with the `ablate_group` intervention primitive and compares the shift in
the direction head's angular error (Delta+ on the positive class, Delta- on the negative class,
selectivity Delta+ - Delta-) with firing-rate-decile-matched control sets of the same size.

Inputs: a YAML config (see configs/family_removal.yaml) giving the polarbert checkpoint, the
dictionary checkpoint, and the atlas response scores. Outputs: results.csv, verdicts.json,
metadata.json and summary.md in the output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any


import numpy as np
import torch

from experiments.atlas.validate_readouts import (
    encode_sae,
    load_sae,
    resolve_device,
)
from nu_foundation_model_sae.concept_validation.interventions import ablate_group, ablate_latent
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import (
    angular_error_deg,
    build_directional_head,
    collect_fidelity_set,
    fidelity_metrics,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


def resolve_output_dir(paths: dict[str, Any], override: Path | None) -> Path:
    out = override if override is not None else Path(paths["output_dir"])
    if paths.get("timestamp_subdir", False) and override is None:
        out = out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _float(row: dict[str, str], *names: str, default: float | None = None) -> float:
    for name in names:
        value = row.get(name)
        if value not in (None, ""):
            return float(value)
    if default is not None:
        return default
    raise KeyError(f"Missing columns {names}")


def _load_response_scores(path: Path) -> dict[int, dict[str, Any]]:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    out: dict[int, dict[str, Any]] = {}
    for row in rows:
        latent = int(row.get("latent", row.get("latent_id", "")))
        out[latent] = {
            "latent": latent,
            "cts": _float(row, "cts", "clean_threshold_score", default=float("nan")),
            "ams": _float(row, "ams", "aux_monotonic_score"),
            "chms": _float(row, "chms", "charge_monotonic_score"),
            "pattern_label": row.get("pattern_label", ""),
        }
        for name in ("firing_rate", "firing"):
            if row.get(name) not in (None, ""):
                out[latent]["profile_firing_rate"] = float(row[name])
                break
    return out


def _load_profile_firing_rates(profile_dir: Path, variable: str) -> dict[int, float]:
    """Weighted overall firing rates from response-profile per-bin stats.

    response_scores.csv may not store the overall firing rate, whereas
    per_bin_stats.csv does. Each event appears in exactly one bin for a given
    variable, so a count-weighted average recovers the overall rate.
    """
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


def _collect_fidelity_aux_metrics(fid_x: torch.Tensor, fid_l: torch.Tensor) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for start in range(0, fid_x.shape[0], 512):
        xb = fid_x[start : start + 512].cpu().numpy()
        lb = fid_l[start : start + 512].cpu().numpy()
        for key, value in batch_auxiliary_metrics(xb, lb, y=None).items():
            parts.setdefault(key, []).append(value)
    return {key: np.concatenate(value) for key, value in parts.items()}


def _advance_icecube_dataset_rng(data_dir: Path, start: int, end: int, batch_size: int) -> None:
    """Advance NumPy RNG exactly like constructing one IceCubeDataset iterator.

    IceCubeDataset randomizes its batch offset/order in __iter__, so the
    single-latent reference checks (which follow a pass over concept_test) require the
    same RNG consumption before collecting the causal check set.
    """
    with (data_dir / "memmap_properties.json").open() as f:
        props = json.load(f)
    n_events = int(props["x"]["shape"][0])
    rand_int = np.random.randint(0, batch_size)
    n_starts = len(range(start + rand_int, end - batch_size + 1, batch_size))
    dummy = np.arange(n_starts)
    np.random.shuffle(dummy)


def build_aux_masks(
    fid_aux: dict[str, np.ndarray],
    cfg: dict[str, Any],
    include_sanity_subsets: bool,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    clean_mask = _mask_from_cuts(fid_aux, cfg["classes"]["clean"]["cuts"])
    auxiliary_dominated_mask = _mask_from_cuts(fid_aux, cfg["classes"]["auxiliary_dominated"]["cuts"])
    masks = {
        "clean_events": clean_mask,
        "auxiliary_dominated_events": auxiliary_dominated_mask,
        "all_events": np.ones(len(clean_mask), dtype=bool),
    }
    if include_sanity_subsets:
        for subset_name, subset_cfg in cfg.get("sanity_checks", {}).get("custom_subsets", {}).items():
            masks[str(subset_name)] = _mask_from_cuts(fid_aux, subset_cfg["cuts"])
    return masks, clean_mask, auxiliary_dominated_mask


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
        xb = fid_x[start : start + batch_size].to(device)
        lb = fid_l[start : start + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            cls_stack = cache.residual_stack(token_idx=0).cpu()
        acts.append(cls_stack[layer])
    return encode_sae(sae, torch.cat(acts, dim=0).float(), mu, sigma, device, batch_size)


def build_family_sets(
    scores: dict[int, dict[str, Any]],
    profile_firing: dict[int, float],
    cfg: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[int, str], dict[str, Any]]:
    family_cfg = cfg.get("family_definitions", {})
    clean_thr = float(family_cfg.get("clean_ams_max", -0.85))
    aux_thr = float(family_cfg.get("aux_ams_min", 0.85))
    clean_core_min = float(family_cfg.get("clean_core_min_firing_rate", 0.05))
    chms_thr = float(family_cfg.get("charge_tracking_chms_min", 0.85))
    explicit_excluded = {int(x) for x in family_cfg.get("explicit_excluded_latents", [973])}

    excluded: dict[int, str] = {}
    for latent, row in scores.items():
        if latent in explicit_excluded:
            excluded[latent] = "explicit charge-tracking dense latent"
        elif row["chms"] >= chms_thr and row["ams"] > clean_thr:
            excluded[latent] = f"charge-tracking dense latent (chms>={chms_thr}, ams>{clean_thr})"

    raw_clean = sorted(latent for latent, row in scores.items() if row["ams"] <= clean_thr)
    clean_family = [latent for latent in raw_clean if latent not in excluded]
    aux_family = sorted(latent for latent, row in scores.items() if row["ams"] >= aux_thr)
    clean_core = [
        latent for latent in clean_family
        if float(profile_firing.get(latent, float("nan"))) >= clean_core_min
    ]

    # clean_pair / aux_pair default to the latents of the reference dictionary (seed 1); a
    # different dictionary seed supplies its own via config.
    aux_extra = [int(x) for x in family_cfg.get("aux_pair_extra_latents", [])]
    aux_pair = sorted(dict.fromkeys([int(x) for x in family_cfg.get("aux_pair_latents", [195])] + aux_extra))
    clean_pair = [int(x) for x in family_cfg.get("clean_pair_latents", [640, 1006])]

    families = [
        {"name": "clean_pair", "concept": "clean", "latents": clean_pair},
        {"name": "clean_family", "concept": "clean", "latents": clean_family},
        {"name": "aux_pair", "concept": "aux", "latents": aux_pair},
        {"name": "aux_family", "concept": "aux", "latents": aux_family},
        {"name": "clean_core", "concept": "clean", "latents": clean_core},
    ]

    info = {
        "raw_clean_family_count": len(raw_clean),
        "clean_family_count_after_exclusion": len(clean_family),
        "aux_family_count": len(aux_family),
        "clean_core_count": len(clean_core),
        "aux_pair_note": (
            "No second auxiliary latent surviving the matched controls is configured; using {195} only."
            if not aux_extra else f"Configured aux extras: {aux_extra}"
        ),
        "clean_removed_by_exclusion": sorted(set(raw_clean) & set(excluded)),
    }
    return families, excluded, info


def firing_rate_deciles(firing_rates: np.ndarray, n_bins: int = 10) -> np.ndarray:
    order = np.argsort(firing_rates, kind="mergesort")
    deciles = np.empty_like(order)
    for rank, latent in enumerate(order):
        deciles[latent] = min(n_bins - 1, rank * n_bins // len(order))
    return deciles.astype(int)


def decile_composition(latents: list[int], deciles: np.ndarray, n_bins: int = 10) -> dict[int, int]:
    return {b: int(np.sum(deciles[latents] == b)) for b in range(n_bins)}


def sample_decile_matched_controls(
    target_latents: list[int],
    deciles: np.ndarray,
    excluded_latents: set[int],
    n_controls: int,
    rng: np.random.Generator,
) -> list[list[int]]:
    n_latents = len(deciles)
    target_set = set(target_latents)
    blocked = target_set | excluded_latents
    controls: list[list[int]] = []
    comp = decile_composition(target_latents, deciles)
    for _ in range(n_controls):
        sample: list[int] = []
        for bin_idx, need in comp.items():
            if need == 0:
                continue
            pool = [i for i in range(n_latents) if i not in blocked and int(deciles[i]) == bin_idx]
            if len(pool) < need:
                raise ValueError(
                    f"Cannot draw {need} controls from firing-rate decile {bin_idx}; "
                    f"only {len(pool)} eligible latents remain."
                )
            sample.extend(rng.choice(pool, size=need, replace=False).astype(int).tolist())
        sample = sorted(sample)
        if target_set & set(sample):
            raise AssertionError("Target latent appeared in its own control set")
        controls.append(sample)
    return controls


def _mask_from_cuts(metrics: dict[str, np.ndarray], cuts: dict[str, float]) -> np.ndarray:
    mask = np.ones(len(next(iter(metrics.values()))), dtype=bool)
    if "f_aux_max" in cuts:
        mask &= metrics["f_aux"] < float(cuts["f_aux_max"])
    if "f_aux_min" in cuts:
        mask &= metrics["f_aux"] > float(cuts["f_aux_min"])
    if "q_aux_max" in cuts:
        mask &= metrics["q_aux"] < float(cuts["q_aux_max"])
    if "q_aux_min" in cuts:
        mask &= metrics["q_aux"] > float(cuts["q_aux_min"])
    return mask


def _mean_or_nan(values: np.ndarray) -> float:
    return float(np.mean(values)) if values.size else float("nan")


def _tail_stats(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"p95": float("nan"), "p99": float("nan"), "frac_gt5": float("nan")}
    return {
        "p95": float(np.percentile(values, 95)),
        "p99": float(np.percentile(values, 99)),
        "frac_gt5": float(np.mean(values > 5.0)),
    }


def result_row(
    family_name: str,
    set_role: str,
    control_id: int | None,
    concept: str,
    latents: list[int],
    density_mass: float,
    delta: np.ndarray,
    shift: np.ndarray,
    masks: dict[str, np.ndarray],
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "family": family_name,
        "set_role": set_role,
        "control_id": "" if control_id is None else int(control_id),
        "concept": concept,
        "n_latents": len(latents),
        "latents": " ".join(map(str, latents)),
        "density_mass": float(density_mass),
    }
    for subset, mask in masks.items():
        vals = delta[mask]
        shifts = shift[mask]
        tails = _tail_stats(vals)
        row[f"n_events_{subset}"] = int(mask.sum())
        row[f"delta_mean_{subset}"] = _mean_or_nan(vals)
        row[f"shift_mean_{subset}"] = _mean_or_nan(shifts)
        row[f"delta_p95_{subset}"] = tails["p95"]
        row[f"delta_p99_{subset}"] = tails["p99"]
        row[f"frac_delta_gt5_{subset}"] = tails["frac_gt5"]
    return row


def density_mass(latents: list[int], mean_activation: np.ndarray) -> float:
    return float(np.sum(mean_activation[latents])) if latents else 0.0


def control_distribution(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "max": float("nan")}
    return {
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "std": float(finite.std(ddof=0)),
        "max": float(finite.max()),
    }


def z_score(target: float, controls: np.ndarray) -> float:
    finite = controls[np.isfinite(controls)]
    if finite.size == 0:
        return float("nan")
    std = float(finite.std(ddof=0))
    if std <= 0:
        return float("inf") if target > float(finite.mean()) else float("nan")
    return (target - float(finite.mean())) / std


def build_verdict(
    family: dict[str, Any],
    target_row: dict[str, Any],
    control_rows: list[dict[str, Any]],
    thresholds: dict[str, float],
) -> dict[str, Any]:
    concept = str(family["concept"])
    pos_subset = "clean_events" if concept == "clean" else "auxiliary_dominated_events"
    neg_subset = "auxiliary_dominated_events" if concept == "clean" else "clean_events"
    target_pos = float(target_row[f"delta_mean_{pos_subset}"])
    target_neg = float(target_row[f"delta_mean_{neg_subset}"])
    ctrl_pos = np.array([float(r[f"delta_mean_{pos_subset}"]) for r in control_rows], dtype=np.float64)
    ctrl_diff = np.array([
        float(r[f"delta_mean_{pos_subset}"]) - float(r[f"delta_mean_{neg_subset}"])
        for r in control_rows
    ], dtype=np.float64)
    target_diff = target_pos - target_neg
    z_pos = z_score(target_pos, ctrl_pos)
    z_diff = z_score(target_diff, ctrl_diff)
    min_effect = float(thresholds.get("min_positive_delta_deg", 0.05))
    min_z = float(thresholds.get("min_control_z", 2.0))
    passed = bool(
        np.isfinite(target_pos)
        and np.isfinite(target_diff)
        and target_pos >= min_effect
        and z_pos >= min_z
        and target_diff > 0
        and z_diff >= min_z
    )
    return {
        "family": family["name"],
        "concept": concept,
        "n_latents": len(family["latents"]),
        "status": "concept-causal" if passed else "not_concept_causal",
        "target_delta_positive": target_pos,
        "target_delta_negative": target_neg,
        "target_selectivity_delta": target_diff,
        "z_positive_vs_controls": z_pos,
        "z_selectivity_vs_controls": z_diff,
        "positive_control_distribution": control_distribution(ctrl_pos),
        "selectivity_control_distribution": control_distribution(ctrl_diff),
        "criteria": {
            "delta_positive_floor_pass": bool(np.isfinite(target_pos) and target_pos >= min_effect),
            "z_positive_pass": bool(np.isfinite(z_pos) and z_pos >= min_z),
            "selectivity_positive_pass": bool(np.isfinite(target_diff) and target_diff > 0),
            "z_selectivity_pass": bool(np.isfinite(z_diff) and z_diff >= min_z),
            "min_positive_delta_deg": min_effect,
            "min_control_z": min_z,
        },
    }


def plot_family(out_dir: Path, family: str, target_row: dict[str, Any], control_rows: list[dict[str, Any]]):
    return None

def write_summary(out_dir: Path, cfg: dict[str, Any], verdicts: dict[str, Any], family_info: dict[str, Any]) -> None:
    family_verdicts = verdicts["families"]
    any_causal = any(v["status"] == "concept-causal" for v in family_verdicts.values())
    branch = (
        "at least one family passes the family-level removal criteria"
        if any_causal
        else "no family passes the family-level removal criteria"
    )
    lines = [
        "# Family-Level Joint SAE Latent Removal",
        "",
        f"Experiment: `{cfg['experiment_name']}`",
        f"Causal split: `{cfg['causal_ablation'].get('split', 'causal_test')}`",
        f"Response profile: `{cfg['paths']['response_scores']}`",
        "",
        f"Outcome: **{branch}**",
        "",
        "## Family Definitions",
        "",
        f"- Raw clean-family count (ams <= -0.85): `{family_info['raw_clean_family_count']}`",
        f"- Clean-family count after exclusion: `{family_info['clean_family_count_after_exclusion']}`",
        f"- Auxiliary-family count (ams >= +0.85): `{family_info['aux_family_count']}`",
        f"- Clean-core count (clean family and firing rate >= 0.05): `{family_info['clean_core_count']}`",
        f"- Auxiliary-pair rule: {family_info['aux_pair_note']}",
        f"- Clean latents removed by exclusion: `{family_info['clean_removed_by_exclusion']}`",
        "",
        "## Verdicts",
        "",
        "| family | n | status | Δ positive° | Δ negative° | selectivity° | z positive | z selectivity | ctrl mean positive° | ctrl median positive° | ctrl std positive° | ctrl max positive° |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, verdict in family_verdicts.items():
        dist = verdict["positive_control_distribution"]
        lines.append(
            f"| {name} | {verdict['n_latents']} | {verdict['status']} | "
            f"{_fmt(verdict['target_delta_positive'])} | {_fmt(verdict['target_delta_negative'])} | "
            f"{_fmt(verdict['target_selectivity_delta'])} | {_fmt(verdict['z_positive_vs_controls'])} | "
            f"{_fmt(verdict['z_selectivity_vs_controls'])} | {_fmt(dist['mean'])} | "
            f"{_fmt(dist['median'])} | {_fmt(dist['std'])} | {_fmt(dist['max'])} |"
        )
    lines += [
        "",
        "Verdict requires Δ_positive >= 0.05°, z >= 2 against decile-matched controls, "
        "and selective positive-vs-negative damage with z >= 2 on the selectivity difference.",
        "",
        "## Sanity Checks",
        "",
    ]
    for name, sanity in verdicts.get("sanity_checks", {}).items():
        lines.append(f"- `{name}`: {sanity}")
    lines += [
        "",
        "## Outputs",
        "",
        "- `results.csv`",
        "- `verdicts.json`",
        "- `metadata.json`",
        "- `plots/*_control_delta_positive_hist.png`",
        "- `plots/*_delta_vs_density_mass.png`",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")


def _fmt(value: Any) -> str:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(v):
        return "nan"
    return f"{v:.4f}"


def run_sanity_checks(
    cfg: dict[str, Any],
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
    masks: dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
) -> dict[str, str]:
    sanity_cfg = cfg.get("sanity_checks", {})
    if not sanity_cfg.get("enabled", True):
        return {"enabled": "false"}
    n_sanity = min(int(sanity_cfg.get("n_events") or fid_x.shape[0]), fid_x.shape[0])
    fid_x_s = fid_x[:n_sanity]
    fid_l_s = fid_l[:n_sanity]
    fid_truths_s = fid_truths[:n_sanity]
    fid_base_s = fid_base[:n_sanity]
    masks_s = {name: mask[:n_sanity] for name, mask in masks.items()}
    tol = float(sanity_cfg.get("single_latent_tolerance_deg", 0.01))
    results: dict[str, str] = {"n_events": str(n_sanity)}
    for check in sanity_cfg.get("single_latents", []):
        latent = int(check["latent"])
        subset = str(check["subset"])
        expected = float(check["expected_delta_deg"])
        delta, _ = ablate_group(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x_s, fid_l_s, fid_base_s, fid_truths_s,
            [latent], cfg["causal_ablation"].get("replacement", "zero"), device, batch_size,
        )
        mask = masks_s[subset]
        observed = float(np.mean(delta[mask]))
        old_delta, _ = ablate_latent(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x_s, fid_l_s, fid_base_s, fid_truths_s,
            latent, cfg["causal_ablation"].get("replacement", "zero"), device, batch_size,
        )
        old_observed = float(np.mean(old_delta[mask]))
        ok = abs(observed - expected) <= tol
        results[f"latent_{latent}_{subset}"] = (
            f"group_observed={observed:.4f}, single_observed={old_observed:.4f}, "
            f"expected={expected:.4f}, n_subset={int(mask.sum())}, tolerance={tol:.4f}, ok={ok}"
        )
        if not ok and sanity_cfg.get("fail_on_mismatch", True):
            raise SystemExit(
                f"Sanity check failed for latent {latent} on {subset}: "
                f"group observed {observed:.4f}, single observed {old_observed:.4f}, "
                f"expected {expected:.4f}, n_subset {int(mask.sum())}, tolerance {tol:.4f}"
            )

    if sanity_cfg.get("full_dictionary", True):
        all_latents = list(range(sae.decoder.in_features))
        _, full_shift = ablate_group(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x_s, fid_l_s, fid_base_s, fid_truths_s,
            all_latents, cfg["causal_ablation"].get("replacement", "zero"), device, batch_size,
        )
        fid = fidelity_metrics(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x_s, fid_l_s, fid_base_s, device, batch_size,
        )
        observed = float(np.mean(full_shift))
        expected = float(fid["fid_angle_mean"])
        tolerance = float(sanity_cfg.get("full_dictionary_tolerance_deg", 5.0))
        ok = abs(observed - expected) <= tolerance
        results["full_dictionary_mean_ablation"] = (
            f"full_zero_shift={observed:.4f}, mean_ablation_shift={expected:.4f}, "
            f"tolerance={tolerance:.4f}, ok={ok}"
        )
        if not ok and sanity_cfg.get("fail_on_mismatch", True):
            raise SystemExit(
                f"Full-dictionary sanity check failed: full zero shift {observed:.4f}, "
                f"mean-ablation shift {expected:.4f}, tolerance {tolerance:.4f}"
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--sae-checkpoint", type=Path, default=None)
    parser.add_argument("--causal-split", default=None)
    parser.add_argument("--skip-sanity", action="store_true")
    parser.add_argument("--only-sanity", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    if args.sae_checkpoint is not None:
        cfg.setdefault("paths", {})["sae_checkpoint"] = str(args.sae_checkpoint)
    if args.causal_split is not None:
        cfg.setdefault("causal_ablation", {})["split"] = args.causal_split
    if args.skip_sanity:
        cfg.setdefault("sanity_checks", {})["enabled"] = False

    out_dir = resolve_output_dir(cfg["paths"], args.output_dir)
    device = resolve_device(cfg.get("device", "auto"))
    seed = int(cfg.get("random_seed", cfg.get("activations", {}).get("random_seed", 123)))
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    print(f"Device: {device}")
    print(f"Output: {out_dir}")

    batch_size = int(cfg["activations"]["data_batch_size"])
    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    layer = int(cfg["activations"].get("layer", sae_ckpt.get("layer", 8)))

    response_path = Path(cfg["paths"]["response_scores"])
    scores = _load_response_scores(response_path)
    profile_firing = {
        latent: row["profile_firing_rate"]
        for latent, row in scores.items()
        if "profile_firing_rate" in row
    }
    if not profile_firing:
        profile_firing = _load_profile_firing_rates(
            response_path.parent,
            str(cfg.get("family_definitions", {}).get("profile_firing_variable", "f_aux")),
        )
    families, excluded, family_info = build_family_sets(scores, profile_firing, cfg)
    print(
        "Families: "
        + ", ".join(f"{f['name']}={len(f['latents'])}" for f in families)
        + f"; excluded={len(excluded)}"
    )

    backbone = load_polarbert_model(
        checkpoint=Path(cfg["paths"]["checkpoint"]),
        config=cfg,
        device=device,
        checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
    )
    head_model = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head_model is None:
        raise SystemExit("No directional head found in checkpoint; cannot run the causal removal.")

    causal_cfg = cfg["causal_ablation"]
    causal_split = causal_cfg.get("split", "causal_test")
    c_start, c_end = resolve_split(causal_split)
    split_events = effective_window_size(c_start, c_end, batch_size)
    n_fidelity = int(causal_cfg.get("n_fidelity_events") or split_events)
    n_fidelity = min(n_fidelity, split_events)

    sanity_results: dict[str, str] = {"enabled": "false"}
    sanity_cfg = cfg.get("sanity_checks", {})
    if sanity_cfg.get("enabled", True):
        sanity_n = min(int(sanity_cfg.get("n_events") or n_fidelity), split_events)
        rng_replay = sanity_cfg.get("rng_replay", {})
        np.random.seed(seed)
        if rng_replay.get("advance_split"):
            a_start, a_end = resolve_split(str(rng_replay["advance_split"]))
            _advance_icecube_dataset_rng(Path(cfg["paths"]["data_dir"]), a_start, a_end, batch_size)
        print(f"Collecting {sanity_n} sanity fidelity events from {causal_split!r}...")
        sanity_x, sanity_l, sanity_truths, sanity_base = collect_fidelity_set(
            head_model=head_model,
            data_dir=Path(cfg["paths"]["data_dir"]),
            n_events=sanity_n,
            batch_size=batch_size,
            device=device,
            start=c_start,
            end=c_end,
        )
        sanity_aux = _collect_fidelity_aux_metrics(sanity_x, sanity_l)
        sanity_masks, sanity_clean, sanity_aux_mask = build_aux_masks(sanity_aux, cfg, include_sanity_subsets=True)
        print(
            f"Sanity masks: clean={int(sanity_clean.sum())}, "
            f"auxiliary_dominated={int(sanity_aux_mask.sum())}, all={sanity_x.shape[0]}"
        )
        sanity_results = run_sanity_checks(
            cfg, backbone, head_model, sae, layer, mu, sigma,
            sanity_x, sanity_l, sanity_truths, sanity_base, sanity_masks, device, batch_size,
        )
        if args.only_sanity:
            verdicts = {"sanity_checks": sanity_results, "families": {}}
            write_json(out_dir / "verdicts.json", verdicts)
            write_summary(out_dir, cfg, verdicts, family_info)
            print(json.dumps({"out_dir": str(out_dir), "sanity_checks": sanity_results}, indent=2))
            return

    np.random.seed(seed)
    print(f"Causal fidelity from split {causal_split!r} [{c_start},{c_end}) (n={n_fidelity})")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
        head_model=head_model,
        data_dir=Path(cfg["paths"]["data_dir"]),
        n_events=n_fidelity,
        batch_size=batch_size,
        device=device,
        start=c_start,
        end=c_end,
    )
    fid_aux = _collect_fidelity_aux_metrics(fid_x, fid_l)
    baseline_err = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()
    print(f"Fidelity set: {fid_x.shape[0]} events; baseline angular error={baseline_err.mean():.3f} deg")

    result_masks, clean_mask, auxiliary_dominated_mask = build_aux_masks(fid_aux, cfg, include_sanity_subsets=False)
    print(
        f"Masks: clean={int(clean_mask.sum())}, auxiliary_dominated={int(auxiliary_dominated_mask.sum())}, "
        f"all={fid_x.shape[0]}"
    )

    print("Encoding causal_test CLS activations for control matching...")
    z_full = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)
    firing_rates = (z_full > 0).mean(axis=0)
    mean_activation = z_full.mean(axis=0)
    deciles = firing_rate_deciles(firing_rates, int(cfg["controls"].get("n_firing_rate_bins", 10)))
    n_latents = z_full.shape[1]

    for family in families:
        bad = [latent for latent in family["latents"] if latent < 0 or latent >= n_latents]
        if bad:
            raise ValueError(f"Family {family['name']} contains invalid latent ids for dictionary size {n_latents}: {bad}")

    rows: list[dict[str, Any]] = []
    verdict_map: dict[str, Any] = {}
    n_controls = int(cfg["controls"].get("n_control_sets", 20))
    excluded_set = set(excluded)
    replacement = causal_cfg.get("replacement", "zero")

    for family in families:
        name = str(family["name"])
        latents = [int(x) for x in family["latents"]]
        if not latents:
            # An empty family is legitimate when a dictionary has no analog for that role
            # (e.g. no isolated auxiliary latent, so aux_pair is empty). Skip it.
            print(f"\nSkipping family {name}: no latents (no analog for this role).")
            continue
        print(f"\nRemoving family {name} ({len(latents)} latents)...")
        controls = sample_decile_matched_controls(latents, deciles, excluded_set, n_controls, rng)
        target_delta, target_shift = ablate_group(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x, fid_l, fid_base, fid_truths, latents, replacement, device, batch_size,
        )
        target_row = result_row(
            name, "target", None, str(family["concept"]), latents,
            density_mass(latents, mean_activation), target_delta, target_shift, result_masks,
        )
        rows.append(target_row)

        control_rows: list[dict[str, Any]] = []
        for control_idx, control_latents in enumerate(controls):
            if set(latents) & set(control_latents):
                raise AssertionError(f"Control {control_idx} for {name} overlaps target latents")
            delta, shift = ablate_group(
                backbone, head_model, sae, layer, mu, sigma,
                fid_x, fid_l, fid_base, fid_truths, control_latents, replacement, device, batch_size,
            )
            row = result_row(
                name, "control", control_idx, str(family["concept"]), control_latents,
                density_mass(control_latents, mean_activation), delta, shift, result_masks,
            )
            control_rows.append(row)
            rows.append(row)

        verdict = build_verdict(family, target_row, control_rows, cfg.get("thresholds", {}))
        verdict["decile_composition"] = decile_composition(latents, deciles)
        verdict["controls"] = [
            {
                "control_id": int(r["control_id"]),
                "latents": r["latents"],
                "density_mass": r["density_mass"],
                "delta_positive": (
                    r["delta_mean_clean_events"]
                    if family["concept"] == "clean"
                    else r["delta_mean_auxiliary_dominated_events"]
                ),
            }
            for r in control_rows
        ]
        verdict_map[name] = verdict
        plot_family(out_dir, name, target_row, control_rows)
        print(
            f"  {verdict['status']}: Δpos={verdict['target_delta_positive']:.4f}, "
            f"zpos={verdict['z_positive_vs_controls']:.2f}, "
            f"Δsel={verdict['target_selectivity_delta']:.4f}, "
            f"zsel={verdict['z_selectivity_vs_controls']:.2f}"
        )

    verdicts = {
        "families": verdict_map,
        "sanity_checks": sanity_results,
        "thresholds": cfg.get("thresholds", {}),
        "control_matching": {
            "deciles_source": "causal_test SAE activations",
            "n_control_sets": n_controls,
            "excluded_latents": excluded,
        },
    }
    write_csv(out_dir / "results.csv", rows)
    write_json(out_dir / "verdicts.json", verdicts)
    write_json(out_dir / "metadata.json", {
        "cfg": cfg,
        "device": str(device),
        "sae_checkpoint": str(sae_path),
        "n_fidelity_events": int(fid_x.shape[0]),
        "baseline_angular_error_mean": float(baseline_err.mean()),
        "family_info": family_info,
        "excluded_latents": excluded,
        "z_shape": list(z_full.shape),
    })
    write_summary(out_dir, cfg, verdicts, family_info)
    print(json.dumps({"out_dir": str(out_dir), "families": {k: v["status"] for k, v in verdict_map.items()}}, indent=2))


if __name__ == "__main__":
    main()
