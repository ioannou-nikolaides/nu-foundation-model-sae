#!/usr/bin/env python
"""Replication of the uncertainty-head interventions across dictionary seeds (Appendix C.5).

Applies the single-latent and family-level removals and the writing
interventions through SAE latents to the other dictionary seeds (display seeds
2-4), reading saved layer-8 CLS activations and the trained uncertainty MLP
instead of forwarding the backbone. A seed replicates an intervention when the
M1 shift (mean shift in predicted log error) has the same sign as seed 1 and
|M1_z| >= 2.

Inputs: cached CLS activations, the uncertainty MLP checkpoint, per-seed
dictionary checkpoints and family definitions. Outputs: per-seed intervention
tables, verdicts and a Markdown summary.
"""

from __future__ import annotations

import argparse
import csv
import glob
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

CLASSES = {
    "clean": {"f_aux_max": 0.05, "q_aux_max": 0.05},
    "auxiliary_dominated": {"f_aux_min": 0.80, "q_aux_min": 0.80},
    "clean_bright": {"f_aux_max": 0.05, "q_aux_max": 0.05, "total_charge_min": 160.0},
    "clean_dim": {
        "f_aux_max": 0.05,
        "q_aux_max": 0.05,
        "total_charge_max": 122.1636962890625,
    },
}
DEFAULT_BRIGHT_THRESHOLD = 160.0
P80_BRIGHT_THRESHOLD = 215.3564
DIM_THRESHOLD = 122.1636962890625
EXPECTED_CLASS_COUNTS = {"clean": 1237, "auxiliary_dominated": 2654, "clean_bright": 472, "clean_dim": 246}
SUPPORT_COORDINATES = {1: [973], 2: [119], 3: [661, 144], 4: [781]}
SEED_SINGLES = {
    1: {"zbc": 640, "zbcs": 1006, "zaux": 195},
    2: {"zbc": 754, "zbcs": 662, "zaux": 539},
    3: {"zbc": 617, "zbcs": 918, "zaux": None},
    4: {"zbc": 947, "zbcs": 808, "zaux": 706},
}
EXPECTED_FAMILY_SIZES = {
    2: {"clean_family": 174, "aux_family": 149, "clean_core": 10},
    3: {"clean_family": 180, "aux_family": 163, "clean_core": 3},
    4: {"clean_family": 158, "aux_family": 145, "clean_core": 2},
}
# Seed-1 M1 (mean shift in predicted log error) per removal, as reported in the paper (Appendix C.5).
# "zero_*" keys denote removal of the named latent(s) (set to zero).
PUBLISHED_SEED1_M1 = {
    "zero_zbc": 0.3103,
    "zero_zbcs": 0.0128,
    "zero_zaux": -0.0590,
    "zero_clean_pair": 0.3212,
    "zero_clean_family": 0.7753,
    "zero_clean_core": 0.3731,
    "zero_aux_family": -0.0851,
}
INTERVENTION_CLASSES = {
    "zero_zbc": "clean_bright",
    "zero_zbcs": "clean_bright",
    "zero_zaux": "auxiliary_dominated",
    "zero_clean_pair": "clean_bright",
    "zero_clean_family": "clean_bright",
    "zero_clean_core": "clean_bright",
    "zero_aux_family": "auxiliary_dominated",
    "zero_clean_core_minus_support_coordinate": "clean_bright",
}
INTERVENTION_ORDER = list(INTERVENTION_CLASSES)
VERDICT_FLIP_INTERVENTIONS = ["zero_zbc", "zero_clean_pair", "zero_clean_family", "zero_clean_core"]
SUMMARY_HEADER = [
    "display_seed",
    "intervention",
    "class",
    "n_latents",
    "latents",
    "n_events",
    "M1",
    "M2",
    "M3",
    "control_M1_mean",
    "control_M1_median",
    "control_M1_std",
    "M1_z",
    "seed1_M1",
    "same_sign",
    "replicates",
]
DEFAULT_CACHE_NPZ = "${NFM_ARTIFACT_ROOT}/uncertainty_head/caches/causal_test.npz"
DEFAULT_U_MLP = "${NFM_ARTIFACT_ROOT}/uncertainty_head/mlp.pt"
DEFAULT_OUT_DIR = "${NFM_ARTIFACT_ROOT}/concept_validation/crossseed_uncertainty_head_causal"
DEFAULT_FAMILY_GLOB = (
    "${NFM_ARTIFACT_ROOT}/atlas/cross_dictionary/dictionary_analysis/*/"
    "seed_run_{seed}/seed{seed}_family/family_ablation/results.csv"
)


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


def _expand_env_path(value: str | Path) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser()


def _finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_classes(bright_threshold: float = DEFAULT_BRIGHT_THRESHOLD) -> dict[str, dict[str, float]]:
    return {
        "clean": {"f_aux_max": 0.05, "q_aux_max": 0.05},
        "auxiliary_dominated": {"f_aux_min": 0.80, "q_aux_min": 0.80},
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


def latents_to_str(latents: list[int] | tuple[int, ...] | None) -> str:
    if latents is None:
        return "missing"
    return " ".join(str(int(x)) for x in latents)


def same_sign_as_seed1(m1: float, seed1_m1: float) -> bool:
    if not (np.isfinite(float(m1)) and np.isfinite(float(seed1_m1))):
        return False
    return bool(np.sign(float(m1)) == np.sign(float(seed1_m1)) and np.sign(float(seed1_m1)) != 0.0)


def intervention_replicates(m1: float, seed1_m1: float, m1_z: float, z_threshold: float = 2.0) -> bool:
    return bool(same_sign_as_seed1(m1, seed1_m1) and np.isfinite(float(m1_z)) and abs(float(m1_z)) >= z_threshold)


def clean_core_minus_support_coordinate(clean_core: list[int], support_coordinates: list[int]) -> tuple[list[int], bool]:
    support_coordinate_set = {int(x) for x in support_coordinates}
    core = [int(x) for x in clean_core]
    out = [x for x in core if x not in support_coordinate_set]
    return out, len(out) != len(core)


def missing_summary_row(
    display_seed: int,
    intervention: str,
    cls_name: str,
    n_events: int,
    seed1_m1: float | str,
) -> dict[str, Any]:
    return {
        "display_seed": int(display_seed),
        "intervention": intervention,
        "class": cls_name,
        "n_latents": "missing",
        "latents": "missing",
        "n_events": int(n_events),
        "M1": "missing",
        "M2": "missing",
        "M3": "missing",
        "control_M1_mean": "missing",
        "control_M1_median": "missing",
        "control_M1_std": "missing",
        "M1_z": "missing",
        "seed1_M1": seed1_m1,
        "same_sign": "missing",
        "replicates": "missing",
    }


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_HEADER})


def _control_stats(values: list[float] | np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"control_M1_mean": float("nan"), "control_M1_median": float("nan"), "control_M1_std": float("nan")}
    return {
        "control_M1_mean": float(arr.mean()),
        "control_M1_median": float(np.median(arr)),
        "control_M1_std": float(arr.std(ddof=0)),
    }


def _m1_z(m1: float, control_mean: float, control_std: float) -> float:
    if not (np.isfinite(float(m1)) and np.isfinite(float(control_mean)) and np.isfinite(float(control_std))):
        return float("nan")
    if float(control_std) <= 0.0:
        if float(m1) > float(control_mean):
            return float("inf")
        if float(m1) < float(control_mean):
            return float("-inf")
        return 0.0
    return (float(m1) - float(control_mean)) / float(control_std)


def _load_step_harness() -> tuple[Any, Any]:
    from experiments.atlas.replicate_brightness_support import restore_manifest, run_or_load_step

    return restore_manifest, run_or_load_step


def _read_latent_list(text: str) -> list[int]:
    text = str(text or "").strip()
    if not text:
        return []
    return [int(x) for x in text.split()]


def _resolve_family_results_path(display_seed: int, pattern: str) -> Path:
    resolved = os.path.expandvars(pattern.replace("{seed}", str(int(display_seed))))
    matches = sorted(glob.glob(resolved))
    if not matches:
        raise FileNotFoundError(f"No family_ablation/results.csv match for seed {display_seed}: {resolved}")
    if len(matches) > 1:
        print(f"[warn] multiple family result matches for seed {display_seed}; using {matches[-1]}", flush=True)
    return Path(matches[-1])


def _load_target_families_from_csv(path: Path) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("set_role") != "target":
                continue
            family = str(row.get("family", ""))
            if family in {"clean_pair", "clean_family", "clean_core", "aux_pair", "aux_family"}:
                out[family] = _read_latent_list(str(row.get("latents", "")))
    return out


def _seed1_family_defs(cfg: dict[str, Any]) -> dict[str, list[int]]:
    families = cfg.get("intervention", {}).get("families", {})
    required = ["clean_pair", "clean_core", "clean_family", "aux_family"]
    missing = [name for name in required if name not in families]
    if missing:
        raise RuntimeError(f"Seed-1 config is missing intervention family definitions: {missing}")
    return {
        "clean_pair": [int(x) for x in families["clean_pair"]],
        "clean_core": [int(x) for x in families["clean_core"]],
        "clean_family": [int(x) for x in families["clean_family"]],
        "aux_pair": [195],
        "aux_family": [int(x) for x in families["aux_family"]],
    }


def _validate_seed_families(display_seed: int, families: dict[str, list[int]]) -> None:
    singles = SEED_SINGLES[display_seed]
    clean_pair = families.get("clean_pair", [])
    expected_pair = [singles["zbc"], singles["zbcs"]]
    if clean_pair != expected_pair:
        raise RuntimeError(f"Seed {display_seed} clean_pair {clean_pair} != expected {expected_pair}")
    if singles["zaux"] is None:
        if "aux_pair" in families and families["aux_pair"]:
            raise RuntimeError(f"Seed {display_seed} unexpectedly has aux_pair {families['aux_pair']}")
    elif families.get("aux_pair") != [singles["zaux"]]:
        raise RuntimeError(f"Seed {display_seed} aux_pair {families.get('aux_pair')} != expected {[singles['zaux']]}")
    for family, expected_n in EXPECTED_FAMILY_SIZES.get(display_seed, {}).items():
        got = len(families.get(family, []))
        if got != expected_n:
            raise RuntimeError(f"Seed {display_seed} {family} size {got} != expected {expected_n}")


def _load_seed_families(display_seed: int, cfg: dict[str, Any], family_glob: str) -> dict[str, Any]:
    if display_seed == 1:
        families = _seed1_family_defs(cfg)
        source = "experiments/uncertainty_head/configs/uncertainty_head.yaml"
    else:
        path = _resolve_family_results_path(display_seed, family_glob)
        families = _load_target_families_from_csv(path)
        source = str(path)
    _validate_seed_families(display_seed, families)
    core_minus, support_coordinate_in_core = clean_core_minus_support_coordinate(families["clean_core"], SUPPORT_COORDINATES[display_seed])
    families["clean_core_minus_support_coordinate"] = core_minus
    return {"source": source, "families": families, "support_coordinate_in_core": support_coordinate_in_core}


def _intervention_latents(display_seed: int, families: dict[str, list[int]], intervention: str) -> list[int] | None:
    singles = SEED_SINGLES[display_seed]
    if intervention == "zero_zbc":
        return [int(singles["zbc"])]
    if intervention == "zero_zbcs":
        return [int(singles["zbcs"])]
    if intervention == "zero_zaux":
        zaux = singles["zaux"]
        return None if zaux is None else [int(zaux)]
    if intervention == "zero_clean_pair":
        return families["clean_pair"]
    if intervention == "zero_clean_family":
        return families["clean_family"]
    if intervention == "zero_clean_core":
        return families["clean_core"]
    if intervention == "zero_aux_family":
        return families["aux_family"]
    if intervention == "zero_clean_core_minus_support_coordinate":
        return families["clean_core_minus_support_coordinate"]
    raise KeyError(intervention)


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


def spearman_np(x: np.ndarray, y: np.ndarray) -> float:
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
    return float(np.sum(rx * ry) / denom)


def intervention_metrics(
    baseline_pred: np.ndarray,
    intervened_pred: np.ndarray,
    delta_dev: np.ndarray,
    delta_eval: np.ndarray,
    mask: np.ndarray,
) -> dict[str, float]:
    from sklearn.metrics import roc_auc_score

    m = np.asarray(mask, dtype=bool)
    if int(m.sum()) == 0:
        return {"n_events": 0, "M1": float("nan"), "M2": float("nan"), "M3": float("nan")}
    p75 = float(np.percentile(delta_dev, 75))
    p25 = float(np.percentile(delta_dev, 25))
    sub = m & ((delta_eval > p75) | (delta_eval < p25))
    if int(sub.sum()) < 2 or np.unique((delta_eval[sub] > p75).astype(int)).size < 2:
        m2 = float("nan")
    else:
        y = (delta_eval[sub] > p75).astype(int)
        base_auc = float(roc_auc_score(y, baseline_pred[sub]))
        int_auc = float(roc_auc_score(y, intervened_pred[sub]))
        m2 = int_auc - base_auc
    base_rho = spearman_np(baseline_pred[m], delta_eval[m])
    int_rho = spearman_np(intervened_pred[m], delta_eval[m])
    return {
        "n_events": int(m.sum()),
        "M1": float(np.mean(intervened_pred[m] - baseline_pred[m])),
        "M2": float(m2),
        "M3": float(int_rho - base_rho) if np.isfinite(base_rho) and np.isfinite(int_rho) else float("nan"),
    }


def predict_zero_latent_set_from_h_norm(
    h_norm: Any,
    z0: Any,
    directions: dict[int, Any],
    latent_ids: list[int],
    u_mlp: Any,
    device: Any,
    batch_size: int,
) -> np.ndarray:
    import torch

    ids = [int(x) for x in latent_ids]
    if not ids:
        raise ValueError("Cannot zero an empty latent set.")
    direction_t = torch.stack([directions[i] for i in ids], dim=0).to(device)
    latent_index = torch.tensor(ids, dtype=torch.long)
    parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, h_norm.shape[0], batch_size):
            hb = h_norm[start:start + batch_size].to(device)
            zb = z0[start:start + batch_size, latent_index].to(device)
            delta = zb @ direction_t
            out = u_mlp(hb - delta).squeeze(-1)
            parts.append(out.detach().cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0)


def _control_groups_for_intervention(
    z_np: np.ndarray,
    latents: list[int],
    exclude: set[int],
    n_controls: int,
) -> list[list[int]]:
    from nu_foundation_model_sae.concept_validation.interventions import (
        select_control_groups,
        select_control_latents,
    )

    if len(latents) == 1:
        return [
            [int(x)]
            for x in select_control_latents(
                z_np,
                int(latents[0]),
                int(n_controls),
                "matched_firing_rate",
                exclude=sorted(exclude),
            )
        ]
    return [
        [int(x) for x in group]
        for group in select_control_groups(
            z_np,
            [int(x) for x in latents],
            int(n_controls),
            "matched_firing_rate",
            exclude_latents=sorted(exclude),
        )
    ]


def _seed1_reference_map(seed1_rows: list[dict[str, Any]]) -> dict[str, float]:
    refs = dict(PUBLISHED_SEED1_M1)
    for row in seed1_rows:
        if row["intervention"] == "zero_clean_core_minus_support_coordinate":
            refs[row["intervention"]] = float(row["M1"])
    return refs


def _observed_seed1_reference_map(seed1_rows: list[dict[str, Any]]) -> dict[str, float]:
    refs = dict(PUBLISHED_SEED1_M1)
    for row in seed1_rows:
        if row.get("M1") != "missing":
            refs[str(row["intervention"])] = _finite_float(row.get("M1"))
    return refs


def criterion_seed1_reproduction(
    rows: list[dict[str, Any]],
    counts: dict[str, int],
    tolerance: float = 0.005,
    skip_bright: bool = False,
    bright_threshold: float = DEFAULT_BRIGHT_THRESHOLD,
) -> dict[str, Any]:
    by_intervention = {str(row["intervention"]): row for row in rows}
    m1_checks = []
    skipped_checks = []
    for intervention, published in PUBLISHED_SEED1_M1.items():
        cls_name = INTERVENTION_CLASSES[intervention]
        if skip_bright and cls_name == "clean_bright":
            skipped_checks.append(
                {
                    "type": "M1",
                    "intervention": intervention,
                    "class": cls_name,
                    "reason": (
                        "clean_bright paper value (Appendix C.5) uses total_charge_min=160.0; "
                        f"current bright_threshold={float(bright_threshold):.6f}"
                    ),
                }
            )
            continue
        row = by_intervention.get(intervention)
        observed = _finite_float(row.get("M1") if row else None)
        diff = abs(observed - float(published)) if np.isfinite(observed) else float("inf")
        m1_checks.append(
            {
                "intervention": intervention,
                "class": INTERVENTION_CLASSES[intervention],
                "published_M1": float(published),
                "observed_M1": float(observed),
                "abs_diff": float(diff),
                "passed": bool(diff <= tolerance),
            }
        )
    count_checks = []
    for name, expected in EXPECTED_CLASS_COUNTS.items():
        if skip_bright and name == "clean_bright":
            skipped_checks.append(
                {
                    "type": "count",
                    "class": name,
                    "reason": (
                        "clean_bright paper count uses total_charge_min=160.0; "
                        f"current bright_threshold={float(bright_threshold):.6f}"
                    ),
                }
            )
            continue
        observed = int(counts.get(name, -1))
        count_checks.append(
            {
                "class": name,
                "expected_n_events": int(expected),
                "observed_n_events": observed,
                "passed": bool(observed == int(expected)),
            }
        )
    return {
        "criterion": "seed1_published_intervention_causal_reproduction",
        "tolerance": float(tolerance),
        "bright_threshold": float(bright_threshold),
        "skipped_bright_class_criterions": bool(skip_bright),
        "skipped_checks": skipped_checks,
        "passed": bool(all(x["passed"] for x in m1_checks) and all(x["passed"] for x in count_checks)),
        "checks": m1_checks,
        "count_checks": count_checks,
    }


def _format_cell(row: dict[str, Any] | None) -> str:
    if row is None or row.get("M1") == "missing":
        return "missing"
    return f"{_finite_float(row.get('M1')):.4f} / {_finite_float(row.get('M1_z')):.2f} / {row.get('replicates')}"


def write_threshold_metadata_csv(path: Path, bright_threshold: float, class_counts: dict[str, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["key", "value"])
        writer.writeheader()
        writer.writerow({"key": "bright_threshold", "value": f"{float(bright_threshold):.6f}"})
        for name, count in class_counts.items():
            writer.writerow({"key": f"{name}_n_events", "value": int(count)})


def write_markdown_report(
    path: Path,
    rows: list[dict[str, Any]],
    verdicts: dict[int, dict[str, Any]],
    bright_threshold: float = DEFAULT_BRIGHT_THRESHOLD,
) -> None:
    by_key = {(int(row["display_seed"]), str(row["intervention"])): row for row in rows}
    replicate_counts = {}
    for intervention in INTERVENTION_ORDER:
        vals = [by_key.get((seed, intervention), {}).get("replicates") for seed in (2, 3, 4)]
        replicate_counts[intervention] = sum(1 for x in vals if x is True or str(x) == "True")
    flip_total = 3 * len(VERDICT_FLIP_INTERVENTIONS)
    flip_reps = sum(replicate_counts[name] for name in VERDICT_FLIP_INTERVENTIONS)
    all_seed = [name for name in VERDICT_FLIP_INTERVENTIONS if replicate_counts[name] == 3]

    seed3_core = by_key.get((3, "zero_clean_core"))
    seed3_minus = by_key.get((3, "zero_clean_core_minus_support_coordinate"))
    seed3_meta = verdicts.get(3, {})
    contamination = (
        "Seed-3 clean_core contamination check: support_coordinate_in_core="
        f"{bool(seed3_meta.get('support_coordinate_in_core'))}; zero_clean_core="
        f"{_format_cell(seed3_core)}; zero_clean_core_minus_support_coordinate={_format_cell(seed3_minus)}."
    )

    lines = [
        "# Uncertainty-Head Interventions Across Dictionary Seeds",
        "",
        f"Report threshold: clean_bright total_charge_min={float(bright_threshold):.6f}; clean_dim total_charge_max={DIM_THRESHOLD:.13f}.",
        "",
        (
            "Headline: the four seed-1 positive verdict-flip interventions "
            f"replicate in {flip_reps}/{flip_total} seed-by-intervention checks across display seeds 2-4; "
            f"all-three-seed support: {', '.join(all_seed) if all_seed else 'none'}."
        ),
        "",
        "Verdict rule: an intervention replicates in a seed when it has the same sign as seed 1 and |M1_z| >= 2.",
        "",
        contamination,
        "",
        "| intervention | seed1 M1 | seed2 M1 / z / repl | seed3 M1 / z / repl | seed4 M1 / z / repl | seeds 2-4 replicating |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    refs = _seed1_reference_map([row for row in rows if int(row["display_seed"]) == 1])
    for intervention in INTERVENTION_ORDER:
        lines.append(
            f"| {intervention} | {_finite_float(refs.get(intervention)):.4f} | "
            f"{_format_cell(by_key.get((2, intervention)))} | "
            f"{_format_cell(by_key.get((3, intervention)))} | "
            f"{_format_cell(by_key.get((4, intervention)))} | "
            f"{replicate_counts[intervention]}/3 |"
        )
    path.write_text("\n".join(lines) + "\n")


def _load_runtime_helpers() -> dict[str, Any]:
    from experiments.uncertainty_head.replicate_dose_response import (
        _assert_same_frame,
        _encode_cached_cls,
        _latent_h_norm_direction,
        _load_cached_context,
        _load_head_frame,
        _load_u_mlp,
        load_sae,
        predict_u_mlp_from_z,
        resolve_device,
    )
    from experiments.direction_head.removal_writing_dose import density_exclusion_set
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
    from nu_foundation_model_sae.io import load_config

    return {
        "_assert_same_frame": _assert_same_frame,
        "_encode_cached_cls": _encode_cached_cls,
        "_latent_h_norm_direction": _latent_h_norm_direction,
        "_load_cached_context": _load_cached_context,
        "_load_head_frame": _load_head_frame,
        "_load_u_mlp": _load_u_mlp,
        "load_sae": load_sae,
        "predict_u_mlp_from_z": predict_u_mlp_from_z,
        "resolve_device": resolve_device,
        "density_exclusion_set": density_exclusion_set,
        "mask_from_cuts": mask_from_cuts,
        "load_config": load_config,
    }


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
    ap.add_argument("--seeds", default=None, help="Comma-separated display seeds. Must include seed 1.")
    ap.add_argument("--uncertainty-head-checkpoint", type=Path, default=_expand_env_path(DEFAULT_U_MLP))
    ap.add_argument("--cache-npz", type=Path, default=_expand_env_path(DEFAULT_CACHE_NPZ))
    ap.add_argument("--family-results-glob", default=DEFAULT_FAMILY_GLOB)
    ap.add_argument(
        "--bright-threshold",
        type=float,
        default=DEFAULT_BRIGHT_THRESHOLD,
        help="total_charge_min for bright-clean events. Default preserves the paper criterion (Q_tot >= 160 p.e.).",
    )
    args = ap.parse_args()

    import torch

    helpers = _load_runtime_helpers()
    restore_manifest, run_or_load_step = _load_step_harness()

    cfg = helpers["load_config"](args.uncertainty_config)
    xseed_cfg = helpers["load_config"](args.cross_seed_config)
    if args.device is not None:
        cfg["device"] = args.device
    device = helpers["resolve_device"](cfg.get("device", "auto"))
    if str(device) == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, int(torch.get_num_threads())))
    batch_size = int(cfg.get("data_batch_size", 256))
    seed = int(cfg.get("random_seed", 123))
    n_controls = int(cfg.get("intervention", {}).get("n_controls", 20))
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

    print(f"Device: {device}", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Seeds: {[int(e['display_seed']) for e in seed_entries]}", flush=True)
    print(f"Bright threshold: {bright_threshold:.6f}", flush=True)
    if skip_bright_criterions:
        print(
            "Skipping clean_bright seed-1 reproduction checks because --bright-threshold "
            f"{bright_threshold:.6f} differs from the paper default {DEFAULT_BRIGHT_THRESHOLD:.1f}. "
            "clean, auxiliary_dominated, and clean_dim checks remain enforced.",
            flush=True,
        )
    print(f"uncertainty MLP checkpoint: {args.uncertainty_head_checkpoint}", flush=True)
    print(f"Cache npz: {args.cache_npz}", flush=True)

    u_mlp = helpers["_load_u_mlp"](Path(args.uncertainty_head_checkpoint), cfg, device)
    head_frame = helpers["_load_head_frame"](Path(args.uncertainty_head_checkpoint), device)
    cache_ctx = helpers["_load_cached_context"](Path(args.cache_npz))
    metrics = cache_ctx["metrics"]
    delta_psi = cache_ctx["delta_psi"]
    masks = {name: helpers["mask_from_cuts"](metrics, cuts) for name, cuts in classes.items()}
    class_counts = {name: int(mask.sum()) for name, mask in masks.items()}
    print("Class counts: " + ", ".join(f"{k}={v}" for k, v in class_counts.items()), flush=True)

    seed1_reference: dict[str, float] = dict(PUBLISHED_SEED1_M1)
    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        seed_dir = out_dir / f"seed{display_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_defs = _load_seed_families(display_seed, cfg, args.family_results_glob)
        families = seed_defs["families"]
        print(f"\n=== Seed {display_seed} ===", flush=True)
        print(f"Family source: {seed_defs['source']}", flush=True)

        sae, mu, sigma, _sae_ckpt = helpers["load_sae"](_expand_env_path(entry["checkpoint"]), device)
        frame_check = helpers["_assert_same_frame"](f"seed{display_seed}", mu, sigma, head_frame)
        write_json(seed_dir / "frame_check.json", frame_check)
        z0 = helpers["_encode_cached_cls"](sae, cache_ctx["cls_raw"], mu, sigma, device, batch_size)

        def _causal(sdir: Path) -> dict[str, Any]:
            z_np = z0.numpy().astype(np.float32, copy=False)
            density_excluded = helpers["density_exclusion_set"](z_np, 0.30, 0.90)
            excluded = set(int(x) for x in density_excluded) | set(SUPPORT_COORDINATES[display_seed])
            baseline_pred, baseline_h_norm = helpers["predict_u_mlp_from_z"](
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
            h_norm_t = torch.tensor(baseline_h_norm, dtype=torch.float32)
            all_rows: list[dict[str, Any]] = []
            control_rows: list[dict[str, Any]] = []

            direction_cache: dict[int, Any] = {}

            def direction(latent: int) -> Any:
                latent = int(latent)
                if latent not in direction_cache:
                    direction_cache[latent] = helpers["_latent_h_norm_direction"](sae, latent, sigma, head_frame)
                return direction_cache[latent]

            for intervention in INTERVENTION_ORDER:
                cls_name = INTERVENTION_CLASSES[intervention]
                latents = _intervention_latents(display_seed, families, intervention)
                if latents is None:
                    row = missing_summary_row(
                        display_seed,
                        intervention,
                        cls_name,
                        int(class_counts[cls_name]),
                        seed1_reference.get(intervention, "missing"),
                    )
                    all_rows.append(row)
                    continue

                print(
                    f"[seed {display_seed}] {intervention}: {len(latents)} latents on {cls_name}",
                    flush=True,
                )
                controls = _control_groups_for_intervention(z_np, latents, excluded, n_controls)
                needed_latents = sorted({int(x) for x in latents} | {int(x) for group in controls for x in group})
                for latent in needed_latents:
                    direction(latent)

                pred = predict_zero_latent_set_from_h_norm(
                    h_norm_t,
                    z0,
                    direction_cache,
                    latents,
                    u_mlp,
                    device,
                    batch_size,
                )
                target_metrics = intervention_metrics(baseline_pred, pred, delta_psi, delta_psi, masks[cls_name])
                control_m1s = []
                for control_id, group in enumerate(controls):
                    c_pred = predict_zero_latent_set_from_h_norm(
                        h_norm_t,
                        z0,
                        direction_cache,
                        group,
                        u_mlp,
                        device,
                        batch_size,
                    )
                    c_metrics = intervention_metrics(baseline_pred, c_pred, delta_psi, delta_psi, masks[cls_name])
                    control_m1s.append(float(c_metrics["M1"]))
                    control_rows.append(
                        {
                            "display_seed": display_seed,
                            "intervention": intervention,
                            "class": cls_name,
                            "control_id": control_id,
                            "control_latents": latents_to_str(group),
                            "M1": c_metrics["M1"],
                            "M2": c_metrics["M2"],
                            "M3": c_metrics["M3"],
                        }
                    )
                stats = _control_stats(control_m1s)
                m1_z = _m1_z(target_metrics["M1"], stats["control_M1_mean"], stats["control_M1_std"])
                seed1_m1 = seed1_reference.get(intervention, float("nan"))
                same_sign = same_sign_as_seed1(target_metrics["M1"], seed1_m1)
                replicates = intervention_replicates(target_metrics["M1"], seed1_m1, m1_z)
                row = {
                    "display_seed": display_seed,
                    "intervention": intervention,
                    "class": cls_name,
                    "n_latents": len(latents),
                    "latents": latents_to_str(latents),
                    "n_events": target_metrics["n_events"],
                    "M1": target_metrics["M1"],
                    "M2": target_metrics["M2"],
                    "M3": target_metrics["M3"],
                    **stats,
                    "M1_z": m1_z,
                    "seed1_M1": seed1_m1,
                    "same_sign": same_sign,
                    "replicates": replicates,
                }
                all_rows.append(row)

            out = {
                "display_seed": display_seed,
                "family_source": seed_defs["source"],
                "support_coordinates": SUPPORT_COORDINATES[display_seed],
                "support_coordinate_in_core": bool(seed_defs["support_coordinate_in_core"]),
                "bright_threshold": bright_threshold,
                "density_excluded_count": int(len(density_excluded)),
                "exclude_count": int(len(excluded)),
                "class_counts": class_counts,
                "rows": all_rows,
                "control_rows": control_rows,
            }
            write_json(sdir / "causal.json", out)
            write_json(seed_dir / "causal.json", out)
            return out

        causal = run_or_load_step(f"seed{display_seed}_causal", _causal, manifest, out_dir)
        if causal is None:
            raise SystemExit(f"Seed {display_seed} causal step failed.")

        if display_seed == 1:
            criterion = criterion_seed1_reproduction(
                causal["rows"],
                class_counts,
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
            seed1_reference = (
                _observed_seed1_reference_map(causal["rows"])
                if skip_bright_criterions
                else _seed1_reference_map(causal["rows"])
            )

        def _verdict(sdir: Path) -> dict[str, Any]:
            replicated = [
                row["intervention"]
                for row in causal["rows"]
                if row.get("replicates") is True or str(row.get("replicates")) == "True"
            ]
            missing = [row["intervention"] for row in causal["rows"] if row.get("M1") == "missing"]
            out = {
                "display_seed": display_seed,
                "replicated_interventions": replicated,
                "missing_interventions": missing,
                "support_coordinate_in_core": bool(causal["support_coordinate_in_core"]),
                "support_coordinates": causal["support_coordinates"],
                "verdict_rule": "same sign as seed 1 and |M1_z| >= 2",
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
            causal = manifest.data.get("payloads", {}).get(f"seed{display_seed}_causal")
            verdict = manifest.data.get("payloads", {}).get(f"seed{display_seed}_verdict")
            if not causal or not verdict:
                continue
            verdicts[display_seed] = verdict
            rows.extend(causal["rows"])
        csv_path = out_dir / "crossseed_uncertainty_head_causal_summary.csv"
        md_path = out_dir / "crossseed_uncertainty_head_causal_report.md"
        write_summary_csv(csv_path, rows)
        write_markdown_report(md_path, rows, verdicts, bright_threshold)
        write_threshold_metadata_csv(out_dir / "crossseed_uncertainty_head_causal_thresholds.csv", bright_threshold, class_counts)
        write_json(
            out_dir / "metadata.json",
            {
                "bright_threshold": bright_threshold,
                "classes": classes,
                "class_counts": class_counts,
                "skipped_bright_class_criterions": skip_bright_criterions,
            },
        )
        out = {"rows": len(rows), "summary_csv": str(csv_path), "report_md": str(md_path)}
        write_json(sdir / "summary.json", out)
        return out

    summary = run_or_load_step("summary", _summary, manifest, out_dir)
    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest._flush()
    print(json.dumps(summary, indent=2, default=_json_default), flush=True)


if __name__ == "__main__":
    main()
