#!/usr/bin/env python
"""Writing, swap and dose-response interventions on SAE latents (Appendix C.3).

Single-latent removal, family-level removal and brightness-within-class removal are
one-sided interventions: they can only show a null (removing a latent does nothing) or a
positive (removing it hurts performance). This script performs the complementary
interventions: writing concept-typical activations (donor values) into events of the
opposite class (swap), and, for the brightness-associated support latent z_bs (973), a
dose response (z -> s z) instead of removal. A null under both removal and writing is a
stronger claim than a null under removal alone; a positive under writing together with a
null under removal is an asymmetric causal effect.

Thin orchestration over the intervention primitives (`patch_latents`,
`select_control_groups` from `concept_validation/interventions.py`) plus the fidelity-set
and donor-level bookkeeping for two experiment shapes:
  - "swap" experiments (auxiliary -> clean writing, the clean -> auxiliary mirror, and
    no-op checks), read from the config's `experiments:` list.
  - the dose-response experiment (z_bs, latent 973), read from the config's `scaling:` block.

Inputs: a YAML config (configs/removal_writing.yaml or
configs/brightness_support_dose_response.yaml). Outputs: per-experiment CSV/JSON summaries,
donor_levels.csv, scaling_*.csv/json and metadata.json in the output directory.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.atlas.brightness_within_event_class import (
    _collect_fidelity_aux_metrics,
    collect_fid_latents,
)
from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.interventions import (
    patch_latents,
    select_control_groups,
)
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.fidelity import (
    angular_error_deg,
    build_directional_head,
    collect_fidelity_set,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def resolve_donor_level(z_dev: np.ndarray, metrics_dev: dict[str, np.ndarray], cuts: dict[str, float], latent: int) -> tuple[float, bool, int]:
    """Median nonzero activation of `latent` among `cuts`-masked concept_dev events.

    Returns (value, defined, n_nonzero); defined=False (value=0.0) when the latent never
    fires in that class. Callers must decide whether that is expected or a config error."""
    mask = mask_from_cuts(metrics_dev, cuts)
    vals = z_dev[mask, latent]
    nonzero = vals[vals > 0]
    if nonzero.size == 0:
        return 0.0, False, 0
    return float(np.median(nonzero)), True, int(nonzero.size)


def density_exclusion_set(z: np.ndarray, firing_rate_threshold: float, top_decile_frac: float) -> set[int]:
    """Latents excluded from control pools on a pure density criterion.

    A latent is excluded if its firing rate or its mean nonzero activation is high
    (top decile). This is independent of any response-shape filter, since dense latents
    can have large removal/writing effects regardless of response shape."""
    firing_rate = (z > 0).mean(axis=0)
    mean_nonzero = np.zeros(z.shape[1], dtype=np.float64)
    for j in range(z.shape[1]):
        col = z[:, j]
        nz = col[col > 0]
        mean_nonzero[j] = float(nz.mean()) if nz.size else 0.0
    decile_threshold = float(np.percentile(mean_nonzero, top_decile_frac * 100))
    dense = (firing_rate > firing_rate_threshold) | (mean_nonzero >= decile_threshold)
    return set(np.flatnonzero(dense).tolist())


def _z_score(target: float, controls: list[float]) -> float:
    arr = np.asarray(controls, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    std = float(arr.std(ddof=0))
    if std <= 0:
        return float("inf") if target > float(arr.mean()) else (float("-inf") if target < float(arr.mean()) else 0.0)
    return (target - float(arr.mean())) / std


def _control_stats(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {"mean": float("nan"), "median": float("nan"), "std": float("nan"), "max": float("nan")}
    return {"mean": float(finite.mean()), "median": float(np.median(finite)), "std": float(finite.std(ddof=0)), "max": float(finite.max())}


def resolve_targets(raw_targets: Any, clean_core_latents: list[int]) -> list[int]:
    if raw_targets == "clean_core":
        return list(clean_core_latents)
    return [int(x) for x in raw_targets]


# ---------------------------------------------------------------------------
# Swap experiments (auxiliary -> clean, clean -> auxiliary, and no-op checks)
# ---------------------------------------------------------------------------

def run_swap_experiment(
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
    fid_aux: dict[str, np.ndarray],
    z_causal: np.ndarray,
    name: str,
    ops: list[tuple[int, str, float]],
    recipient_cuts: dict[str, float],
    donor_cuts: dict[str, float],
    n_controls: int,
    exclude_pool: set[int],
    is_sanity: bool,
    device: torch.device,
    batch_size: int,
    out_dir: Path,
    rng_seed: int,
) -> dict[str, Any]:
    recipient_mask = mask_from_cuts(fid_aux, recipient_cuts)
    donor_mask = mask_from_cuts(fid_aux, donor_cuts)
    delta_t, shift_t = patch_latents(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, ops, device, batch_size)

    target_pos = float(np.mean(delta_t[recipient_mask])) if recipient_mask.any() else float("nan")
    target_neg = float(np.mean(delta_t[donor_mask])) if donor_mask.any() else float("nan")
    target_diff = target_pos - target_neg

    rows: list[dict[str, Any]] = [{
        "experiment": name, "role": "target", "control_id": "", "n_recipient": int(recipient_mask.sum()),
        "n_donor": int(donor_mask.sum()), "delta_recipient": target_pos, "delta_donor": target_neg,
        "delta_selectivity": target_diff, "ops": str(ops),
    }]

    if is_sanity:
        write_csv(out_dir / f"{name}.csv", rows)
        summary = {
            "experiment": name, "is_sanity": True, "target_delta_recipient": target_pos,
            "target_delta_donor": target_neg, "n_controls": 0,
        }
        write_json(out_dir / f"{name}_summary.json", summary)
        return summary

    target_latents = [op[0] for op in ops]
    control_groups = select_control_groups(
        z_causal, target_latents, n_controls, mode="matched_firing_rate",
        exclude_latents=sorted(exclude_pool), rng_seed=rng_seed,
    )
    ctrl_pos: list[float] = []
    ctrl_neg: list[float] = []
    for gi, grp in enumerate(control_groups):
        ops_ctrl = [(int(grp[i]), ops[i][1], ops[i][2]) for i in range(len(ops))]
        delta_c, _shift_c = patch_latents(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, ops_ctrl, device, batch_size)
        cp = float(np.mean(delta_c[recipient_mask])) if recipient_mask.any() else float("nan")
        cn = float(np.mean(delta_c[donor_mask])) if donor_mask.any() else float("nan")
        ctrl_pos.append(cp)
        ctrl_neg.append(cn)
        rows.append({
            "experiment": name, "role": "control", "control_id": gi, "n_recipient": int(recipient_mask.sum()),
            "n_donor": int(donor_mask.sum()), "delta_recipient": cp, "delta_donor": cn,
            "delta_selectivity": cp - cn, "ops": str(ops_ctrl),
        })
    write_csv(out_dir / f"{name}.csv", rows)

    ctrl_diff = [cp - cn for cp, cn in zip(ctrl_pos, ctrl_neg)]
    z_pos = _z_score(target_pos, ctrl_pos)
    z_diff = _z_score(target_diff, ctrl_diff)
    min_effect = 0.05
    min_z = 2.0
    effect_pass = bool(np.isfinite(target_pos) and abs(target_pos) >= min_effect)
    z_pass = bool(np.isfinite(z_pos) and abs(z_pos) >= min_z)
    selectivity_pass = bool(np.isfinite(target_diff) and np.isfinite(target_neg) and abs(target_pos) > abs(target_neg))
    z_diff_pass = bool(np.isfinite(z_diff) and abs(z_diff) >= min_z)
    concept_causal = bool(effect_pass and z_pass and selectivity_pass and z_diff_pass)
    summary = {
        "experiment": name, "is_sanity": False, "target_latents": target_latents,
        "target_delta_recipient": target_pos, "target_delta_donor": target_neg, "target_selectivity": target_diff,
        "z_positive_vs_controls": z_pos, "z_selectivity_vs_controls": z_diff,
        "control_recipient_mean": _control_stats(ctrl_pos)["mean"], "control_recipient_median": _control_stats(ctrl_pos)["median"],
        "control_recipient_std": _control_stats(ctrl_pos)["std"], "control_recipient_max": _control_stats(ctrl_pos)["max"],
        "effect_floor_pass": effect_pass, "z_pass": z_pass, "selectivity_pass": selectivity_pass, "z_selectivity_pass": z_diff_pass,
        "concept_causal": concept_causal,
        "status": "concept-causal" if concept_causal else "null",
        "n_controls": len(control_groups),
    }
    write_json(out_dir / f"{name}_summary.json", summary)
    print(f"  {name}: Δrecipient={target_pos:+.4f}° Δdonor={target_neg:+.4f}° z={z_pos:+.2f} sel_z={z_diff:+.2f} -> {summary['status']}")
    return summary


# ---------------------------------------------------------------------------
# Dose-response experiment (z_bs, latent 973)
# ---------------------------------------------------------------------------

def run_scaling_experiment(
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
    fid_aux: dict[str, np.ndarray],
    z_causal: np.ndarray,
    target_latent: int,
    s_values: list[float],
    class_cuts: dict[str, dict[str, float]],
    n_controls: int,
    exclude_pool: set[int],
    device: torch.device,
    batch_size: int,
    out_dir: Path,
    rng_seed: int,
) -> list[dict[str, Any]]:
    class_masks = {name: mask_from_cuts(fid_aux, cuts) for name, cuts in class_cuts.items()}
    control_groups = select_control_groups(
        z_causal, [target_latent], n_controls, mode="matched_firing_rate",
        exclude_latents=sorted(exclude_pool), rng_seed=rng_seed,
    )
    control_latents = [grp[0] for grp in control_groups]

    rows: list[dict[str, Any]] = []
    dose_response: dict[float, dict[str, Any]] = {}
    for s in s_values:
        delta_t, _shift_t = patch_latents(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, [(target_latent, "scale", s)], device, batch_size)
        target_by_class = {name: float(np.mean(delta_t[m])) if m.any() else float("nan") for name, m in class_masks.items()}
        rows.append({"s": s, "role": "target", "control_id": "", "latent": target_latent, **{f"delta_{k}": v for k, v in target_by_class.items()}})

        ctrl_by_class: dict[str, list[float]] = {name: [] for name in class_masks}
        for ci, cid in enumerate(control_latents):
            delta_c, _shift_c = patch_latents(backbone, head_model, sae, layer, mu, sigma, fid_x, fid_l, fid_base, fid_truths, [(int(cid), "scale", s)], device, batch_size)
            row = {"s": s, "role": "control", "control_id": ci, "latent": int(cid)}
            for name, m in class_masks.items():
                v = float(np.mean(delta_c[m])) if m.any() else float("nan")
                row[f"delta_{name}"] = v
                ctrl_by_class[name].append(v)
            rows.append(row)

        dose_response[s] = {
            "target": target_by_class,
            "z": {name: _z_score(target_by_class[name], ctrl_by_class[name]) for name in class_masks},
            "control_mean": {name: _control_stats(ctrl_by_class[name])["mean"] for name in class_masks},
            "control_median": {name: _control_stats(ctrl_by_class[name])["median"] for name in class_masks},
        }
        print(f"  s={s}: " + " ".join(f"{name}={target_by_class[name]:+.4f}°(z={dose_response[s]['z'][name]:+.2f})" for name in class_masks))

    write_csv(out_dir / "scaling_per_control.csv", rows)
    write_json(out_dir / "scaling_dose_response.json", {str(s): v for s, v in dose_response.items()})

    # Slope and monotonicity per class, on each side of s=1.
    slope_rows = []
    s_arr = np.asarray(s_values, dtype=np.float64)
    for name in class_masks:
        deltas = np.asarray([dose_response[s]["target"][name] for s in s_values], dtype=np.float64)
        order = np.argsort(s_arr)
        s_sorted, d_sorted = s_arr[order], deltas[order]
        below = s_sorted <= 1.0
        above = s_sorted >= 1.0
        slope_below = float(np.polyfit(s_sorted[below], d_sorted[below], 1)[0]) if below.sum() >= 2 else float("nan")
        slope_above = float(np.polyfit(s_sorted[above], d_sorted[above], 1)[0]) if above.sum() >= 2 else float("nan")
        diffs = np.diff(d_sorted)
        monotonic = bool(np.all(diffs >= -1e-9) or np.all(diffs <= 1e-9))
        slope_rows.append({
            "class": name, "slope_below_s1": slope_below, "slope_above_s1": slope_above,
            "monotonic_across_schedule": monotonic, "delta_at_s0": float(dose_response[0.0]["target"][name]) if 0.0 in dose_response else float("nan"),
            "delta_at_s1": float(dose_response[1.0]["target"][name]) if 1.0 in dose_response else float("nan"),
        })
    write_csv(out_dir / "scaling_slopes.csv", slope_rows)
    return slope_rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _collect_fidelity(cfg: dict[str, Any], head_model: torch.nn.Module, data_dir: Path, batch_size: int, device: torch.device, seed: int):
    causal_cfg = cfg["causal_ablation"]
    c_start, c_end = resolve_split(causal_cfg.get("split", "causal_test"))
    split_events = effective_window_size(c_start, c_end, batch_size)
    n_fidelity = int(causal_cfg.get("n_fidelity_events") or split_events)
    n_fidelity = min(n_fidelity, split_events)
    np.random.seed(seed)
    print(f"Collecting {n_fidelity} fidelity events from causal_test [{c_start},{c_end})...")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(head_model, data_dir, n_fidelity, batch_size, device, start=c_start, end=c_end)
    fid_aux = _collect_fidelity_aux_metrics(fid_x, fid_l)
    return fid_x, fid_l, fid_truths, fid_base, fid_aux


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "auto"))
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    layer = int(cfg["activations"].get("layer", 8))
    seed = int(cfg["activations"].get("random_seed", 123))
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Output: {out_dir}")

    np.random.seed(seed)
    torch.manual_seed(seed)

    sae_path = Path(cfg["paths"]["sae_checkpoint"])
    sae, mu, sigma, sae_ckpt = load_sae(sae_path, device)
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found; removal_writing requires the fine-tuned directional head.")

    cache_root = Path(cfg["paths"]["cache_root"])
    data_dir = Path(cfg["paths"]["data_dir"])

    # concept_dev is used only for donor levels and density statistics, never for causal numbers.
    print("Loading/collecting concept_dev layer-8 activations (donor levels only)...")
    acts_by_layer, _d, _c, _l, metrics_dev, _m = collect_or_load_split(
        model=backbone, data_dir=data_dir, split_name="concept_dev", layers=[layer],
        batch_size=batch_size, device=device, output_root=cache_root, use_cache=bool(cfg["activations"].get("use_cache", True)),
        random_seed=seed,
    )
    z_dev = encode_sae(sae, acts_by_layer[layer].float(), mu, sigma, device, batch_size)

    fid_x, fid_l, fid_truths, fid_base, fid_aux = _collect_fidelity(cfg, head, data_dir, batch_size, device, seed)
    z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)

    controls_cfg = cfg.get("controls", {})
    density_excluded = density_exclusion_set(
        z_causal, float(controls_cfg.get("density_firing_rate_threshold", 0.30)), float(controls_cfg.get("density_top_decile_frac", 0.90)),
    )
    print(f"Density-based control exclusion (firing_rate>{controls_cfg.get('density_firing_rate_threshold', 0.30)} OR "
          f"mean-nonzero in top {100*(1 - float(controls_cfg.get('density_top_decile_frac', 0.90))):.0f}%): {len(density_excluded)} latents excluded.")

    if "scaling" in cfg:
        scaling_cfg = cfg["scaling"]
        target_latent = int(scaling_cfg["target_latent"])
        s_values = [float(s) for s in scaling_cfg["s_values"]]
        class_cuts = scaling_cfg["classes"]
        n_controls = int(controls_cfg.get("n", 20))
        exclude_pool = density_excluded | {target_latent}
        print(f"Control-pool exclusion for dose-response target {target_latent}: {len(exclude_pool)} latents excluded.")

        slope_rows = run_scaling_experiment(
            backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal,
            target_latent, s_values, class_cuts, n_controls, exclude_pool, device, batch_size, out_dir,
            int(controls_cfg.get("random_seed", 42)),
        )

        anchor = scaling_cfg.get("sanity_anchor")
        if anchor:
            with (out_dir / "scaling_dose_response.json").open() as f:
                dose = json.load(f)
            s0 = dose[str(float(anchor["s"]))]
            tol = float(anchor.get("tolerance_deg", 0.1))
            for cls_name, expected in anchor["expected"].items():
                observed = float(s0["target"][cls_name])
                ok = abs(observed - float(expected)) <= tol
                print(f"[sanity] s={anchor['s']} {cls_name}: observed={observed:.4f} expected={expected:.4f} ok={ok}")
                if not ok:
                    raise SystemExit(
                        f"Sanity anchor failed: s={anchor['s']} {cls_name} observed {observed:.4f} != "
                        f"expected {expected:.4f} (tol {tol}). Stopping before using the rest of the schedule."
                    )
        write_json(out_dir / "metadata.json", {"cfg": cfg, "density_excluded": sorted(density_excluded), "slopes": slope_rows})
        print(json.dumps({"out_dir": str(out_dir), "mode": "scaling"}, indent=2))
        return

    # --- swap-experiment mode (writing experiments and no-op checks) ---
    classes = cfg["classes"]
    clean_core_latents = [int(x) for x in cfg.get("clean_core_latents", [])]
    n_controls = int(controls_cfg.get("n", 20))
    rng_seed = int(controls_cfg.get("random_seed", 42))

    donor_level_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for exp in cfg["experiments"]:
        name = str(exp["name"])
        print(f"\n=== {name} ===")
        recipient_cuts = classes[exp["recipient"]]
        donor_cuts = classes[exp["donor"]]
        targets = resolve_targets(exp["targets"], clean_core_latents)
        allow_zero_donor = bool(exp.get("allow_zero_donor", False))

        ops: list[tuple[int, str, float]] = []
        for latent in targets:
            value, defined, n_nonzero = resolve_donor_level(z_dev, metrics_dev, donor_cuts, latent)
            donor_level_rows.append({
                "experiment": name, "latent": latent, "donor_class": exp["donor"], "value": value,
                "defined": defined, "n_nonzero_donor_events": n_nonzero,
            })
            if not defined and not allow_zero_donor:
                raise SystemExit(
                    f"Experiment {name!r}: latent {latent} never fires in donor class {exp['donor']!r} on "
                    f"concept_dev -- donor level undefined. Set allow_zero_donor if this is expected."
                )
            if not defined:
                print(f"  ** latent {latent} never fires in donor class {exp['donor']!r} on concept_dev; using donor level 0.0 (coincides with zeroing). **")
            ops.append((latent, "set", value))
        for latent in exp.get("extra_zero", []):
            ops.append((int(latent), "zero", 0.0))

        target_latents_for_exclusion = [op[0] for op in ops]
        exclude_pool = density_excluded | set(target_latents_for_exclusion) | {973}
        summary = run_swap_experiment(
            backbone, head, sae, layer, mu, sigma, fid_x, fid_l, fid_truths, fid_base, fid_aux, z_causal,
            name, ops, recipient_cuts, donor_cuts, n_controls, exclude_pool, bool(exp.get("is_sanity", False)),
            device, batch_size, out_dir, rng_seed,
        )
        summaries.append(summary)
        if exp.get("is_sanity"):
            noop_floor = float(exp.get("sanity_noop_floor_deg", cfg.get("thresholds", {}).get("sanity_noop_floor_deg", 0.05)))
            hard_criterion = bool(exp.get("sanity_hard_criterion", True))
            over_floor = abs(summary["target_delta_recipient"]) > noop_floor
            if over_floor and hard_criterion:
                raise SystemExit(
                    f"No-op sanity check {name!r} failed: |Δ|={abs(summary['target_delta_recipient']):.4f}° "
                    f"exceeds the {noop_floor}° floor -- donor-level computation or the write-mode hook path is suspect."
                )
            elif over_floor:
                print(
                    f"  ** no-op sanity {name!r} exceeds the {noop_floor}° floor (|Δ|={abs(summary['target_delta_recipient']):.4f}°) "
                    f"but sanity_hard_criterion=false for this check -- reported as a diagnostic, not treated as a hook/pipeline failure. **"
                )
            else:
                print(f"  no-op sanity OK: |Δ|={abs(summary['target_delta_recipient']):.4f}° <= {noop_floor}°")

    write_csv(out_dir / "donor_levels.csv", donor_level_rows)
    write_csv(out_dir / "removal_writing_summary.csv", summaries)
    write_json(out_dir / "metadata.json", {"cfg": cfg, "density_excluded": sorted(density_excluded)})
    print(json.dumps({"out_dir": str(out_dir), "mode": "swap", "n_experiments": len(summaries)}, indent=2))


if __name__ == "__main__":
    main()
