#!/usr/bin/env python
"""Exhaustive removal sweep over the dense charge-monotonic pool (z_bs search).

Ranking dense charge-monotonic latents by decoder-norm share is degenerate
because the SAE decoder columns are unit-normalized. This script therefore
does not pre-select candidates: it removes every member of each dictionary
seed's dense charge-monotonic pool, plus the geometric analogue, using the
same data splits, cuts, device, and intervention helpers as
replicate_brightness_support. It supports the identification of the
brightness-associated support latent z_bs (Appendix C.2).
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.atlas.replicate_readouts_across_dictionaries import (
    cosine_best,
    decoder_matrix_in_seed1_frame,
)
from experiments.atlas.replicate_brightness_support import (
    AUX_CUTS,
    CLEAN_CUTS,
    S_VALUES,
    BRIGHTNESS_SUPPORT_SEED1_LATENT,
    Manifest,
    _finite_float,
    decoder_norm_shares,
    firing_stats,
    is_v_shape,
    load_response_scores,
    restore_manifest,
    run_or_load_step,
    select_brightness_support_candidates,
    write_json,
)


SUMMARY_HEADER = [
    "display_seed",
    "latent",
    "chms",
    "firing_rate",
    "in_density_excluded",
    "cosine_to_seed1_973",
    "delta_pos_clean",
    "delta_neg_aux",
    "is_support_coordinate",
    "was_in_candidates",
]

REPORTED_BRIGHTNESS_SUPPORT_COORDINATES = {1: 973, 2: 119, 3: 661, 4: 781}
REPRODUCTION_CRITERIA = {
    (1, 973): 13.512,
    (2, 119): 14.811,
    (3, 144): 9.823,
    (3, 661): 11.610,
    (4, 781): 14.587,
}
REPRODUCTION_TOLERANCE_DEG = 0.15


def _seed_dir_for(out_dir: Path, display_seed: int) -> Path:
    seed_dir = out_dir / f"seed{display_seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    return seed_dir


def _criterion_failed(seed_dir: Path, data: dict[str, Any]) -> None:
    (seed_dir / "CRITERION_FAILED.txt").write_text(json.dumps(data, indent=2, default=str) + "\n")


def _abort_if_criterion_failed(seed_dir: Path) -> None:
    marker = seed_dir / "CRITERION_FAILED.txt"
    if marker.exists():
        raise SystemExit(f"Criterion failed; see {marker}")


def _candidate_records_by_latent(records: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    return {int(r["latent"]): dict(r) for r in records}


def _rank_sweep_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (-_finite_float(r.get("delta_pos_clean")), int(r["latent"])))


def build_support_coordinate_summary(sweep_rows: list[dict[str, Any]], reported_support_coordinate: int) -> dict[str, Any]:
    """Select the support coordinate with maximal clean-event delta and summarize its nearest competitor."""
    ranked = _rank_sweep_rows(sweep_rows)
    if not ranked:
        raise ValueError("Cannot select a support_coordinate from an empty sweep.")
    support_coordinate_row = ranked[0]
    support_coordinate = int(support_coordinate_row["latent"])
    support_coordinate_delta = _finite_float(support_coordinate_row.get("delta_pos_clean"))
    second = ranked[1] if len(ranked) > 1 else None
    second_latent = int(second["latent"]) if second is not None else None
    second_delta = _finite_float(second.get("delta_pos_clean")) if second is not None else float("nan")
    reported_rows = [r for r in ranked if int(r["latent"]) == int(reported_support_coordinate)]
    reported_delta = _finite_float(reported_rows[0].get("delta_pos_clean")) if reported_rows else float("nan")
    beats_reported = bool(
        support_coordinate != int(reported_support_coordinate)
        and np.isfinite(support_coordinate_delta)
        and np.isfinite(reported_delta)
        and support_coordinate_delta > reported_delta
    )
    return {
        "support_coordinate": support_coordinate,
        "delta_pos_clean": support_coordinate_delta,
        "support_coordinate_equals": support_coordinate_equals(support_coordinate, reported_support_coordinate),
        "reported_support_coordinate": int(reported_support_coordinate),
        "reported_delta_pos_clean": reported_delta,
        "beats_support_coordinate": beats_reported,
        "second_best": second_latent,
        "second_best_delta_pos_clean": second_delta,
        "gap_to_second_best": support_coordinate_delta - second_delta if second is not None else float("nan"),
        "n_pool_members_above_1deg": int(sum(_finite_float(r.get("delta_pos_clean")) > 1.0 for r in ranked)),
        "ranked_latents": [int(r["latent"]) for r in ranked],
    }


def support_coordinate_equals(support_coordinate: int, reported_support_coordinate: int) -> bool:
    return bool(int(support_coordinate) == int(reported_support_coordinate))


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_HEADER})


def _write_sweep_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    header = ["latent", "delta_pos_clean", "delta_neg_aux"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in header})


def _write_markdown_report(path: Path, rows: list[dict[str, Any]], support_coordinates: dict[int, dict[str, Any]]) -> None:
    seeds = sorted(support_coordinates)
    headline_bits = []
    for seed in seeds:
        support_coordinate = int(support_coordinates[seed]["support_coordinate"])
        reported = int(support_coordinates[seed]["reported_support_coordinate"])
        verb = "CONFIRMS" if bool(support_coordinates[seed]["support_coordinate_equals"]) else "OVERTURNS"
        if verb == "CONFIRMS":
            headline_bits.append(f"seed {seed} CONFIRMS {reported}")
        else:
            headline_bits.append(f"seed {seed} OVERTURNS {reported} -> {support_coordinate}")

    lines = [
        "# z_bs Pool Sweep",
        "",
        "Headline: " + "; ".join(headline_bits) + ".",
        "",
    ]
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(int(row["display_seed"]), []).append(row)

    for seed in sorted(by_seed):
        status = "CONFIRMS" if bool(support_coordinates[seed]["support_coordinate_equals"]) else "OVERTURNS"
        lines.extend([
            f"## Seed {seed}: {status}",
            "",
            "| rank | latent | chms | firing_rate | cosine_to_seed1_973 | delta_pos_clean | delta_neg_aux | support_coordinate | in_candidates |",
            "|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
        ])
        ranked = sorted(by_seed[seed], key=lambda r: (-_finite_float(r["delta_pos_clean"]), int(r["latent"])))
        for rank, row in enumerate(ranked, start=1):
            lines.append(
                f"| {rank} | {int(row['latent'])} | {_finite_float(row['chms']):.3f} | "
                f"{_finite_float(row['firing_rate']):.3f} | {_finite_float(row['cosine_to_seed1_973']):.3f} | "
                f"{_finite_float(row['delta_pos_clean']):.3f} | {_finite_float(row['delta_neg_aux']):.3f} | "
                f"{bool(row['is_support_coordinate'])} | {bool(row['was_in_candidates'])} |"
            )
        if "dose_response" in support_coordinates[seed]:
            lines.append("")
            lines.append(f"New-support_coordinate dose v_shape: {bool(support_coordinates[seed]['v_shape'])}")
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n")


def _decoder_cosines_to_seed1(seed_dec: np.ndarray, seed1_dec: np.ndarray) -> np.ndarray:
    target = seed1_dec[:, BRIGHTNESS_SUPPORT_SEED1_LATENT]
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    mat = seed_dec / np.maximum(np.linalg.norm(seed_dec, axis=0, keepdims=True), 1e-12)
    return target @ mat


def _write_reproduction_criterions(seed_dir: Path, display_seed: int, sweep_rows: list[dict[str, Any]]) -> None:
    by_latent = _candidate_records_by_latent(sweep_rows)
    failures = []
    for (seed, latent), target in REPRODUCTION_CRITERIA.items():
        if seed != display_seed:
            continue
        observed = _finite_float(by_latent.get(latent, {}).get("delta_pos_clean"))
        passed = bool(np.isfinite(observed) and abs(observed - target) <= REPRODUCTION_TOLERANCE_DEG)
        criterion = {
            "criterion": "reproduce_delta_pos_clean",
            "passed": passed,
            "display_seed": int(display_seed),
            "latent": int(latent),
            "delta_pos_clean": observed,
            "target": float(target),
            "tolerance": float(REPRODUCTION_TOLERANCE_DEG),
        }
        write_json(seed_dir / f"reproduction_criterion_latent{latent}.json", criterion)
        if not passed:
            failures.append(criterion)
    if failures:
        failed = {"criterion": "reproduce_delta_pos_clean", "passed": False, "failures": failures}
        _criterion_failed(seed_dir, failed)
        raise RuntimeError(f"reproduction criterion failed for seed {display_seed}")


def _default_output_dir(cfg: dict[str, Any]) -> Path:
    configured = Path(cfg["paths"]["output_dir"])
    if configured.name == "cross_seed_brightness_support":
        return configured.with_name("brightness_support_pool_sweep")
    return configured


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", default=None, help="Comma-separated display_seed values from config.")
    args = ap.parse_args()

    from experiments.atlas.validate_readouts import load_sae, resolve_device
    from experiments.direction_head.removal_writing_dose import _collect_fidelity, collect_fid_latents, density_exclusion_set
    from nu_foundation_model_sae.cache import collect_or_load_split
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
    from nu_foundation_model_sae.concept_validation.interventions import patch_latents
    from nu_foundation_model_sae.fidelity import build_directional_head
    from nu_foundation_model_sae.io import load_config, load_polarbert_model

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "cpu"))
    if str(device) != "cpu":
        raise SystemExit("brightness_support_pool_sweep is frozen to CPU. Pass --device cpu.")

    out_dir = Path(args.output_dir) if args.output_dir is not None else _default_output_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: Manifest = restore_manifest(out_dir / "manifest.json")
    layer = int(cfg["activations"].get("layer", 8))
    bs = int(cfg["activations"].get("data_batch_size", 128))
    seed = int(cfg["activations"].get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)

    seed_entries = cfg["seeds"]
    if args.seeds:
        selected = {int(x.strip()) for x in args.seeds.split(",") if x.strip()}
        seed_entries = [s for s in seed_entries if int(s["display_seed"]) in selected]
    if not seed_entries:
        raise SystemExit("No seeds selected.")
    if not any(int(s["display_seed"]) == 1 for s in cfg["seeds"]):
        raise SystemExit("Config must include display seed 1 as the z_bs reference.")

    seed1_entry = next(s for s in cfg["seeds"] if int(s["display_seed"]) == 1)
    seed1_sae, _seed1_mu, seed1_sigma, _ = load_sae(Path(seed1_entry["checkpoint"]), device)
    seed1_dec = decoder_matrix_in_seed1_frame(seed1_sae, seed1_sigma, seed1_sigma)

    print(f"Device: {device}", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Seeds: {[int(s['display_seed']) for s in seed_entries]}", flush=True)

    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head.")
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = False

    # concept_dev (discovery split) supplies the response-score inputs and the
    # activation cache path. It is not used for intervention deltas, which are
    # computed on causal_test below.
    _acts, _d, _c, _l, _metrics_dev, _m = collect_or_load_split(
        model=backbone,
        data_dir=Path(cfg["paths"]["data_dir"]),
        split_name="concept_dev",
        layers=[layer],
        batch_size=bs,
        device=device,
        output_root=Path(cfg["paths"]["cache_root"]),
        use_cache=bool(cfg["activations"].get("use_cache", True)),
        random_seed=seed,
    )

    fid_x, fid_l, fid_truths, fid_base, fid_aux = _collect_fidelity(
        cfg, head, Path(cfg["paths"]["data_dir"]), bs, device, seed
    )
    clean_mask = mask_from_cuts(fid_aux, CLEAN_CUTS)
    aux_mask = mask_from_cuts(fid_aux, AUX_CUTS)

    loaded: dict[int, dict[str, Any]] = {}
    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        if display_seed == 1:
            sae, mu, sigma = seed1_sae, _seed1_mu, seed1_sigma
        else:
            sae, mu, sigma, _ = load_sae(Path(entry["checkpoint"]), device)
        loaded[display_seed] = {"entry": entry, "sae": sae, "mu": mu, "sigma": sigma}

    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        seed_dir = _seed_dir_for(out_dir, display_seed)
        obj = loaded[display_seed]
        sae, mu, sigma = obj["sae"], obj["mu"], obj["sigma"]
        print(f"\n=== Seed {display_seed} (checkpoint seed {entry['checkpoint_seed']}) ===", flush=True)

        z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, bs)
        density_excluded = density_exclusion_set(z_causal, 0.30, 0.90)
        firing_rates = (z_causal > 0).mean(axis=0)
        norm_shares = decoder_norm_shares(sae)
        response_scores = load_response_scores(Path(entry["response_scores"]))
        response_rows = [{"latent": k, **v} for k, v in sorted(response_scores.items())]
        seed_dec = decoder_matrix_in_seed1_frame(sae, sigma, seed1_sigma)
        cosines = _decoder_cosines_to_seed1(seed_dec, seed1_dec)

        def _pool(sdir: Path) -> dict[str, Any]:
            geom_best, geom_cos = cosine_best(seed_dec, seed1_dec, BRIGHTNESS_SUPPORT_SEED1_LATENT)
            full = select_brightness_support_candidates(
                response_rows,
                firing_rates,
                norm_shares,
                density_excluded,
                int(geom_best),
                keep=int(len(norm_shares) + 1),
            )
            prior = select_brightness_support_candidates(
                response_rows,
                firing_rates,
                norm_shares,
                density_excluded,
                int(geom_best),
                keep=3,
            )
            prior_latents = {int(x) for x in prior["candidate_latents"]}
            pool_members = []
            for row in full["kept_candidates"]:
                latent = int(row["latent"])
                pool_members.append({
                    "latent": latent,
                    "chms": _finite_float(row.get("chms")),
                    "firing_rate": _finite_float(row.get("firing_rate")),
                    "in_density_excluded": bool(row.get("in_density_excluded")),
                    "cosine_to_seed1_973": float(cosines[latent]),
                    "was_in_candidates": bool(latent in prior_latents),
                })
            pool_by_latent = _candidate_records_by_latent(pool_members)
            candidate_records = []
            for latent in [int(x) for x in full["candidate_latents"]]:
                if latent in pool_by_latent:
                    record = dict(pool_by_latent[latent])
                else:
                    fr, _mnz = firing_stats(z_causal, latent)
                    record = {
                        "latent": latent,
                        "chms": _finite_float(response_scores.get(latent, {}).get("chms")),
                        "firing_rate": fr,
                        "in_density_excluded": bool(latent in density_excluded),
                        "cosine_to_seed1_973": float(cosines[latent]),
                        "was_in_candidates": bool(latent in prior_latents),
                    }
                candidate_records.append(record)
            out = {
                "display_seed": display_seed,
                "checkpoint_seed": int(entry["checkpoint_seed"]),
                "geom_best_latent": int(geom_best),
                "geom_best_cosine": float(geom_cos),
                "pool_size": int(full["pool_size"]),
                "pool_members": pool_members,
                "candidate_latents": [int(x) for x in full["candidate_latents"]],
                "candidate_records": candidate_records,
                "prior_candidate_latents": [int(x) for x in prior["candidate_latents"]],
                "density_exclusion_count": int(len(density_excluded)),
                "chms_min": 0.85,
                "dense_firing_rate_min": 0.30,
            }
            write_json(sdir / "pool.json", out)
            write_json(seed_dir / "pool.json", out)
            return out

        pool = run_or_load_step(f"seed{display_seed}_pool", _pool, manifest, out_dir)
        _abort_if_criterion_failed(seed_dir)
        if pool is None:
            raise SystemExit(f"Seed {display_seed} pool step failed.")
        candidate_latents = [int(x) for x in pool["candidate_latents"]]

        def ablate_delta(latent: int) -> np.ndarray:
            delta, _shift = patch_latents(
                backbone,
                head,
                sae,
                layer,
                mu,
                sigma,
                fid_x,
                fid_l,
                fid_base,
                fid_truths,
                [(int(latent), "zero", 0.0)],
                device,
                bs,
            )
            return np.asarray(delta)

        def scale_delta(latent: int, s: float) -> np.ndarray:
            delta, _shift = patch_latents(
                backbone,
                head,
                sae,
                layer,
                mu,
                sigma,
                fid_x,
                fid_l,
                fid_base,
                fid_truths,
                [(int(latent), "scale", float(s))],
                device,
                bs,
            )
            return np.asarray(delta)

        def _sweep(sdir: Path) -> dict[str, Any]:
            rows = []
            for latent in candidate_latents:
                d = ablate_delta(latent)
                row = {
                    "latent": int(latent),
                    "delta_pos_clean": float(np.mean(d[clean_mask])) if clean_mask.any() else float("nan"),
                    "delta_neg_aux": float(np.mean(d[aux_mask])) if aux_mask.any() else float("nan"),
                }
                rows.append(row)
                print(
                    f"  latent {latent}: dpos={row['delta_pos_clean']:.3f} dneg={row['delta_neg_aux']:.3f}",
                    flush=True,
                )
            rows = _rank_sweep_rows(rows)
            out = {"display_seed": display_seed, "sweep": rows}
            write_json(sdir / "sweep.json", out)
            write_json(seed_dir / "sweep.json", out)
            _write_sweep_csv(seed_dir / "sweep.csv", rows)
            _write_reproduction_criterions(seed_dir, display_seed, rows)
            return out

        sweep = run_or_load_step(f"seed{display_seed}_sweep", _sweep, manifest, out_dir)
        _abort_if_criterion_failed(seed_dir)
        if sweep is None:
            raise SystemExit(f"Seed {display_seed} sweep step failed.")

        def _support_coordinate(sdir: Path) -> dict[str, Any]:
            reported = REPORTED_BRIGHTNESS_SUPPORT_COORDINATES[display_seed]
            out = build_support_coordinate_summary(sweep["sweep"], reported)
            write_json(sdir / "support_coordinate.json", out)
            write_json(seed_dir / "support_coordinate.json", out)
            return out

        support_coordinate = run_or_load_step(f"seed{display_seed}_support_coordinate", _support_coordinate, manifest, out_dir)
        if support_coordinate is None:
            raise SystemExit(f"Seed {display_seed} support_coordinate step failed.")

        if bool(support_coordinate["beats_support_coordinate"]):
            def _dose(sdir: Path) -> dict[str, Any]:
                latent = int(support_coordinate["support_coordinate"])
                dose: dict[str, Any] = {}
                for s in S_VALUES:
                    d = scale_delta(latent, s)
                    dose[str(s)] = {
                        "delta_pos_clean": float(np.mean(d[clean_mask])) if clean_mask.any() else float("nan"),
                        "delta_neg_aux": float(np.mean(d[aux_mask])) if aux_mask.any() else float("nan"),
                    }
                out = {"support_coordinate": latent, "dose_response": dose, "v_shape": is_v_shape(dose)}
                write_json(sdir / "dose.json", out)
                write_json(seed_dir / "dose.json", out)
                return out

            dose = run_or_load_step(f"seed{display_seed}_dose", _dose, manifest, out_dir)
            if dose is None:
                raise SystemExit(f"Seed {display_seed} dose step failed.")

    def _summary(sdir: Path) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        support_coordinates: dict[int, dict[str, Any]] = {}
        for entry in seed_entries:
            display_seed = int(entry["display_seed"])
            pool = manifest.data.get("payloads", {}).get(f"seed{display_seed}_pool")
            sweep = manifest.data.get("payloads", {}).get(f"seed{display_seed}_sweep")
            support_coordinate = manifest.data.get("payloads", {}).get(f"seed{display_seed}_support_coordinate")
            dose = manifest.data.get("payloads", {}).get(f"seed{display_seed}_dose")
            if not all([pool, sweep, support_coordinate]):
                continue
            if dose:
                support_coordinate = {**support_coordinate, **dose}
            support_coordinates[display_seed] = support_coordinate
            meta = _candidate_records_by_latent(pool["candidate_records"])
            for srow in sweep["sweep"]:
                latent = int(srow["latent"])
                mrow = meta[latent]
                rows.append({
                    "display_seed": display_seed,
                    "latent": latent,
                    "chms": _finite_float(mrow.get("chms")),
                    "firing_rate": _finite_float(mrow.get("firing_rate")),
                    "in_density_excluded": bool(mrow.get("in_density_excluded")),
                    "cosine_to_seed1_973": _finite_float(mrow.get("cosine_to_seed1_973")),
                    "delta_pos_clean": _finite_float(srow.get("delta_pos_clean")),
                    "delta_neg_aux": _finite_float(srow.get("delta_neg_aux")),
                    "is_support_coordinate": bool(latent == int(support_coordinate["support_coordinate"])),
                    "was_in_candidates": bool(mrow.get("was_in_candidates")),
                })
        csv_path = out_dir / "brightness_support_pool_sweep_summary.csv"
        md_path = out_dir / "brightness_support_pool_sweep_report.md"
        write_summary_csv(csv_path, rows)
        _write_markdown_report(md_path, rows, support_coordinates)
        out = {"rows": len(rows), "summary_csv": str(csv_path), "report_md": str(md_path)}
        write_json(sdir / "summary.json", out)
        return out

    summary = run_or_load_step("summary", _summary, manifest, out_dir)
    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest._flush()
    print(json.dumps(summary, indent=2, default=str), flush=True)


if __name__ == "__main__":
    main()
