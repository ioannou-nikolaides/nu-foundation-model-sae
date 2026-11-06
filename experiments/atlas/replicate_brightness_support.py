#!/usr/bin/env python
"""Replication of the brightness-associated support latent z_bs across dictionary seeds.

Replicates z_bs (seed-1 latent 973), the dense charge-tracking direction, in
the four dictionary seeds (display seeds 1-4; Appendix C.2). Matches the
analogue of z_bs in each seed by decoder cosine, then runs removal and dose
response tests (z -> s z). Each seed is split into checkpointable steps
whose results are cached in a manifest.
Inputs: config YAML, one SAE checkpoint per seed, concept and causal splits.
Outputs: per-seed tables and JSON, and a cross-seed summary.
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
from experiments.atlas.step_runner import Manifest, run_step

def _auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    from experiments.atlas.validate_readouts import auroc_from_scores
    return float(auroc_from_scores(labels, scores))


def _tails(d: np.ndarray) -> dict:
    return {"mean": float(np.mean(d)), "median": float(np.median(d)),
            "p95": float(np.percentile(d, 95)), "p99": float(np.percentile(d, 99)),
            "frac_gt5": float(np.mean(d > 5.0))}


def _load_ams(path: Path):
    out = {}
    if not path.exists():
        return out
    for r in csv.DictReader(path.open()):
        try:
            out[int(float(r["latent"]))] = float(r["aux_monotonic_score"])
        except (TypeError, ValueError, KeyError):
            continue
    return out


def _load_chms(path: Path, latent: int):
    if not path.exists():
        return None
    for r in csv.DictReader(path.open()):
        try:
            if int(float(r["latent"])) == latent:
                return float(r["charge_monotonic_score"])
        except (TypeError, ValueError, KeyError):
            continue
    return None


BRIGHTNESS_SUPPORT_SEED1_LATENT = 973
CLEAN_CUTS = {"f_aux_max": 0.05, "q_aux_max": 0.05}
AUX_CUTS = {"f_aux_min": 0.80, "q_aux_min": 0.80}
S_VALUES = [0.0, 0.5, 0.8, 1.0, 1.25, 2.0]

SUMMARY_HEADER = [
    "display_seed",
    "checkpoint_seed",
    "geom_best_latent",
    "geom_best_cosine",
    "runner_up_cosine",
    "support_coordinate",
    "functional_equals_geometric",
    "firing_rate",
    "mean_nonzero",
    "chms",
    "ams",
    "decoder_norm_share",
    "clean_vs_aux_dev_auroc",
    "min_control_auroc",
    "delta_pos_clean",
    "delta_neg_aux",
    "z_vs_controls",
    "dose_s0",
    "dose_s0p5",
    "dose_s0p8",
    "dose_s1",
    "dose_s1p25",
    "dose_s2",
    "v_shape",
    "dense",
    "charge_monotonic",
    "non_selective",
    "damages_both",
    "verdict",
]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")


def _finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _step_payload(manifest: Manifest, name: str) -> Any:
    return manifest.data.get("payloads", {}).get(name)


def run_or_load_step(name: str, fn: Any, manifest: Manifest, out_dir: Path) -> Any:
    if manifest.data.get("steps", {}).get(name, {}).get("status") == "done":
        payload = _step_payload(manifest, name)
        if payload is not None:
            print(f"[step] {name} already done; reusing manifest payload.", flush=True)
            return payload

    def wrapped(sdir: Path) -> Any:
        payload = fn(sdir)
        manifest.data.setdefault("payloads", {})[name] = payload
        manifest._flush()
        return payload

    return run_step(name, wrapped, manifest, out_dir)


def restore_manifest(path: Path) -> Manifest:
    existing = None
    if path.exists():
        existing = json.loads(path.read_text())
    manifest = Manifest(path)
    if existing is not None:
        manifest.data = existing
        manifest._flush()
    manifest.data.setdefault("payloads", {})
    manifest.data.setdefault("steps", {})
    manifest._flush()
    return manifest


def dose_value(dose: dict[Any, Any], s: float, cls: str = "delta_pos_clean") -> float:
    keys = (s, str(s), f"{s:.1f}", f"{s:g}")
    for key in keys:
        if key in dose:
            item = dose[key]
            if isinstance(item, dict):
                return _finite_float(item.get(cls))
            return _finite_float(item)
    return float("nan")


def is_v_shape(dose: dict[Any, Any]) -> bool:
    d0 = dose_value(dose, 0.0)
    d1 = dose_value(dose, 1.0)
    d2 = dose_value(dose, 2.0)
    return bool(d0 > 1.0 and d2 > 1.0 and d1 < 0.5)


def vload_verdict(criteria: dict[str, bool]) -> tuple[str, list[str]]:
    ordered = ["dense", "charge_monotonic", "non_selective", "damages_both"]
    failed = [name for name in ordered if not bool(criteria.get(name, False))]
    return ("V-load" if not failed else "not-V-load", failed)


def _iter_response_rows(rows_or_path: Any) -> list[dict[str, Any]]:
    if isinstance(rows_or_path, (str, Path)):
        with Path(rows_or_path).open(newline="") as f:
            return list(csv.DictReader(f))
    if isinstance(rows_or_path, dict):
        return [dict({"latent": k}, **v) if isinstance(v, dict) else {"latent": k, "chms": v} for k, v in rows_or_path.items()]
    return [dict(r) for r in rows_or_path]


def load_response_scores(path: Path) -> dict[int, dict[str, float]]:
    scores: dict[int, dict[str, float]] = {}
    if not path.exists():
        return scores
    for row in _iter_response_rows(path):
        latent = int(float(row["latent"]))
        scores[latent] = {
            "chms": _finite_float(row.get("chms", row.get("charge_monotonic_score"))),
            "ams": _finite_float(row.get("ams", row.get("aux_monotonic_score"))),
        }
    return scores


def select_brightness_support_candidates(
    response_rows: Any,
    firing_rates: np.ndarray | dict[int, float],
    decoder_norm_shares: np.ndarray | dict[int, float],
    density_excluded: set[int],
    geom_latent: int,
    chms_min: float = 0.85,
    dense_firing_rate_min: float = 0.30,
    keep: int = 3,
) -> dict[str, Any]:
    rows = _iter_response_rows(response_rows)
    pool: list[dict[str, Any]] = []
    for row in rows:
        latent = int(float(row["latent"]))
        chms = _finite_float(row.get("chms", row.get("charge_monotonic_score")))
        fr = _finite_float(firing_rates[latent])
        share = _finite_float(decoder_norm_shares[latent])
        dense = bool(fr >= dense_firing_rate_min or latent in density_excluded)
        if chms >= chms_min and dense:
            pool.append({
                "latent": latent,
                "chms": chms,
                "firing_rate": fr,
                "decoder_norm_share": share,
                "in_density_excluded": bool(latent in density_excluded),
            })
    pool.sort(key=lambda r: (-_finite_float(r["decoder_norm_share"]), int(r["latent"])))
    kept = pool[:keep]
    candidates = []
    for latent in [int(geom_latent)] + [int(r["latent"]) for r in kept]:
        if latent not in candidates:
            candidates.append(latent)
    return {"pool_size": len(pool), "kept_candidates": kept, "candidate_latents": candidates}


def top_cosines(seed_dec: np.ndarray, seed1_dec: np.ndarray, seed1_latent: int, top_k: int = 5) -> list[dict[str, float]]:
    target = seed1_dec[:, seed1_latent]
    target = target / max(float(np.linalg.norm(target)), 1e-12)
    mat = seed_dec / np.maximum(np.linalg.norm(seed_dec, axis=0, keepdims=True), 1e-12)
    sims = target @ mat
    order = np.argsort(-sims)[:top_k]
    return [{"latent": int(i), "cosine": float(sims[i])} for i in order]


def decoder_norm_shares(sae: Any) -> np.ndarray:
    wdec = sae.decoder.weight.detach().cpu().numpy()
    norms = np.linalg.norm(wdec, axis=0).astype(np.float64)
    total = max(float(norms.sum()), 1e-12)
    return norms / total


def firing_stats(z: np.ndarray, latent: int) -> tuple[float, float]:
    col = z[:, latent]
    fr = float(np.mean(col > 0))
    nz = col[col > 0]
    return fr, float(nz.mean()) if nz.size else 0.0


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADER, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in SUMMARY_HEADER})


def write_markdown_report(path: Path, rows: list[dict[str, Any]]) -> None:
    replicated = sum(1 for r in rows if int(r["display_seed"]) in {2, 3, 4} and r["verdict"] == "V-load")
    lines = [
        "# Cross-Seed z_bs Replication",
        "",
        f"Headline: z_bs analog replicates under all four V-LOAD criteria in {replicated}/3 non-reference seeds (display seeds 2-4).",
        "",
        "| display seed | geom best | cosine | support_coordinate | clean delta | aux delta | AUROC | v_shape | verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['display_seed']} | {row['geom_best_latent']} | {float(row['geom_best_cosine']):.3f} | "
            f"{row['support_coordinate']} | {float(row['delta_pos_clean']):.3f} | {float(row['delta_neg_aux']):.3f} | "
            f"{float(row['clean_vs_aux_dev_auroc']):.3f} | {row['v_shape']} | {row['verdict']} |"
        )
    path.write_text("\n".join(lines) + "\n")


def seed_dir_for(out_dir: Path, display_seed: int) -> Path:
    sdir = out_dir / f"seed{display_seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir


def criterion_failed(seed_dir: Path, name: str, data: dict[str, Any]) -> None:
    write_json(seed_dir / f"{name}.json", data)
    (seed_dir / "CRITERION_FAILED.txt").write_text(json.dumps(data, indent=2, default=_json_default) + "\n")


def abort_if_criterion_failed(seed_dir: Path) -> None:
    marker = seed_dir / "CRITERION_FAILED.txt"
    if marker.exists():
        raise SystemExit(f"Criterion failed; see {marker}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seeds", default=None, help="Comma-separated display_seed values from config.")
    args = ap.parse_args()

    from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device
    from experiments.direction_head.removal_writing_dose import (
        _collect_fidelity,
        _control_stats,
        _z_score,
        collect_fid_latents,
        density_exclusion_set,
    )
    from nu_foundation_model_sae.cache import collect_or_load_split
    from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
    from nu_foundation_model_sae.concept_validation.interventions import (
        patch_latents,
        select_control_latents,
    )
    from nu_foundation_model_sae.fidelity import build_directional_head
    from nu_foundation_model_sae.io import load_config, load_polarbert_model

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "cpu"))
    if str(device) != "cpu":
        raise SystemExit("cross_seed_brightness_support is frozen to CPU. Pass --device cpu.")

    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = restore_manifest(out_dir / "manifest.json")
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

    acts, _d, _c, _l, metrics_dev, _m = collect_or_load_split(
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
    dev_clean = mask_from_cuts(metrics_dev, CLEAN_CUTS)
    dev_aux = mask_from_cuts(metrics_dev, AUX_CUTS)
    dev_bin = dev_clean | dev_aux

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
        seed_dir = seed_dir_for(out_dir, display_seed)
        obj = loaded[display_seed]
        sae, mu, sigma = obj["sae"], obj["mu"], obj["sigma"]
        print(f"\n=== Seed {display_seed} (checkpoint seed {entry['checkpoint_seed']}) ===", flush=True)

        def _geometric(sdir: Path) -> dict[str, Any]:
            seed_dec = decoder_matrix_in_seed1_frame(sae, sigma, seed1_sigma)
            geom_best, geom_cos = cosine_best(seed_dec, seed1_dec, BRIGHTNESS_SUPPORT_SEED1_LATENT)
            top5 = top_cosines(seed_dec, seed1_dec, BRIGHTNESS_SUPPORT_SEED1_LATENT, 5)
            runner_up = float(top5[1]["cosine"]) if len(top5) > 1 else float("nan")
            out = {
                "display_seed": display_seed,
                "checkpoint_seed": int(entry["checkpoint_seed"]),
                "geom_best_latent": int(geom_best),
                "geom_best_cosine": float(geom_cos),
                "runner_up_cosine": runner_up,
                "top5_cosines": top5,
            }
            write_json(sdir / "geometric.json", out)
            write_json(seed_dir / "geometric.json", out)
            if display_seed == 1:
                passed = bool(int(geom_best) == BRIGHTNESS_SUPPORT_SEED1_LATENT and abs(float(geom_cos) - 1.0) <= 1e-9)
                criterion = {"criterion": "seed1_identity", "passed": passed, **out}
                write_json(seed_dir / "seed1_identity_criterion.json", criterion)
                if not passed:
                    criterion_failed(seed_dir, "seed1_identity_criterion", criterion)
                    raise RuntimeError("seed-1 identity criterion failed")
            return out

        geom = run_or_load_step(f"seed{display_seed}_geometric", _geometric, manifest, out_dir)
        abort_if_criterion_failed(seed_dir)
        if geom is None:
            raise SystemExit(f"Seed {display_seed} geometric step failed.")

        z_dev = encode_sae(sae, acts[layer].float(), mu, sigma, device, bs)
        z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, bs)
        density_excluded = density_exclusion_set(z_causal, 0.30, 0.90)
        firing_rates = (z_causal > 0).mean(axis=0)
        norm_shares = decoder_norm_shares(sae)
        response_scores = load_response_scores(Path(entry["response_scores"]))
        response_rows = [{"latent": k, **v} for k, v in sorted(response_scores.items())]
        seed_dec = decoder_matrix_in_seed1_frame(sae, sigma, seed1_sigma)

        def _candidates(sdir: Path) -> dict[str, Any]:
            out = select_brightness_support_candidates(
                response_rows,
                firing_rates,
                norm_shares,
                density_excluded,
                int(geom["geom_best_latent"]),
            )
            out = {
                **out,
                "geom_best_latent": int(geom["geom_best_latent"]),
                "density_exclusion_count": int(len(density_excluded)),
                "chms_min": 0.85,
                "dense_firing_rate_min": 0.30,
            }
            write_json(sdir / "candidates.json", out)
            write_json(seed_dir / "candidates.json", out)
            if display_seed == 3 and 144 not in out["candidate_latents"]:
                criterion = {"criterion": "seed3_known_answer_candidate", "passed": False, **out}
                criterion_failed(seed_dir, "seed3_known_answer_criterion", criterion)
                raise RuntimeError("seed-3 known-answer candidate criterion failed")
            if display_seed == 3:
                write_json(seed_dir / "seed3_known_answer_candidate_criterion.json", {
                    "criterion": "seed3_known_answer_candidate",
                    "passed": True,
                    "candidate_latents": out["candidate_latents"],
                })
            return out

        cand = run_or_load_step(f"seed{display_seed}_candidates", _candidates, manifest, out_dir)
        abort_if_criterion_failed(seed_dir)
        if cand is None:
            raise SystemExit(f"Seed {display_seed} candidates step failed.")
        candidate_latents = [int(x) for x in cand["candidate_latents"]]

        def _characterize(sdir: Path) -> dict[str, Any]:
            rows: dict[str, Any] = {}
            for latent in candidate_latents:
                fr, mnz = firing_stats(z_causal, latent)
                chms = _load_chms(Path(entry["response_scores"]), latent)
                ams_map = _load_ams(Path(entry["response_scores"]))
                controls = select_control_latents(z_causal, latent, 20, exclude=sorted(density_excluded))
                ctrl_au = [_auroc(dev_clean[dev_bin], z_dev[dev_bin, int(c)]) for c in controls]
                target = seed1_dec[:, BRIGHTNESS_SUPPORT_SEED1_LATENT]
                a = target / max(float(np.linalg.norm(target)), 1e-12)
                b = seed_dec[:, latent] / max(float(np.linalg.norm(seed_dec[:, latent])), 1e-12)
                rows[str(latent)] = {
                    "latent": int(latent),
                    "firing_rate": fr,
                    "mean_nonzero": mnz,
                    "chms": chms,
                    "ams": ams_map.get(latent),
                    "decoder_norm_share": float(norm_shares[latent]),
                    "clean_vs_aux_dev_auroc": _auroc(dev_clean[dev_bin], z_dev[dev_bin, latent]),
                    "min_control_auroc": float(min(ctrl_au)) if ctrl_au else float("nan"),
                    "control_latents": [int(c) for c in controls],
                    "in_density_excluded": bool(latent in density_excluded),
                    "decoder_cosine_to_seed1_973": float(a @ b),
                }
            write_json(sdir / "characterize.json", rows)
            write_json(seed_dir / "characterize.json", rows)
            return rows

        char = run_or_load_step(f"seed{display_seed}_characterize", _characterize, manifest, out_dir)
        if char is None:
            raise SystemExit(f"Seed {display_seed} characterize step failed.")

        def ablate_delta(latents: list[int]) -> np.ndarray:
            ops = [(int(latent), "zero", 0.0) for latent in latents]
            delta, _shift = patch_latents(
                backbone, head, sae, layer, mu, sigma,
                fid_x, fid_l, fid_base, fid_truths, ops, device, bs,
            )
            return np.asarray(delta)

        def scale_delta(latent: int, s: float) -> np.ndarray:
            delta, _shift = patch_latents(
                backbone, head, sae, layer, mu, sigma,
                fid_x, fid_l, fid_base, fid_truths,
                [(int(latent), "scale", float(s))], device, bs,
            )
            return np.asarray(delta)

        def _single_ablation(sdir: Path) -> dict[str, Any]:
            res: dict[str, Any] = {}
            for latent in candidate_latents:
                d = ablate_delta([latent])
                dpos = float(np.mean(d[clean_mask])) if clean_mask.any() else float("nan")
                dneg = float(np.mean(d[aux_mask])) if aux_mask.any() else float("nan")
                controls = select_control_latents(z_causal, latent, 20, exclude=sorted(density_excluded))
                ctrl_pos = [float(np.mean(ablate_delta([int(c)])[clean_mask])) for c in controls]
                stats = _control_stats(ctrl_pos)
                res[str(latent)] = {
                    "latent": int(latent),
                    "delta_pos_clean": dpos,
                    "delta_neg_aux": dneg,
                    "z_vs_controls": _z_score(dpos, ctrl_pos),
                    "ctrl_median": stats["median"],
                    "ctrl_mean": stats["mean"],
                    "control_latents": [int(c) for c in controls],
                    "tails_clean": _tails(d[clean_mask]),
                }
                print(f"  latent {latent}: dpos={dpos:.3f} dneg={dneg:.3f}", flush=True)
            support_coordinate = max(candidate_latents, key=lambda l: float(res[str(l)]["delta_pos_clean"]))
            out = {"support_coordinate": int(support_coordinate), "res": res}
            write_json(sdir / "single_ablation.json", out)
            write_json(seed_dir / "single_ablation.json", out)
            if display_seed == 3:
                observed = float(res.get("144", {}).get("delta_pos_clean", float("nan")))
                passed = bool(abs(observed - 9.82) <= 0.15)
                criterion = {
                    "criterion": "seed3_known_answer_delta",
                    "passed": passed,
                    "latent": 144,
                    "delta_pos_clean": observed,
                    "target": 9.82,
                    "tolerance": 0.15,
                }
                write_json(seed_dir / "seed3_known_answer_delta_criterion.json", criterion)
                if not passed:
                    criterion_failed(seed_dir, "seed3_known_answer_criterion", criterion)
                    raise RuntimeError("seed-3 known-answer delta criterion failed")
            return out

        single = run_or_load_step(f"seed{display_seed}_single_ablation", _single_ablation, manifest, out_dir)
        abort_if_criterion_failed(seed_dir)
        if single is None:
            raise SystemExit(f"Seed {display_seed} single ablation step failed.")

        def _dose(sdir: Path) -> dict[str, Any]:
            support_coordinate = int(single["support_coordinate"])
            dose: dict[str, Any] = {}
            for s in S_VALUES:
                d = scale_delta(support_coordinate, s)
                dose[str(s)] = {
                    "delta_pos_clean": float(np.mean(d[clean_mask])) if clean_mask.any() else float("nan"),
                    "delta_neg_aux": float(np.mean(d[aux_mask])) if aux_mask.any() else float("nan"),
                }
            out = {"support_coordinate": support_coordinate, "dose_response": dose, "v_shape": is_v_shape(dose)}
            write_json(sdir / "dose.json", out)
            write_json(seed_dir / "dose.json", out)
            return out

        dose = run_or_load_step(f"seed{display_seed}_dose", _dose, manifest, out_dir)
        if dose is None:
            raise SystemExit(f"Seed {display_seed} dose step failed.")

        def _verdict(sdir: Path) -> dict[str, Any]:
            support_coordinate = int(single["support_coordinate"])
            c = char[str(support_coordinate)]
            sres = single["res"][str(support_coordinate)]
            dense = bool(float(c["firing_rate"]) >= 0.30 or bool(c["in_density_excluded"]))
            charge_monotonic = bool(_finite_float(c["chms"]) >= 0.85)
            non_selective = bool(_finite_float(c["clean_vs_aux_dev_auroc"]) <= 0.70)
            damages_both = bool(_finite_float(sres["delta_neg_aux"]) > 1.0 and bool(dose["v_shape"]))
            verdict, failed = vload_verdict({
                "dense": dense,
                "charge_monotonic": charge_monotonic,
                "non_selective": non_selective,
                "damages_both": damages_both,
            })
            out = {
                "support_coordinate": support_coordinate,
                "functional_equals_geometric": bool(support_coordinate == int(geom["geom_best_latent"])),
                "criteria": {
                    "dense": dense,
                    "charge_monotonic": charge_monotonic,
                    "non_selective": non_selective,
                    "damages_both": damages_both,
                },
                "failed_criteria": failed,
                "verdict": verdict,
            }
            write_json(sdir / "verdict.json", out)
            write_json(seed_dir / "verdict.json", out)
            return out

        verdict = run_or_load_step(f"seed{display_seed}_verdict", _verdict, manifest, out_dir)
        if verdict is None:
            raise SystemExit(f"Seed {display_seed} verdict step failed.")

    def _summary(sdir: Path) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for entry in seed_entries:
            display_seed = int(entry["display_seed"])
            geom = _step_payload(manifest, f"seed{display_seed}_geometric")
            char = _step_payload(manifest, f"seed{display_seed}_characterize")
            single = _step_payload(manifest, f"seed{display_seed}_single_ablation")
            dose = _step_payload(manifest, f"seed{display_seed}_dose")
            verdict = _step_payload(manifest, f"seed{display_seed}_verdict")
            if not all([geom, char, single, dose, verdict]):
                continue
            support_coordinate = int(single["support_coordinate"])
            c = char[str(support_coordinate)]
            sres = single["res"][str(support_coordinate)]
            d = dose["dose_response"]
            criteria = verdict["criteria"]
            rows.append({
                "display_seed": display_seed,
                "checkpoint_seed": int(entry["checkpoint_seed"]),
                "geom_best_latent": int(geom["geom_best_latent"]),
                "geom_best_cosine": float(geom["geom_best_cosine"]),
                "runner_up_cosine": float(geom["runner_up_cosine"]),
                "support_coordinate": support_coordinate,
                "functional_equals_geometric": bool(verdict["functional_equals_geometric"]),
                "firing_rate": float(c["firing_rate"]),
                "mean_nonzero": float(c["mean_nonzero"]),
                "chms": _finite_float(c["chms"]),
                "ams": _finite_float(c["ams"]),
                "decoder_norm_share": float(c["decoder_norm_share"]),
                "clean_vs_aux_dev_auroc": float(c["clean_vs_aux_dev_auroc"]),
                "min_control_auroc": float(c["min_control_auroc"]),
                "delta_pos_clean": float(sres["delta_pos_clean"]),
                "delta_neg_aux": float(sres["delta_neg_aux"]),
                "z_vs_controls": float(sres["z_vs_controls"]),
                "dose_s0": dose_value(d, 0.0),
                "dose_s0p5": dose_value(d, 0.5),
                "dose_s0p8": dose_value(d, 0.8),
                "dose_s1": dose_value(d, 1.0),
                "dose_s1p25": dose_value(d, 1.25),
                "dose_s2": dose_value(d, 2.0),
                "v_shape": bool(dose["v_shape"]),
                "dense": bool(criteria["dense"]),
                "charge_monotonic": bool(criteria["charge_monotonic"]),
                "non_selective": bool(criteria["non_selective"]),
                "damages_both": bool(criteria["damages_both"]),
                "verdict": str(verdict["verdict"]),
            })
        csv_path = out_dir / "cross_seed_brightness_support_summary.csv"
        md_path = out_dir / "cross_seed_brightness_support_report.md"
        write_summary_csv(csv_path, rows)
        write_markdown_report(md_path, rows)
        out = {"rows": len(rows), "summary_csv": str(csv_path), "report_md": str(md_path)}
        write_json(sdir / "summary.json", out)
        return out

    summary = run_or_load_step("summary", _summary, manifest, out_dir)
    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    manifest._flush()
    print(json.dumps(summary, indent=2, default=_json_default), flush=True)


if __name__ == "__main__":
    main()
