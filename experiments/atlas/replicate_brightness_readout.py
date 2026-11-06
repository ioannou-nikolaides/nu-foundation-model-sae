#!/usr/bin/env python
"""Brightness-clean read-out replicated across the four dictionary seeds.

For each dictionary seed (display seeds 1-4), scores latents on bright-clean vs
dim-clean events (within clean events) using cached CLS activations, applies the
matched-control validation, and checks that the seed-1 reference dictionary
reproduces the expected survivors and AUROCs (z_bc / z'_bc; Sec. 3.3, B.5).
Inputs: config YAML, cached concept_dev / concept_test activations.
Outputs: per-seed CSV/JSON tables, a Markdown summary, and the seed-1
reproduction criterion.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_BRIGHT_THRESHOLD = 215.3564
DIM_THRESHOLD = 122.1636962890625
SEED1_GEOM_REFERENCE_LATENT = 946
SEED1_EXPECTED_SURVIVORS = [640, 946]
SEED1_EXPECTED_TEST_AUROC = {640: 0.856, 946: 0.803}
SEED1_CRITERION_TOLERANCE = 0.01
PRESPECIFIED_CRITERIA = {
    "min_raw_auroc": 0.75,
    "min_control_auroc": 0.65,
    "min_top1_enrichment": 3.0,
}
MATCHED_EVENT_CONTROL_SPECS = {
    "required": ["n_pulses", "zenith"],
    "required_plus_azimuth": ["n_pulses", "zenith", "azimuth"],
    "required_plus_f_aux": ["n_pulses", "zenith", "f_aux", "q_aux"],
}
MATCHED_EVENT_CONTROL_BINS = 8
MATCHED_EVENT_CONTROL_MIN_PER_CLASS = 5
MATCHED_EVENT_CONTROL_SEED = 123
SUMMARY_HEADER = [
    "display_seed",
    "checkpoint_seed",
    "latent",
    "is_primary",
    "dev_auroc",
    "test_auroc",
    "firing_rate",
    "top1_enrichment",
    "min_control_auroc",
    "control_latents",
    "n_dev_bright",
    "n_dev_dim",
    "n_test_bright",
    "n_test_dim",
    "bright_threshold",
    "dim_threshold",
    "decoder_cosine_to_seed1_946",
    "geom_best_latent_to_seed1_946",
    "geom_best_cosine_to_seed1_946",
    "functional_equals_geometric",
]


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
    text = str(value)
    if not os.environ.get("NFM_ARTIFACT_ROOT"):
        text = text.replace("${NFM_ARTIFACT_ROOT}", "runs")
    return Path(os.path.expandvars(text)).expanduser()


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


def auroc_from_scores(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    finite = np.isfinite(scores)
    labels = labels[finite]
    scores = scores[finite]
    n_pos = int(labels.sum())
    n_neg = int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(scores.size, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    _unique_scores, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    for group in np.flatnonzero(counts > 1):
        idx = np.flatnonzero(inverse == group)
        ranks[idx] = ranks[idx].mean()
    rank_sum_pos = float(ranks[labels].sum())
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def top_fraction_mask(scores: np.ndarray, fraction: float) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    n_top = max(1, int(np.ceil(scores.size * float(fraction))))
    idx = np.argpartition(scores, -n_top)[-n_top:]
    mask = np.zeros(scores.size, dtype=bool)
    mask[idx] = True
    return mask


def top1_enrichment(scores: np.ndarray, positive_mask: np.ndarray) -> float:
    positive = np.asarray(positive_mask, dtype=bool)
    base_rate = float(positive.mean())
    if base_rate <= 0.0:
        return float("nan")
    top = top_fraction_mask(scores, 0.01)
    return float(positive[top].mean() / base_rate)


def quantile_codes(values: np.ndarray, bins: int) -> np.ndarray:
    values = np.asarray(values)
    finite = np.isfinite(values)
    codes = np.full(values.shape, -1, dtype=np.int64)
    if int(finite.sum()) == 0:
        return codes
    qs = np.unique(np.quantile(values[finite], np.linspace(0, 1, int(bins) + 1)))
    if len(qs) <= 2:
        codes[finite] = 0
    else:
        codes[finite] = np.digitize(values[finite], qs[1:-1], right=True)
    return codes


def matched_indices(
    labels: np.ndarray,
    metrics: dict[str, np.ndarray],
    fields: list[str],
    bins: int,
    min_per_class: int,
    random_seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(int(random_seed))
    codes = [quantile_codes(metrics[field], bins) for field in fields]
    keys = np.stack(codes, axis=1)
    selected: list[np.ndarray] = []
    for key in sorted({tuple(row) for row in keys.tolist()}):
        if any(v < 0 for v in key):
            continue
        in_bin = np.all(keys == np.asarray(key)[None, :], axis=1)
        pos = np.flatnonzero(in_bin & labels)
        neg = np.flatnonzero(in_bin & ~labels)
        n = min(len(pos), len(neg))
        if n < int(min_per_class):
            continue
        selected.append(rng.choice(pos, size=n, replace=False))
        selected.append(rng.choice(neg, size=n, replace=False))
    if not selected:
        return np.array([], dtype=np.int64)
    return np.concatenate(selected)


def build_event_control_indices(labels: np.ndarray, metrics_binary: dict[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, fields in MATCHED_EVENT_CONTROL_SPECS.items():
        idx = matched_indices(
            labels,
            metrics_binary,
            fields,
            MATCHED_EVENT_CONTROL_BINS,
            MATCHED_EVENT_CONTROL_MIN_PER_CLASS,
            MATCHED_EVENT_CONTROL_SEED,
        )
        out[name] = {"fields": fields, "idx": idx}
    return out


def readout_criterion_passes(
    dev_auroc: float,
    min_control_auroc: float,
    enrichment: float,
    criterions: dict[str, float] | None = None,
) -> bool:
    criterions = criterions or PRESPECIFIED_CRITERIA
    return bool(
        np.isfinite(float(dev_auroc))
        and float(dev_auroc) >= float(criterions["min_raw_auroc"])
        and np.isfinite(float(min_control_auroc))
        and float(min_control_auroc) >= float(criterions["min_control_auroc"])
        and np.isfinite(float(enrichment))
        and float(enrichment) >= float(criterions["min_top1_enrichment"])
    )


def brightness_masks(
    metrics: dict[str, np.ndarray],
    bright_threshold: float,
    dim_threshold: float = DIM_THRESHOLD,
) -> dict[str, np.ndarray]:
    clean = (metrics["f_aux"] <= 0.05) & (metrics["q_aux"] <= 0.05)
    bright = clean & (metrics["total_charge"] >= float(bright_threshold))
    dim = clean & (metrics["total_charge"] <= float(dim_threshold))
    return {"clean": clean, "bright": bright, "dim": dim}


def _load_cached_split(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    missing = [key for key in ("cls_raw", "metrics") if key not in data]
    if missing:
        raise RuntimeError(f"Cache {path} missing keys: {missing}")
    cls_raw = np.asarray(data["cls_raw"], dtype=np.float32)
    metrics = {str(k): np.asarray(v) for k, v in data["metrics"].item().items()}
    bad = {k: v.shape for k, v in metrics.items() if v.shape[0] != cls_raw.shape[0]}
    if bad:
        raise RuntimeError(f"Cache {path} metric length mismatch for n_events={cls_raw.shape[0]}: {bad}")
    return {"cls_raw": cls_raw, "metrics": metrics}


def _control_min_auroc(
    z_dev: np.ndarray,
    latent: int,
    dev_binary: np.ndarray,
    labels: np.ndarray,
    event_control_indices: dict[str, dict[str, Any]],
) -> tuple[float, list[dict[str, Any]]]:
    control_rows: list[dict[str, Any]] = []
    for name, spec in event_control_indices.items():
        idx = np.asarray(spec["idx"], dtype=np.int64)
        if len(idx) == 0:
            auroc = float("nan")
        else:
            auroc = auroc_from_scores(labels[idx], z_dev[dev_binary, int(latent)][idx])
        control_rows.append(
            {
                "control": name,
                "fields": ",".join(spec["fields"]),
                "n_matched": int(len(idx)),
                "auroc": float(auroc),
            }
        )
    finite = [float(row["auroc"]) for row in control_rows if np.isfinite(float(row["auroc"]))]
    return (float(min(finite)) if finite else float("nan")), control_rows


def _matched_control_latents(
    z_dev: np.ndarray,
    latent: int,
    density_excluded: set[int],
    n_controls: int,
) -> list[int]:
    from nu_foundation_model_sae.concept_validation.interventions import select_control_latents

    return [
        int(x)
        for x in select_control_latents(
            z_dev,
            int(latent),
            int(n_controls),
            "matched_firing_rate",
            exclude=sorted(density_excluded),
        )
    ]


def rank_brightness_latents(
    z_dev: np.ndarray,
    z_test: np.ndarray,
    dev_masks: dict[str, np.ndarray],
    test_masks: dict[str, np.ndarray],
    metrics_dev: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    dev_binary = dev_masks["bright"] | dev_masks["dim"]
    test_binary = test_masks["bright"] | test_masks["dim"]
    labels_dev = dev_masks["bright"][dev_binary]
    labels_test = test_masks["bright"][test_binary]
    event_control_indices = build_event_control_indices(
        labels_dev,
        {key: value[dev_binary] for key, value in metrics_dev.items()},
    )
    rows: list[dict[str, Any]] = []
    for latent in range(z_dev.shape[1]):
        dev_auroc = auroc_from_scores(labels_dev, z_dev[dev_binary, latent])
        test_auroc = auroc_from_scores(labels_test, z_test[test_binary, latent])
        enrichment = top1_enrichment(z_dev[:, latent], dev_masks["bright"])
        min_control, event_controls = _control_min_auroc(
            z_dev,
            latent,
            dev_binary,
            labels_dev,
            event_control_indices,
        )
        row = {
            "latent": int(latent),
            "dev_auroc": float(dev_auroc),
            "test_auroc": float(test_auroc),
            "firing_rate": float((z_dev[:, latent] > 0).mean()),
            "top1_enrichment": float(enrichment),
            "min_control_auroc": float(min_control),
            "control_latents": "",
            "event_controls": event_controls,
            "survives": readout_criterion_passes(dev_auroc, min_control, enrichment),
        }
        rows.append(row)
    rows.sort(key=lambda r: (-float(r["dev_auroc"]) if np.isfinite(float(r["dev_auroc"])) else float("inf"), int(r["latent"])))
    return rows


def seed1_criterion(survivors: list[dict[str, Any]]) -> dict[str, Any]:
    by_latent = {int(row["latent"]): row for row in survivors}
    survivor_ids = sorted(by_latent)
    latent_check = survivor_ids == SEED1_EXPECTED_SURVIVORS
    auroc_checks = []
    for latent, expected in SEED1_EXPECTED_TEST_AUROC.items():
        observed = float(by_latent.get(latent, {}).get("test_auroc", float("nan")))
        diff = abs(observed - float(expected)) if np.isfinite(observed) else float("inf")
        auroc_checks.append(
            {
                "latent": int(latent),
                "expected_test_auroc": float(expected),
                "observed_test_auroc": float(observed),
                "abs_diff": float(diff),
                "passed": bool(diff <= SEED1_CRITERION_TOLERANCE),
            }
        )
    return {
        "criterion": "seed1_brightness_readout_reproduction",
        "expected_survivors": SEED1_EXPECTED_SURVIVORS,
        "observed_survivors": survivor_ids,
        "survivor_check_passed": bool(latent_check),
        "tolerance": SEED1_CRITERION_TOLERANCE,
        "auroc_checks": auroc_checks,
        "passed": bool(latent_check and all(x["passed"] for x in auroc_checks)),
    }


def write_markdown_report(path: Path, rows: list[dict[str, Any]], criterion: dict[str, Any], bright_threshold: float) -> None:
    lines = [
        "# Brightness Readout Cross-Seed",
        "",
        f"Report threshold: clean_bright total_charge_min={float(bright_threshold):.6f}; clean_dim total_charge_max={DIM_THRESHOLD:.13f}.",
        "",
        f"Seed-1 criterion passed: {bool(criterion.get('passed'))}.",
        "",
        "| seed | primary | survivors |",
        "|---:|---:|---|",
    ]
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_seed.setdefault(int(row["display_seed"]), []).append(row)
    for seed in sorted(by_seed):
        seed_rows = sorted(by_seed[seed], key=lambda r: (-float(r["dev_auroc"]), int(r["latent"])))
        primary = int(seed_rows[0]["latent"]) if seed_rows else ""
        survivors = ", ".join(
            f"{int(r['latent'])} (dev={float(r['dev_auroc']):.3f}, test={float(r['test_auroc']):.3f})"
            for r in seed_rows
        )
        lines.append(f"| {seed} | {primary} | {survivors} |")
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cross-seed-config",
        type=Path,
        default=Path("experiments/atlas/configs/concepts/brightness_support_replication.yaml"),
    )
    ap.add_argument(
        "--dev-cache",
        type=Path,
        default=Path("${NFM_ARTIFACT_ROOT}/uncertainty_head/inputs_concept_dev.npz"),
    )
    ap.add_argument(
        "--test-cache",
        type=Path,
        default=Path("${NFM_ARTIFACT_ROOT}/uncertainty_head/inputs_concept_test.npz"),
    )
    ap.add_argument("--output-dir", type=Path, default=Path("${NFM_ARTIFACT_ROOT}/reproduced/atlas/brightness_readout_replication"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--n-controls", type=int, default=20)
    ap.add_argument("--bright-threshold", type=float, default=DEFAULT_BRIGHT_THRESHOLD)
    args = ap.parse_args()

    import torch

    from experiments.atlas.replicate_readouts_across_dictionaries import (
        cosine_best,
        decoder_matrix_in_seed1_frame,
    )
    from experiments.uncertainty_head.replicate_dose_response import _encode_cached_cls, load_sae, resolve_device
    from experiments.direction_head.removal_writing_dose import density_exclusion_set
    from nu_foundation_model_sae.io import load_config

    device = resolve_device(args.device)
    if str(device) == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, int(torch.get_num_threads())))
    out_dir = _expand_env_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.cross_seed_config)
    seed_entries = list(cfg["seeds"])
    seed_entries.sort(key=lambda row: int(row["display_seed"]))

    print(f"Device: {device}", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Bright threshold: {float(args.bright_threshold):.6f}", flush=True)
    print(f"Dim threshold: {DIM_THRESHOLD:.13f}", flush=True)
    print(f"Seeds: {[int(e['display_seed']) for e in seed_entries]}", flush=True)
    print(f"Dev cache: {args.dev_cache}", flush=True)
    print(f"Test cache: {args.test_cache}", flush=True)

    dev = _load_cached_split(_expand_env_path(args.dev_cache))
    test = _load_cached_split(_expand_env_path(args.test_cache))
    dev_masks = brightness_masks(dev["metrics"], args.bright_threshold)
    test_masks = brightness_masks(test["metrics"], args.bright_threshold)
    print(
        "Class counts: "
        f"dev clean={int(dev_masks['clean'].sum())} bright={int(dev_masks['bright'].sum())} dim={int(dev_masks['dim'].sum())}; "
        f"test clean={int(test_masks['clean'].sum())} bright={int(test_masks['bright'].sum())} dim={int(test_masks['dim'].sum())}",
        flush=True,
    )

    seed1_entry = next(e for e in seed_entries if int(e["display_seed"]) == 1)
    seed1_sae, _seed1_mu, seed1_sigma, _seed1_ckpt = load_sae(_expand_env_path(seed1_entry["checkpoint"]), device)
    seed1_dec = decoder_matrix_in_seed1_frame(seed1_sae, seed1_sigma, seed1_sigma)

    all_summary_rows: list[dict[str, Any]] = []
    seed1_criterion_result: dict[str, Any] = {}
    for entry in seed_entries:
        display_seed = int(entry["display_seed"])
        seed_dir = out_dir / f"seed{display_seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== Seed {display_seed} (checkpoint seed {entry['checkpoint_seed']}) ===", flush=True)

        if display_seed == 1:
            sae, mu, sigma = seed1_sae, _seed1_mu, seed1_sigma
        else:
            sae, mu, sigma, _ckpt = load_sae(_expand_env_path(entry["checkpoint"]), device)
        z_dev_t = _encode_cached_cls(sae, dev["cls_raw"], mu, sigma, device, int(args.batch_size))
        z_test_t = _encode_cached_cls(sae, test["cls_raw"], mu, sigma, device, int(args.batch_size))
        z_dev = z_dev_t.numpy().astype(np.float32, copy=False)
        z_test = z_test_t.numpy().astype(np.float32, copy=False)
        density_excluded = density_exclusion_set(z_dev, 0.30, 0.90)
        ranking = rank_brightness_latents(
            z_dev,
            z_test,
            dev_masks,
            test_masks,
            dev["metrics"],
        )
        survivors = [row for row in ranking if bool(row["survives"])]
        for row in survivors:
            controls = _matched_control_latents(
                z_dev,
                int(row["latent"]),
                density_excluded,
                int(args.n_controls),
            )
            row["control_latents"] = " ".join(str(x) for x in controls)
        seed_dec = decoder_matrix_in_seed1_frame(sae, sigma, seed1_sigma)
        geom_best, geom_cos = cosine_best(seed_dec, seed1_dec, SEED1_GEOM_REFERENCE_LATENT)
        target = seed1_dec[:, SEED1_GEOM_REFERENCE_LATENT]
        target = target / max(float(np.linalg.norm(target)), 1e-12)

        seed_rows: list[dict[str, Any]] = []
        primary = int(survivors[0]["latent"]) if survivors else None
        for row in survivors:
            latent = int(row["latent"])
            dec = seed_dec[:, latent]
            dec = dec / max(float(np.linalg.norm(dec)), 1e-12)
            out_row = {
                "display_seed": display_seed,
                "checkpoint_seed": int(entry["checkpoint_seed"]),
                "latent": latent,
                "is_primary": bool(latent == primary),
                "n_dev_bright": int(dev_masks["bright"].sum()),
                "n_dev_dim": int(dev_masks["dim"].sum()),
                "n_test_bright": int(test_masks["bright"].sum()),
                "n_test_dim": int(test_masks["dim"].sum()),
                "bright_threshold": float(args.bright_threshold),
                "dim_threshold": DIM_THRESHOLD,
                "decoder_cosine_to_seed1_946": float(target @ dec),
                "geom_best_latent_to_seed1_946": int(geom_best),
                "geom_best_cosine_to_seed1_946": float(geom_cos),
                "functional_equals_geometric": bool(latent == int(geom_best)),
                **row,
            }
            seed_rows.append(out_row)
        all_summary_rows.extend(seed_rows)
        write_json(seed_dir / "ranking_top50.json", ranking[:50])
        write_json(
            seed_dir / "seed_summary.json",
            {
                "display_seed": display_seed,
                "checkpoint_seed": int(entry["checkpoint_seed"]),
                "bright_threshold": float(args.bright_threshold),
                "dim_threshold": DIM_THRESHOLD,
                "density_excluded_count": int(len(density_excluded)),
                "geom_best_latent_to_seed1_946": int(geom_best),
                "geom_best_cosine_to_seed1_946": float(geom_cos),
                "primary_candidate": primary,
                "survivors": seed_rows,
            },
        )
        if primary is None:
            print(f"Seed {display_seed} primary candidate: none", flush=True)
        else:
            primary_row = next(r for r in seed_rows if bool(r["is_primary"]))
            print(
                f"Seed {display_seed} primary candidate: latent {primary} "
                f"(dev AUROC={float(primary_row['dev_auroc']):.3f}, "
                f"test AUROC={float(primary_row['test_auroc']):.3f})",
                flush=True,
            )
        if survivors:
            for row in seed_rows:
                print(
                    f"  survivor latent {int(row['latent'])}: dev={float(row['dev_auroc']):.3f} "
                    f"test={float(row['test_auroc']):.3f} firing={float(row['firing_rate']):.3f} "
                    f"top1={float(row['top1_enrichment']):.2f} "
                    f"min_ctrl={float(row['min_control_auroc']):.3f} "
                    f"cos946={float(row['decoder_cosine_to_seed1_946']):.3f}",
                    flush=True,
                )
        else:
            print("  survivors: none", flush=True)

        if display_seed == 1:
            seed1_criterion_result = seed1_criterion(seed_rows)
            write_json(seed_dir / "seed1_reproduction_criterion.json", seed1_criterion_result)
            write_json(out_dir / "seed1_reproduction_criterion.json", seed1_criterion_result)
            if not seed1_criterion_result["passed"]:
                message = json.dumps(seed1_criterion_result, indent=2, default=_json_default) + "\n"
                (seed_dir / "CRITERION_FAILED.txt").write_text(message)
                (out_dir / "CRITERION_FAILED.txt").write_text(message)
                print("Seed-1 criterion FAILED.", flush=True)
                raise SystemExit(f"Seed 1 reproduction criterion failed; see {seed_dir / 'CRITERION_FAILED.txt'}")
            for marker in (seed_dir / "CRITERION_FAILED.txt", out_dir / "CRITERION_FAILED.txt"):
                if marker.exists():
                    marker.unlink()
            print("Seed-1 criterion passed.", flush=True)

    csv_path = out_dir / "brightness_readout_crossseed_summary.csv"
    md_path = out_dir / "brightness_readout_crossseed_report.md"
    write_summary_csv(csv_path, all_summary_rows)
    write_markdown_report(md_path, all_summary_rows, seed1_criterion_result, float(args.bright_threshold))
    write_json(
        out_dir / "metadata.json",
        {
            "bright_threshold": float(args.bright_threshold),
            "dim_threshold": DIM_THRESHOLD,
            "criterions": PRESPECIFIED_CRITERIA,
            "seed1_criterion": seed1_criterion_result,
            "summary_csv": str(csv_path),
            "report_md": str(md_path),
        },
    )
    print(json.dumps({"out_dir": str(out_dir), "rows": len(all_summary_rows), "seed1_criterion_passed": bool(seed1_criterion_result.get("passed"))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
