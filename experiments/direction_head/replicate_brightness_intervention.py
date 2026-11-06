#!/usr/bin/env python
"""Across-dictionary-seed removal test for brightness read-out latents (Appendix C.2).

For each requested latent of a given dictionary seed (display seeds 1-4), removes (zeroes)
the latent on causal_test events and computes the direction-head angular-error shifts Delta+
(bright-clean events, Q_tot >= bright threshold) and Delta- (dim-clean events,
Q_tot <= 122.16 p.e.), compared with firing-rate-matched control latents.

Inputs: the replication config (brightness_support_replication.yaml), a display seed and a
comma-separated latent list. Outputs: summary and control CSVs, metadata.json and a Markdown
report in --output-dir. For seed 1 the reference values are checked and the run stops on
mismatch.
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
SUMMARY_HEADER = [
    "display_seed",
    "checkpoint_seed",
    "latent",
    "delta_pos",
    "delta_neg",
    "z_vs_controls",
    "control_mean",
    "control_median",
    "control_std",
    "control_latents",
    "n_pos",
    "n_neg",
    "bright_threshold",
    "dim_threshold",
    "concept_causal",
    "verdict",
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


def write_csv(path: Path, rows: list[dict[str, Any]], header: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = header or sorted({key for row in rows for key in row})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def parse_latents(text: str) -> list[int]:
    return [int(x.strip()) for x in str(text).split(",") if x.strip()]


def brightness_masks(metrics: dict[str, np.ndarray], bright_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    clean = (metrics["f_aux"] <= 0.05) & (metrics["q_aux"] <= 0.05)
    bright = clean & (metrics["total_charge"] >= float(bright_threshold))
    dim = clean & (metrics["total_charge"] <= DIM_THRESHOLD)
    return bright, dim


def criterion_seed1(results: dict[int, dict[str, Any]]) -> dict[str, Any]:
    checks = []
    row946 = results.get(946)
    obs946 = float(row946.get("delta_pos", float("nan"))) if row946 else float("nan")
    diff946 = abs(obs946 - 0.191) if np.isfinite(obs946) else float("inf")
    checks.append(
        {
            "latent": 946,
            "metric": "delta_pos",
            "expected": 0.191,
            "observed": obs946,
            "tolerance": 0.02,
            "passed": bool(diff946 <= 0.02),
        }
    )
    row640 = results.get(640)
    null640 = bool(row640 is not None and not bool(row640.get("concept_causal")))
    checks.append(
        {
            "latent": 640,
            "metric": "verdict",
            "expected": "null",
            "observed": str(row640.get("verdict")) if row640 else "missing",
            "passed": null640,
        }
    )
    return {
        "criterion": "seed1_brightness_causal_reproduction",
        "passed": bool(all(check["passed"] for check in checks)),
        "checks": checks,
    }


def write_markdown_report(path: Path, rows: list[dict[str, Any]], criterion: dict[str, Any] | None) -> None:
    lines = [
        "# Brightness Removal Across Dictionary Seeds",
        "",
        f"Report threshold: bright-clean total_charge_min={DEFAULT_BRIGHT_THRESHOLD:.6f}; dim-clean total_charge_max={DIM_THRESHOLD:.13f}.",
        "",
        "| latent | delta_pos deg | delta_neg deg | z | control median | verdict |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {int(row['latent'])} | {float(row['delta_pos']):+.4f} | {float(row['delta_neg']):+.4f} | "
            f"{float(row['z_vs_controls']):+.2f} | {float(row['control_median']):+.4f} | {row['verdict']} |"
        )
    if criterion is not None:
        lines += ["", f"Seed-1 reference check passed: {bool(criterion.get('passed'))}."]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, required=True, help="Display seed from brightness_support_replication.yaml.")
    ap.add_argument("--latents", required=True, help="Comma-separated latent ids, e.g. '640,946'.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument(
        "--config",
        type=Path,
        default=Path("experiments/atlas/configs/concepts/brightness_support_replication.yaml"),
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bright-threshold", type=float, default=DEFAULT_BRIGHT_THRESHOLD)
    ap.add_argument("--n-controls", type=int, default=20)
    args = ap.parse_args()

    import torch

    from experiments.atlas.validate_readouts import load_sae, resolve_device
    from experiments.direction_head.removal_writing_dose import (
        _collect_fidelity,
        _control_stats,
        _z_score,
        collect_fid_latents,
        density_exclusion_set,
    )
    from nu_foundation_model_sae.concept_validation.interventions import ablate_latent, select_control_latents
    from nu_foundation_model_sae.fidelity import build_directional_head
    from nu_foundation_model_sae.io import load_config, load_polarbert_model

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    device = resolve_device(cfg.get("device", "cpu"))
    batch_size = int(cfg["activations"].get("data_batch_size", 128))
    layer = int(cfg["activations"].get("layer", 8))
    seed = int(cfg["activations"].get("random_seed", 123))
    np.random.seed(seed)
    torch.manual_seed(seed)
    if str(device) == "cpu" and "OMP_NUM_THREADS" not in os.environ:
        torch.set_num_threads(min(4, int(torch.get_num_threads())))

    seed_entries = [row for row in cfg["seeds"] if int(row["display_seed"]) == int(args.seed)]
    if not seed_entries:
        raise SystemExit(f"No display seed {args.seed} in {args.config}")
    entry = seed_entries[0]
    latents = parse_latents(args.latents)
    if not latents:
        raise SystemExit("--latents must contain at least one latent id.")

    out_dir = _expand_env_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}", flush=True)
    print(f"Output: {out_dir}", flush=True)
    print(f"Seed: {int(args.seed)} (checkpoint seed {entry['checkpoint_seed']})", flush=True)
    print(f"Latents: {latents}", flush=True)
    print(f"Bright threshold: {float(args.bright_threshold):.6f}", flush=True)
    print(f"Dim threshold: {DIM_THRESHOLD:.13f}", flush=True)

    sae, mu, sigma, _ckpt = load_sae(_expand_env_path(entry["checkpoint"]), device)
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")
    backbone.eval()
    head.eval()
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = False

    fid_x, fid_l, fid_truths, fid_base, fid_aux = _collect_fidelity(
        cfg,
        head,
        Path(cfg["paths"]["data_dir"]),
        batch_size,
        device,
        seed,
    )
    pos_mask, neg_mask = brightness_masks(fid_aux, float(args.bright_threshold))
    if int(pos_mask.sum()) == 0 or int(neg_mask.sum()) == 0:
        raise SystemExit(f"Empty causal class: bright={int(pos_mask.sum())} dim={int(neg_mask.sum())}")
    z_causal = collect_fid_latents(backbone, fid_x, fid_l, sae, mu, sigma, layer, device, batch_size)
    density_excluded = density_exclusion_set(z_causal, 0.30, 0.90)

    summary_rows: list[dict[str, Any]] = []
    detail_rows: list[dict[str, Any]] = []
    for latent in latents:
        print(f"\n=== Latent {latent} ===", flush=True)
        delta_t, _shift_t = ablate_latent(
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
            int(latent),
            "zero",
            device,
            batch_size,
        )
        delta_pos = float(np.mean(delta_t[pos_mask]))
        delta_neg = float(np.mean(delta_t[neg_mask]))
        controls = [
            int(x)
            for x in select_control_latents(
                z_causal,
                int(latent),
                int(args.n_controls),
                "matched_firing_rate",
                exclude=sorted(density_excluded),
            )
        ]
        ctrl_pos: list[float] = []
        for ci, cid in enumerate(controls):
            delta_c, _shift_c = ablate_latent(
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
                int(cid),
                "zero",
                device,
                batch_size,
            )
            cp = float(np.mean(delta_c[pos_mask]))
            cn = float(np.mean(delta_c[neg_mask]))
            ctrl_pos.append(cp)
            detail_rows.append(
                {
                    "display_seed": int(args.seed),
                    "latent": int(latent),
                    "role": "control",
                    "control_id": ci,
                    "control_latent": int(cid),
                    "delta_pos": cp,
                    "delta_neg": cn,
                }
            )
        stats = _control_stats(ctrl_pos)
        z = _z_score(delta_pos, ctrl_pos)
        concept_causal = bool(delta_pos >= 0.05 and np.isfinite(z) and z >= 2.0)
        verdict = "concept-causal" if concept_causal else "null"
        row = {
            "display_seed": int(args.seed),
            "checkpoint_seed": int(entry["checkpoint_seed"]),
            "latent": int(latent),
            "delta_pos": delta_pos,
            "delta_neg": delta_neg,
            "z_vs_controls": float(z),
            "control_mean": float(stats["mean"]),
            "control_median": float(stats["median"]),
            "control_std": float(stats["std"]),
            "control_latents": " ".join(str(x) for x in controls),
            "n_pos": int(pos_mask.sum()),
            "n_neg": int(neg_mask.sum()),
            "bright_threshold": float(args.bright_threshold),
            "dim_threshold": DIM_THRESHOLD,
            "concept_causal": concept_causal,
            "verdict": verdict,
        }
        summary_rows.append(row)
        detail_rows.append({**row, "role": "target", "control_id": "", "control_latent": ""})
        print(
            f"latent {latent}: delta_pos={delta_pos:+.4f} deg delta_neg={delta_neg:+.4f} deg "
            f"z={float(z):+.2f} ctrl_median={float(stats['median']):+.4f} verdict={verdict}",
            flush=True,
        )

    criterion = None
    if int(args.seed) == 1:
        criterion = criterion_seed1({int(row["latent"]): row for row in summary_rows})
        write_json(out_dir / "seed1_reproduction_criterion.json", criterion)
        if not criterion["passed"]:
            message = json.dumps(criterion, indent=2, default=_json_default) + "\n"
            (out_dir / "CRITERION_FAILED.txt").write_text(message)
            print("Seed-1 reference check FAILED.", flush=True)
            raise SystemExit(f"Seed-1 reference check failed; see {out_dir / 'CRITERION_FAILED.txt'}")
        print("Seed-1 reference check passed.", flush=True)

    write_csv(out_dir / "brightness_causal_crossseed_summary.csv", summary_rows, SUMMARY_HEADER)
    write_csv(out_dir / "brightness_causal_crossseed_controls.csv", detail_rows)
    write_json(
        out_dir / "metadata.json",
        {
            "bright_threshold": float(args.bright_threshold),
            "dim_threshold": DIM_THRESHOLD,
            "seed": int(args.seed),
            "latents": latents,
            "density_excluded_count": int(len(density_excluded)),
            "seed1_criterion": criterion,
        },
    )
    write_markdown_report(out_dir / "brightness_causal_crossseed_report.md", summary_rows, criterion)
    print(json.dumps({"out_dir": str(out_dir), "rows": len(summary_rows), "seed1_criterion_passed": None if criterion is None else bool(criterion.get("passed"))}, indent=2), flush=True)


if __name__ == "__main__":
    main()
