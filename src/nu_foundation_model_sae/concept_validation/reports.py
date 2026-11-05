"""Report helpers for concept-validation outputs."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    # Collect union of all keys in insertion order so heterogeneous rows
    # (e.g. a summary row with extra 'status'/'message' fields) don't crash.
    seen: dict[str, None] = {}
    for row in rows:
        seen.update(dict.fromkeys(row.keys()))
    fieldnames = list(seen)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore", restval="")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str))


def fmt(value: Any, digits: int = 3) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return "nan"
        return f"{value:.{digits}f}"
    return str(value)


def interpretation_label(
    association: dict[str, Any],
    matched_rows: list[dict[str, Any]],
    prespecified_rows: list[dict[str, Any]],
    causal_status: str,
    min_auroc: float,
) -> str:
    association_ok = bool(association.get("positive_direction", False)) and float(association.get("auroc", 0.0)) >= min_auroc
    matched_ok = bool(matched_rows) and all(bool(row.get("survives", False)) for row in matched_rows)
    prespecified_rows_with_both = [row for row in prespecified_rows if row.get("n_positive", 0) and row.get("n_negative", 0)]
    prespecified_ok = bool(prespecified_rows_with_both) and all(float(row.get("auroc", 0.0)) >= min_auroc for row in prespecified_rows_with_both)
    if causal_status == "passed" and association_ok and matched_ok and prespecified_ok:
        return "validated clean/readout-dominated functional feature"
    if association_ok and matched_ok and prespecified_ok:
        return "robust clean/readout-dominated candidate feature"
    if association_ok and matched_ok and causal_status == "failed":
        return "clean-readout-associated but non-causal feature"
    if association_ok and not prespecified_ok:
        return "sequence-length or preprocessing artifact"
    return "inconclusive"


def write_summary(
    out_dir: Path,
    cfg: dict[str, Any],
    association: dict[str, Any],
    matched_rows: list[dict[str, Any]],
    artifact_rows: list[dict[str, Any]],
    prespecified_rows: list[dict[str, Any]],
    binned_rows: list[dict[str, Any]],
    bootstrap_rows: list[dict[str, Any]],
    causal_rows: list[dict[str, Any]],
) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    min_auroc = float(cfg.get("thresholds", {}).get("min_survival_auroc", 0.75))
    # The summary row (with 'status') is the last row appended by run_latent_ablation.
    # For not_requested/not_requested stubs the first (and only) row carries 'status'.
    _status_rows = [r for r in causal_rows if "status" in r]
    causal_status = str(_status_rows[-1]["status"]) if _status_rows else "not_run"
    label = interpretation_label(association, matched_rows, prespecified_rows, causal_status, min_auroc)
    latent_id = int(cfg["latent_id"])
    positive_name = cfg["positive_class"]["name"]
    negative_name = cfg["negative_class"]["name"]
    lines = [
        f"# Latent {latent_id} Clean/Read-out-Dominated Feature Validation",
        "",
        f"Experiment: `{cfg['experiment_name']}`",
        f"Concept: `{cfg['concept_name']}`",
        f"Positive class: `{positive_name}`",
        f"Negative class: `{negative_name}`",
        "",
        f"Interpretation label: **{label}**",
        "",
        "Do not call this a validated feature unless causal ablation passes.",
        "",
        "## Association",
        "",
        "| metric | value |",
        "|---|---:|",
        f"| AUROC | {fmt(association['auroc'])} |",
        f"| Delta | {fmt(association['delta'])} |",
        f"| top-1% enrichment | {fmt(association.get('top1_enrichment'))} |",
        f"| top-5% enrichment | {fmt(association.get('top5_enrichment'))} |",
        f"| top-10% enrichment | {fmt(association.get('top10_enrichment'))} |",
        f"| firing rate | {fmt(association['firing_rate'])} |",
        f"| positive direction clean-readout | {association['positive_direction']} |",
        "",
        "## Artifact Checks",
        "",
        "| variable | available | corr(z, variable) | mean top-1% | mean all |",
        "|---|:---:|---:|---:|---:|",
    ]
    for row in artifact_rows:
        lines.append(
            f"| {row['variable']} | {row['available']} | {fmt(row['pearson_corr'])} | "
            f"{fmt(row['mean_in_top1'])} | {fmt(row['mean_all'])} |"
        )
    lines += [
        "",
        "## Prespecified-Length And Pulse-Bin Checks",
        "",
        "| subset | n pos | n neg | AUROC | Delta | top1 enrich |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in prespecified_rows + binned_rows:
        lines.append(
            f"| {row['subset']} | {row['n_positive']} | {row['n_negative']} | "
            f"{fmt(row['auroc'])} | {fmt(row['delta'])} | {fmt(row['top1_enrichment'])} |"
        )
    lines += [
        "",
        "## Matched Controls",
        "",
        "| scheme | fields | pairs | AUROC | Delta | survives |",
        "|---|---|---:|---:|---:|:---:|",
    ]
    for row in matched_rows:
        lines.append(
            f"| {row['scheme']} | {row['fields']} | {row['n_matched_pairs']} | "
            f"{fmt(row['auroc'])} | {fmt(row['delta'])} | {row['survives']} |"
        )
    lines += [
        "",
        "## Bootstrap CIs",
        "",
        "| metric | mean | 95% CI low | 95% CI high |",
        "|---|---:|---:|---:|",
    ]
    for row in bootstrap_rows:
        lines.append(f"| {row['metric']} | {fmt(row['mean'])} | {fmt(row['ci_low'])} | {fmt(row['ci_high'])} |")
    lines += [
        "",
        "## Causal Ablation",
        "",
    ]
    status_rows = [row for row in causal_rows if "status" in row]
    if status_rows:
        for row in status_rows:
            lines.append(f"- `{row['status']}`: {row.get('message', '')}")
    else:
        lines.append("- `not_run`: causal ablation was not requested or did not run.")
    lines += [
        "",
        "## Outputs",
        "",
        "- `association.csv`",
        "- `artifact_variable_checks.csv`",
        "- `prespecified_length_checks.csv`",
        "- `n_pulses_bin_checks.csv`",
        "- `matched_controls.csv`",
        "- `bootstrap_confidence_intervals.csv`",
        "- `top_events_top<K>.csv`",
        "- `plots/`",
    ]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return label
