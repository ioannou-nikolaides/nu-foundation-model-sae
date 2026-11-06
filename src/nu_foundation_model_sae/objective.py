"""Constrained-Pareto objective for picking the best run from a grid.

The selection rule (see ``choose_best_row``) is feasibility-first:
  1. A run *passes* if it meets every hard constraint (R^2_raw, R^2_norm,
     dictionary-health floors, top-k saturation).
  2. Among passing runs, pick the smallest ``k`` (then highest alive-frac,
     effective-alive, val R^2_norm, physics-correlation p95).
  3. If no run passes, fall back to a weighted ``objective_score``.

Constraints come from a plain dict (loaded from YAML), not argparse, so this
module is reusable across the grid, AuxK-selection and baseline drivers.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List


def objective_constraints(row: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, bool]:
    min_alive_gt_1pct = min(int(cfg["min_alive_gt_1pct"]), int(row["hidden_dim"]))
    min_effective_alive = min(float(cfg["min_effective_alive_latents"]), float(row["hidden_dim"]))
    return {
        "min_r2_raw": row["val_r2_raw"] >= cfg["min_r2_raw"],
        "min_r2_norm": row["val_r2_norm"] >= cfg["min_r2_norm"],
        "min_alive_gt_1pct": row["alive_gt_1pct"] >= min_alive_gt_1pct,
        "min_alive_frac": row["alive_frac"] >= cfg["min_alive_frac"],
        "min_effective_alive_latents": row["effective_alive_latents"] >= min_effective_alive,
        "min_topk_saturated_frac": row["topk_saturated_frac"] >= cfg["min_topk_saturated_frac"],
    }


def annotate_objective_fields(row: Dict[str, Any], cfg: Dict[str, Any]) -> None:
    """Annotate ``row`` in-place with pass/fail, score, and reasons.

    Mutates ``row`` rather than returning a new dict — that's the pattern used
    by the rest of the pipeline (see ``run_grid``).
    """
    constraints = objective_constraints(row, cfg)
    failed = [name for name, passed in constraints.items() if not passed]

    alive_count_scale = max(float(min(int(cfg["min_alive_gt_1pct"]), int(row["hidden_dim"]))), 1.0)
    effective_alive_scale = max(
        float(min(float(cfg["min_effective_alive_latents"]), float(row["hidden_dim"]))), 1.0
    )
    alive_count_term = min(row["alive_gt_1pct"] / alive_count_scale, 2.0)
    effective_alive_term = min(row["effective_alive_latents"] / effective_alive_scale, 2.0)

    row["objective_pass"] = int(len(failed) == 0)
    row["objective_unmet_constraints"] = len(failed)
    row["objective_failed"] = ",".join(failed)
    # Soft bonus for downstream fidelity, when measured.
    fid_recovered = row.get("fid_recovered", float("nan"))
    fid_term = (
        0.0 if (fid_recovered is None or not math.isfinite(fid_recovered))
        else 0.25 * fid_recovered
    )
    row["objective_score"] = (
        2.0 * row["val_r2_norm"]
        + row["val_r2_raw"]
        + 0.25 * alive_count_term
        + 0.25 * effective_alive_term
        + 0.10 * row["corr_max_abs_p95"]
        + fid_term
        - 0.02 * row["k"] / max(row["input_dim"], 1)
        - 0.30 * len(failed)
    )


def choose_best_row(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the selected run by the feasibility-first rule above."""
    feasible = [row for row in rows if row.get("objective_pass", 0)]
    if feasible:
        return sorted(
            feasible,
            key=lambda r: (
                r["k"],
                -r["alive_frac"],
                -r["effective_alive_latents"],
                -r["val_r2_norm"],
                -r["corr_max_abs_p95"],
                r["hidden_dim"],
            ),
        )[0]
    return sorted(
        rows,
        key=lambda r: (
            r.get("objective_unmet_constraints", 99),
            -r.get("objective_score", -1e9),
            -r["val_r2_norm"],
            r["k"],
        ),
    )[0]


def write_rows_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


# Default objective constraints (the values used to select the reference dictionary, Table 2).
DEFAULT_OBJECTIVE: Dict[str, Any] = {
    "min_r2_raw": 0.97,
    "min_r2_norm": 0.94,
    "min_alive_gt_1pct": 64,
    "min_alive_frac": 0.10,
    "min_effective_alive_latents": 64.0,
    "min_topk_saturated_frac": 0.95,
}
