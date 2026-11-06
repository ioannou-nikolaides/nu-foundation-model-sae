#!/usr/bin/env python
"""Aggregate the per-entry results of a parallelized AuxK hyperparameter selection (Table 2).

Each parallel task writes a one-row results.csv under
``<root>/entry_<i>/.../results.csv``. This collates them into a single
``results.csv`` + ``results.json`` at the array root, ordered by entry index.

    python -m experiments.sae.summarize_auxk_selection \
        --root $NFM_ARTIFACT_ROOT/reproduced/<array output dir>
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Array root dir.")
    args = p.parse_args()

    entry_dirs = sorted(
        args.root.glob("entry_*"),
        key=lambda d: int(re.sub(r"\D", "", d.name) or -1),
    )
    rows = []
    for d in entry_dirs:
        hits = sorted(d.rglob("results.csv"))
        if not hits:
            print(f"[warn] no results.csv under {d}")
            continue
        with hits[0].open() as f:
            for r in csv.DictReader(f):
                r["_entry"] = d.name
                rows.append(r)

    if not rows:
        raise SystemExit(f"No results found under {args.root}")

    out_csv = args.root / "results.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (args.root / "results.json").write_text(json.dumps(rows, indent=2))
    print(f"Aggregated {len(rows)} rows -> {out_csv}")

    cols = ["label", "aux_coef", "dead_steps_threshold", "aux_k",
            "dead_latents", "alive_gt_1pct", "effective_alive_latents",
            "val_r2_raw", "fid_recovered", "final_aux_main_ratio"]
    print("\n" + " | ".join(c for c in cols))
    for r in rows:
        print(" | ".join(str(r.get(c, "")) for c in cols))


if __name__ == "__main__":
    main()
