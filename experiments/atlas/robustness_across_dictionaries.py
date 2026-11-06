#!/usr/bin/env python
"""Robustness of the named read-outs across dictionaries (Sec. 3.3, Appendix B.5).

For each layer-8 dictionary in {expansion 4 / k=8, expansion 4 / k=32, expansion 8 / k=16,
expansion 2 / k=16} plus the reference dictionary (expansion 4, k=16, seed 1), which doubles as
the sanity criterion, the existing association and response-profile steps are rerun with only the
SAE checkpoint changed:
  - run_response_profile (auxiliary_charge_response) -> per-latent ams -> f_aux
    landscape counts (|ams| >= 0.85 on both sides, threshold scaled by hidden/1024);
  - matched-control validation (clean_vs_auxiliary_dominated) on concept_dev + concept_test
    -> best clean analog dev/test AUROC + min control AUROC;
  - matched-control validation (auxiliary_dominated) -> auxiliary analog.
No causal step is run.

Sanity criterion: the reference dictionary reproduces the clean-event AUROC of z_bc (latent 640),
about 0.913 on concept_dev. A concept counts as robust across the grid if every evaluable
dictionary has a clean analog that survives the matched controls with test AUROC >= 0.80 and a
bimodal landscape (>= 100 latents on each side, scaled by hidden/1024).

Inputs: SAE checkpoints under --sae-root. Outputs: per-dictionary directories, manifest.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from experiments.atlas.step_runner import Manifest, run_step

GRID = {  # name -> (checkpoint rel path, hidden_dim)
    "exp4_k16_canonical": ("sae_layer8_seed1_exp4_k16.pt", 1024),
    "exp4_k8":  ("sae_layer8_seed1_exp4_k8.pt", 1024),
    "exp4_k32": ("sae_layer8_seed1_exp4_k32.pt", 1024),
    "exp8_k16": ("sae_layer8_seed1_exp8_k16.pt", 2048),
    "exp2_k16": ("sae_layer8_seed1_exp2_k16.pt", 512),
}
CLEAN_CFG = "experiments/atlas/configs/concepts/clean_vs_auxiliary_dominated.yaml"
AUX_CFG = "experiments/atlas/configs/concepts/auxiliary_dominated_vs_clean.yaml"
PROFILE_CFG = "experiments/atlas/configs/profiles/response_profiles.yaml"
AMS_THR = 0.85
LANDSCAPE_BASE = 100  # per 1024 hidden units


def _run(argv, sae_ckpt, log):
    env = dict(os.environ); env["SAE_CHECKPOINT"] = str(sae_ckpt)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as fh:
        r = subprocess.run(argv, env=env, stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise RuntimeError(f"{argv[1]} exited {r.returncode}; see {log}")


def _best_clean(rankings_csv: Path):
    """Best control-surviving clean candidate (max auroc among survives_controls) from a rankings CSV."""
    if not rankings_csv.exists():
        return None
    rows = list(csv.DictReader(rankings_csv.open()))
    def f(r, k, d=float("nan")):
        try: return float(r.get(k, d))
        except (TypeError, ValueError): return d
    surv = [r for r in rows if str(r.get("survives_controls", "")).lower() in ("true", "1")]
    pool = surv or rows
    if not pool:
        return None
    best = max(pool, key=lambda r: f(r, "auroc", -1))
    return {"latent": int(float(best.get("latent", -1))), "auroc": f(best, "auroc"),
            "min_control_auroc": f(best, "min_control_auroc"),
            "survives_controls": str(best.get("survives_controls", "")).lower() in ("true", "1")}


def _landscape_counts(response_csv: Path, hidden: int):
    if not response_csv.exists():
        return None
    rows = list(csv.DictReader(response_csv.open()))
    def ams(r):
        for k in ("aux_monotonic_score", "ams"):
            if k in r and r[k] not in ("", None):
                try: return float(r[k])
                except ValueError: return None
        return None
    vals = [a for a in (ams(r) for r in rows) if a is not None]
    n_aux = sum(1 for a in vals if a >= AMS_THR)
    n_clean = sum(1 for a in vals if a <= -AMS_THR)
    thr = LANDSCAPE_BASE * hidden / 1024.0
    return {"n_aux_ge_0.85": n_aux, "n_clean_le_-0.85": n_clean, "scaled_threshold": thr,
            "bimodal": (n_aux >= thr and n_clean >= thr), "n_latents_scored": len(vals)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--sae-root", type=Path,
                    default=Path(os.environ.get("NFM_ARTIFACT_ROOT", ".")) / "reproduced" / "sae")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    manifest = Manifest(out_dir / "manifest.json")

    def ckpt(name): return args.sae_root / GRID[name][0]

    def per_dict(name, sdir, is_criterion=False):
        hidden = GRID[name][1]
        # response profile -> landscape
        prof_dir = sdir / "response_profile"
        _run([sys.executable, "experiments/atlas/compute_response_profiles.py",
              "--config", PROFILE_CFG, "--sae-checkpoint", str(ckpt(name)),
              "--output-dir", str(prof_dir)], ckpt(name), sdir / "profile.log")
        landscape = _landscape_counts(prof_dir / "response_scores.csv", hidden)
        # clean-event validation on dev + test
        cd = sdir / "clean_dev"; ct = sdir / "clean_test"
        _run([sys.executable, "experiments/atlas/validate_readouts.py",
              "--config", CLEAN_CFG, "--sae-checkpoint", str(ckpt(name)),
              "--split", "concept_dev", "--output-dir", str(cd)], ckpt(name), sdir / "clean_dev.log")
        _run([sys.executable, "experiments/atlas/validate_readouts.py",
              "--config", CLEAN_CFG, "--sae-checkpoint", str(ckpt(name)),
              "--split", "concept_test", "--output-dir", str(ct)], ckpt(name), sdir / "clean_test.log")
        # auxiliary-dominated validation on dev
        ad = sdir / "aux_dev"
        _run([sys.executable, "experiments/atlas/validate_readouts.py",
              "--config", AUX_CFG, "--sae-checkpoint", str(ckpt(name)),
              "--split", "concept_dev", "--output-dir", str(ad)], ckpt(name), sdir / "aux_dev.log")
        row = {"dict": name, "hidden": hidden,
               "clean_dev": _best_clean(cd / "latent_rankings.csv"),
               "clean_test": _best_clean(ct / "latent_rankings.csv"),
               "aux_dev": _best_clean(ad / "latent_rankings.csv"),
               "landscape": landscape}
        (sdir / "row.json").write_text(json.dumps(row, indent=2))
        manifest.data.setdefault("grid", {})[name] = row; manifest._flush()
        print(json.dumps(row, indent=2), flush=True)
        if is_criterion:
            cdv = (row.get("clean_dev") or {}).get("auroc")
            criterion = {"dict": name, "clean_dev_auroc": cdv, "target": 0.913, "tol": 0.02,
                    "passed": (cdv is not None and abs(cdv - 0.913) <= 0.02)}
            manifest.data["criterion"] = criterion; manifest._flush()
            print(json.dumps({"criterion": criterion}, indent=2), flush=True)
            if not criterion["passed"]:
                raise RuntimeError(f"reference-dictionary sanity criterion failed: clean_dev_auroc={cdv}")
        return row

    # sanity criterion on the reference dictionary first
    criterion = run_step("criterion_canonical", lambda sdir: per_dict("exp4_k16_canonical", sdir, is_criterion=True), manifest, out_dir)
    if criterion is None:
        (out_dir / "CRITERION_NOT_MET.txt").write_text("reference dictionary (expansion 4, k=16) sanity criterion failed; dictionary-robustness analysis skipped.")
        manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); manifest._flush()
        print("SANITY CRITERION FAILED -> dictionary-robustness analysis skipped", flush=True); return

    for name in ("exp4_k8", "exp4_k32", "exp8_k16", "exp2_k16"):
        if not ckpt(name).exists():
            manifest.data.setdefault("grid", {})[name] = {"skipped": "checkpoint missing"}; manifest._flush()
            continue
        run_step(f"dict_{name}", lambda sdir, name=name: per_dict(name, sdir), manifest, out_dir)

    manifest.data["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); manifest._flush()
    print(json.dumps({"done": [k for k, v in manifest.data["steps"].items() if v.get("status") == "done"],
                      "failed": [k for k, v in manifest.data["steps"].items() if v.get("status") == "failed"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
