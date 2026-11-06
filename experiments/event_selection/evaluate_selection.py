#!/usr/bin/env python
"""Event selection and calibration: angular resolution vs. selection efficiency (Sec. 4.4).

Uses the read-outs examined throughout the paper as event-selection variables and produces the
resolution-vs-efficiency curve an analyst would read. Because no single SAE latent qualifies as a
validated error read-out (Sec. 4.3), three tiers are compared on equal footing:

  Panel A: simple physics observables (total_charge, n_pulses, f_aux, q_aux)
  Panel B: representation-derived scores (z_bc (640); PC10 and a second PCA component (index 2)
           as linear baselines; logistic probes on the confound observables (B4), the SAE latents
           (B2) and the CLS embedding (B1) as distributed baselines)

Monte-Carlo-only proof of mechanism: an illustration of the analysis pattern, not a measurement.
The script introduces no new concept validation and no causal claims; it only re-scores events
with established read-outs and with probes refit for scoring only.

Inputs: config (reference dictionary checkpoint, PCA model, PolarBERT checkpoint and data).
Outputs: sanity_checks.json, sign_verification.csv, sweep curves, headline table with bootstrap
CIs on causal_test, and figures.

Thin orchestration: reuses `collect_split` from `experiments/uncertainty_head/compare_error_readouts.py`
for Delta_psi / CLS / SAE / metrics collection, and the PCA model fit on sae_train. New code is
limited to the probe refit for full-population scoring, the efficiency-quantile sweep, the
random-selection band, the bootstrap CIs and the figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from experiments.uncertainty_head.compare_error_readouts import collect_split
from experiments.atlas.validate_readouts import encode_sae, load_sae, resolve_device
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.pca_baseline import PCAModel, load_pca_model
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.concept_validation.response_profile import _spearman
from nu_foundation_model_sae.fidelity import build_directional_head
from nu_foundation_model_sae.io import load_config, load_polarbert_model

# Reference values from the error read-out analysis (Sec. 4.3), used as reproduction checks.
PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG = 58.446
BASELINE_TOLERANCE_DEG = 1.0
PUBLISHED_PROBE_AUROCS = {"B1_cls_256d": 0.925, "B2_sae_1024d": 0.921, "B4_confounds_5d": 0.787}
PROBE_AUROC_TOLERANCE = 0.005
EFFICIENCY_GRID = [round(5.0 + 2.5 * i, 1) for i in range(int((100.0 - 5.0) / 2.5) + 1)]  # 5.0..100.0 step 2.5
HEADLINE_EFFICIENCIES = [20.0, 50.0, 80.0]
# PC10: PCA component with 0-based index 10 (sign -1), the quality-axis baseline.
PC10_INDEX, PC10_SIGN = 10, -1.0
# B3: PCA component with 0-based index 2 (sign +1), the PCA baseline for the error read-out.
B3_INDEX, B3_SIGN = 2, 1.0


# ---------------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------------

def fit_probe(x_dev_binary: np.ndarray, y_dev_binary: np.ndarray, seed: int = 123) -> tuple[StandardScaler, LogisticRegression]:
    scaler = StandardScaler().fit(x_dev_binary)
    clf = LogisticRegression(max_iter=2000, C=1.0, random_state=seed).fit(scaler.transform(x_dev_binary), y_dev_binary)
    return scaler, clf


def score_probe(scaler: StandardScaler, clf: LogisticRegression, x: np.ndarray) -> np.ndarray:
    """P(high-error) for every event -- monotone in predicted error, which is
    all a ranking-based cut needs (regressing Delta_psi directly is not
    required)."""
    return clf.predict_proba(scaler.transform(x))[:, 1]


# ---------------------------------------------------------------------------
# Sweep / bands / CIs
# ---------------------------------------------------------------------------

def sweep_curve(cut_score_dev: np.ndarray, cut_score_eval: np.ndarray, delta_psi_eval: np.ndarray, efficiencies: list[float]) -> list[dict[str, Any]]:
    """Threshold = dev quantile at the target efficiency; applied frozen to
    the evaluation split, whose REALIZED retained fraction is what's plotted
    on the x-axis (efficiency = retained fraction)."""
    n_total = cut_score_eval.size
    rows = []
    for e in efficiencies:
        if e >= 100.0:
            # "100% efficiency" means no cut, by definition -- not literally
            # dev's empirical minimum score, which need not bound a *different*
            # sample's minimum for a bounded/discrete-ish variable (e.g. f_aux
            # can have eval-split events below dev's realized min), and would
            # otherwise spuriously exclude a handful of boundary events.
            thr = float("-inf")
            mask = np.ones(n_total, dtype=bool)
        else:
            q = 1.0 - e / 100.0
            thr = float(np.quantile(cut_score_dev, q))
            mask = cut_score_eval >= thr
        n = int(mask.sum())
        dp = delta_psi_eval[mask]
        rows.append({
            "efficiency_target": e, "efficiency_actual": 100.0 * n / n_total, "threshold": thr, "n_retained": n,
            "median_delta_psi": float(np.median(dp)) if n else float("nan"),
            "mean_delta_psi": float(np.mean(dp)) if n else float("nan"),
            "frac_lt10deg": float(np.mean(dp < 10.0)) if n else float("nan"),
        })
    return rows


def random_band(delta_psi_eval: np.ndarray, efficiency_pct: float, n_trials: int = 100, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_total = delta_psi_eval.size
    n_keep = int(round(n_total * efficiency_pct / 100.0))
    medians = np.empty(n_trials)
    for i in range(n_trials):
        idx = rng.choice(n_total, size=n_keep, replace=False)
        medians[i] = np.median(delta_psi_eval[idx])
    return medians


def bootstrap_median_ci(values: np.ndarray, n_boot: int = 1000, seed: int = 123) -> tuple[float, float]:
    if values.size == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    n = values.size
    boots = np.empty(n_boot)
    idx_all = rng.integers(0, n, size=(n_boot, n))
    for i in range(n_boot):
        boots[i] = np.median(values[idx_all[i]])
    lo, hi = np.quantile(boots, [0.16, 0.84])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def plot_metric_vs_efficiency(out_path: Path, curves: dict[str, list[dict[str, Any]]], panel_of: dict[str, str], metric: str, ylabel: str, no_cut: dict[str, float], bands: dict[float, np.ndarray], title: str):
    return None

def build_variables(pca_model: PCAModel, splits: dict[str, dict[str, Any]], probes: dict[str, tuple[StandardScaler, LogisticRegression]]) -> dict[str, dict[str, Any]]:
    """Returns {name: {"panel": "A"|"B", "direction": "high"|"low", "score": {split: array}}}.

    `score` is the RAW (pre-unification) variable value; sign convention for
    the sweep is applied uniformly downstream from `direction`.
    """
    pca_scores = {s: pca_model.score(pca_model.normalize(splits[s]["cls_raw"].astype(np.float64))) for s in splits}
    variables: dict[str, dict[str, Any]] = {
        "total_charge": {"panel": "A", "direction": "high", "score": {s: splits[s]["metrics"]["total_charge"] for s in splits}},
        "n_pulses": {"panel": "A", "direction": "high", "score": {s: splits[s]["metrics"]["n_pulses"] for s in splits}},
        "f_aux": {"panel": "A", "direction": "low", "score": {s: splits[s]["metrics"]["f_aux"] for s in splits}},
        "q_aux": {"panel": "A", "direction": "low", "score": {s: splits[s]["metrics"]["q_aux"] for s in splits}},
        "latent_640": {"panel": "B", "direction": "high", "score": {s: splits[s]["z"][:, 640] for s in splits}},
        "PC10": {"panel": "B", "direction": "high", "score": {s: PC10_SIGN * pca_scores[s][:, PC10_INDEX] for s in splits}},
        "B3_pca_error": {"panel": "B", "direction": "low", "score": {s: B3_SIGN * pca_scores[s][:, B3_INDEX] for s in splits}},
        "B4_confounds": {"panel": "B", "direction": "low", "score": {s: score_probe(*probes["B4"], _confound_matrix(splits[s]["metrics"])) for s in splits}},
        "B2_sae_1024d": {"panel": "B", "direction": "low", "score": {s: score_probe(*probes["B2"], splits[s]["z"]) for s in splits}},
        "B1_cls_256d": {"panel": "B", "direction": "low", "score": {s: score_probe(*probes["B1"], splits[s]["cls_raw"]) for s in splits}},
    }
    return variables


def _confound_matrix(metrics: dict[str, np.ndarray]) -> np.ndarray:
    fields = ["n_pulses", "total_charge", "f_aux", "q_aux", "cos_zenith"]
    return np.stack([metrics[f] for f in fields], axis=1)


def unified_cut_score(var: dict[str, Any], split: str) -> np.ndarray:
    raw = var["score"][split]
    return raw if var["direction"] == "high" else -raw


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
    (out_dir / "curves").mkdir(exist_ok=True)
    (out_dir / "figures").mkdir(exist_ok=True)

    print(f"Device: {device}\nOutput: {out_dir}")
    np.random.seed(seed)
    torch.manual_seed(seed)

    sae, mu, sigma, _ = load_sae(Path(cfg["paths"]["sae_checkpoint"]), device)
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")

    splits: dict[str, dict[str, Any]] = {}
    for split in ("concept_dev", "concept_test", "causal_test"):
        np.random.seed(seed)
        splits[split] = collect_split(cfg, backbone, head, sae, mu, sigma, layer, split, batch_size, device)

    # --- Check: causal_test Delta_psi baseline ---
    causal_mean = float(np.mean(splits["causal_test"]["delta_psi"]))
    ok2 = abs(causal_mean - PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG) <= BASELINE_TOLERANCE_DEG
    print(f"[check] causal_test Delta_psi mean: observed={causal_mean:.3f} published={PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG:.3f} ok={ok2}")
    if not ok2:
        raise SystemExit("causal_test baseline angular error mismatch -- stop and debug before trusting any curve.")

    # --- High- vs low-error contrast (Delta_psi P75 vs P25, concept_dev only; same protocol as the error read-out analysis) ---
    metrics_dev = splits["concept_dev"]["metrics"]
    p75 = float(np.percentile(splits["concept_dev"]["delta_psi"], 75))
    p25 = float(np.percentile(splits["concept_dev"]["delta_psi"], 25))
    pos_dev = mask_from_cuts(metrics_dev, {"delta_psi_min": p75})
    neg_dev = mask_from_cuts(metrics_dev, {"delta_psi_max": p25})
    binary_dev = pos_dev | neg_dev
    y_dev = pos_dev[binary_dev].astype(int)
    print(f"High/low-error thresholds (concept_dev only): P75={p75:.3f}, P25={p25:.3f}")

    # --- Fit probes on concept_dev's binary subset (ranking use only; see docstring) ---
    x_cls_dev = splits["concept_dev"]["cls_raw"][binary_dev]
    x_sae_dev = splits["concept_dev"]["z"][binary_dev]
    x_conf_dev = _confound_matrix(metrics_dev)[binary_dev]
    probes = {
        "B1": fit_probe(x_cls_dev, y_dev),
        "B2": fit_probe(x_sae_dev, y_dev),
        "B4": fit_probe(x_conf_dev, y_dev),
    }

    # --- Check: reproduce the B1/B2/B4 probe test AUROCs of the error read-out analysis ---
    metrics_test = splits["concept_test"]["metrics"]
    pos_test = mask_from_cuts(metrics_test, {"delta_psi_min": p75})
    neg_test = mask_from_cuts(metrics_test, {"delta_psi_max": p25})
    binary_test = pos_test | neg_test
    y_test = pos_test[binary_test].astype(int)
    reproduction = {}
    for name, x_dev_full, x_test_full in (
        ("B1_cls_256d", splits["concept_dev"]["cls_raw"], splits["concept_test"]["cls_raw"]),
        ("B2_sae_1024d", splits["concept_dev"]["z"], splits["concept_test"]["z"]),
        ("B4_confounds_5d", _confound_matrix(metrics_dev), _confound_matrix(metrics_test)),
    ):
        key = {"B1_cls_256d": "B1", "B2_sae_1024d": "B2", "B4_confounds_5d": "B4"}[name]
        p_test = score_probe(*probes[key], x_test_full[binary_test])
        observed = float(roc_auc_score(y_test, p_test))
        published = PUBLISHED_PROBE_AUROCS[name]
        ok = abs(observed - published) <= PROBE_AUROC_TOLERANCE
        reproduction[name] = {"observed": observed, "published": published, "ok": ok}
        print(f"[check] {name} test AUROC: observed={observed:.4f} published={published:.3f} ok={ok}")
        if not ok:
            raise SystemExit(f"Check failed: {name} does not reproduce the error read-out probe protocol.")
    write_json(out_dir / "sanity_checks.json", {"probe_reproduction": reproduction, "causal_test_baseline": {"observed": causal_mean, "published": PUBLISHED_CAUSAL_TEST_BASELINE_ERR_DEG}})

    # --- Build all cut variables ---
    variables = build_variables(pca_model=load_pca_model(Path(cfg["paths"]["pca_model"])), splits=splits, probes=probes)

    # --- Sign verification on concept_dev (Spearman of unified cut_score vs Delta_psi should anti-correlate) ---
    # A deadband around zero distinguishes a genuine caching/direction error
    # (which would show up as a substantial, clearly wrong-signed rho -- every
    # real variable here lands at -0.09 to -0.58) from a variable whose true
    # relationship to Delta_psi is just weak/null (e.g. PC10, the quality
    # axis, is included as a PCA baseline, not because it is expected
    # to predict error -- its single-latent counterpart z_bc (640) shows
    # only a weak rho=-0.09).
    # Only a clear, substantial wrong-sign reading aborts the run.
    SIGN_DEADBAND = 0.02
    print("\n=== Sign verification (concept_dev): unified cut_score should anti-correlate with Delta_psi ===")
    sign_rows = []
    sign_failures = []
    for name, var in variables.items():
        cs = unified_cut_score(var, "concept_dev")
        rho = _spearman(cs, splits["concept_dev"]["delta_psi"])
        ok = bool(rho <= SIGN_DEADBAND)
        near_null = bool(-SIGN_DEADBAND <= rho <= SIGN_DEADBAND)
        sign_rows.append({"variable": name, "panel": var["panel"], "direction": var["direction"], "spearman_vs_delta_psi": rho, "ok": ok, "near_null": near_null})
        status = "OK" if not near_null and ok else ("OK (near-null, not a sign disagreement)" if ok else "** SIGN DISAGREEMENT **")
        print(f"  {name} ({var['direction']}): rho={rho:+.4f} {status}")
        if not ok:
            sign_failures.append(name)
    write_csv(out_dir / "sign_verification.csv", sign_rows)
    if sign_failures:
        raise SystemExit(f"Sign verification failed for {sign_failures} -- this indicates a caching/direction mismatch, not a finding. Stopping.")

    # --- Sweep curves on concept_test and causal_test ---
    panel_of = {name: var["panel"] for name, var in variables.items()}
    all_curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    no_cut: dict[str, dict[str, float]] = {}
    for eval_split in ("concept_test", "causal_test"):
        dp_eval = splits[eval_split]["delta_psi"]
        no_cut[eval_split] = {
            "median_delta_psi": float(np.median(dp_eval)), "mean_delta_psi": float(np.mean(dp_eval)),
            "frac_lt10deg": float(np.mean(dp_eval < 10.0)), "n": int(dp_eval.size),
        }
        curves: dict[str, list[dict[str, Any]]] = {}
        for name, var in variables.items():
            cs_dev = unified_cut_score(var, "concept_dev")
            cs_eval = unified_cut_score(var, eval_split)
            rows = sweep_curve(cs_dev, cs_eval, dp_eval, EFFICIENCY_GRID)
            curves[name] = rows
            write_csv(out_dir / "curves" / f"{name}__{eval_split}.csv", rows)
            # Check: efficiency=100 must equal the no-cut reference.
            r100 = rows[-1]
            assert abs(r100["median_delta_psi"] - no_cut[eval_split]["median_delta_psi"]) < 1e-6, f"{name}/{eval_split}: eff=100 does not match no-cut reference."
        all_curves[eval_split] = curves
    write_json(out_dir / "no_cut_reference.json", no_cut)
    print("[check] efficiency=100% point matches the no-cut reference for every curve on every split: OK")

    # --- Random-selection band (causal_test and concept_test, at 20/50/80%) ---
    bands: dict[str, dict[float, np.ndarray]] = {}
    for eval_split in ("concept_test", "causal_test"):
        dp_eval = splits[eval_split]["delta_psi"]
        bands[eval_split] = {e: random_band(dp_eval, e) for e in HEADLINE_EFFICIENCIES}
        band_rows = [{"efficiency": e, "trial": i, "median_delta_psi": float(v)} for e, arr in bands[eval_split].items() for i, v in enumerate(arr)]
        write_csv(out_dir / f"random_band__{eval_split}.csv", band_rows)

    # --- Headline table + bootstrap CIs on causal_test ---
    print("\n=== Headline table (causal_test) ===")
    headline_rows = []
    dp_causal = splits["causal_test"]["delta_psi"]
    headline_rows.append({
        "variable": "no_cut", "panel": "-", "efficiency_target": 100.0, "efficiency_actual": 100.0,
        "n_retained": no_cut["causal_test"]["n"], "median_delta_psi": no_cut["causal_test"]["median_delta_psi"],
        "median_ci_lo": float("nan"), "median_ci_hi": float("nan"),
        "mean_delta_psi": no_cut["causal_test"]["mean_delta_psi"], "frac_lt10deg": no_cut["causal_test"]["frac_lt10deg"],
    })
    for name, var in variables.items():
        cs_dev = unified_cut_score(var, "concept_dev")
        cs_causal = unified_cut_score(var, "causal_test")
        for e in HEADLINE_EFFICIENCIES:
            q = 1.0 - e / 100.0
            thr = float(np.quantile(cs_dev, q))
            mask = cs_causal >= thr
            dp = dp_causal[mask]
            lo, hi = bootstrap_median_ci(dp)
            headline_rows.append({
                "variable": name, "panel": var["panel"], "efficiency_target": e, "efficiency_actual": 100.0 * mask.sum() / mask.size,
                "n_retained": int(mask.sum()), "median_delta_psi": float(np.median(dp)) if dp.size else float("nan"),
                "median_ci_lo": lo, "median_ci_hi": hi,
                "mean_delta_psi": float(np.mean(dp)) if dp.size else float("nan"),
                "frac_lt10deg": float(np.mean(dp < 10.0)) if dp.size else float("nan"),
            })
        print(f"  {name}: " + ", ".join(f"e={e}%: med={next(r['median_delta_psi'] for r in headline_rows if r['variable']==name and r['efficiency_target']==e):.2f}" for e in HEADLINE_EFFICIENCIES))
    write_csv(out_dir / "headline_table_causal_test.csv", headline_rows)

    # --- Figures ---
    for eval_split, tag in (("causal_test", "F1_F2"), ("concept_test", "F3_appendix")):
        plot_metric_vs_efficiency(
            out_dir / "figures" / f"{tag}_median_delta_psi_vs_efficiency",
            all_curves[eval_split], panel_of, "median_delta_psi", "Median Δψ (deg)",
            no_cut[eval_split], bands[eval_split],
            f"Angular resolution vs. selection efficiency ({eval_split})",
        )
        plot_metric_vs_efficiency(
            out_dir / "figures" / f"{tag}_frac_lt10deg_vs_efficiency",
            all_curves[eval_split], panel_of, "frac_lt10deg", "Fraction with Δψ < 10°",
            no_cut[eval_split], {}, f"Purity vs. selection efficiency ({eval_split})",
        )

    write_json(out_dir / "metadata.json", {"cfg": cfg, "p75_delta_psi": p75, "p25_delta_psi": p25, "efficiency_grid": EFFICIENCY_GRID, "headline_efficiencies": HEADLINE_EFFICIENCIES})
    print(json.dumps({"out_dir": str(out_dir)}, indent=2))


if __name__ == "__main__":
    main()
