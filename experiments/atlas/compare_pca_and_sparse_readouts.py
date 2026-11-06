#!/usr/bin/env python
"""PCA baseline for the layer-8 SAE comparison (Appendix B.3; CPU, cache-only).

Fits PCA on ``sae_train`` CLS activations in the SAE's normalized frame, ranks
components per concept on ``concept_dev``, validates the selected components on
``concept_test``, profiles confounds and reconstruction fidelity, and emits the
PCA-vs-SAE comparison table. The causal removal half runs separately on
GPU (the PCA component removal driver) and consumes ``pca_model_layer8.npz`` +
``selected_components.json`` written here.

Everything here loads the pre-materialized per-split activation cache, so no
backbone pass is needed and it is CPU-only.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple


import numpy as np
import torch

from experiments.atlas.validate_readouts import (
    auroc_from_scores, mask_from_cuts, matched_indices, top_mask,
)
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.concept_validation.pca_baseline import (
    PCAModel, fit_pca_streaming, orient_signs, reconstruction_r2, save_pca_model,
    spearman_corr,
)
from nu_foundation_model_sae.io import load_config

ENRICH_Q = [0.01, 0.05, 0.10]


# --------------------------------------------------------------------------- io


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    keys: List[str] = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def load_split_l8(cfg: Dict[str, Any], split: str, layer: int) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, Dict[str, np.ndarray]]:
    acts, directions, charges, lengths, aux, _meta = collect_or_load_split(
        model=None,
        data_dir=Path(cfg["paths"]["data_dir"]),
        split_name=split,
        layers=[layer],
        batch_size=int(cfg["activations"]["data_batch_size"]),
        device=torch.device("cpu"),
        output_root=Path(cfg["paths"]["cache_root"]),
        use_cache=True,
    )
    return acts[layer].numpy().astype(np.float32), directions, charges, aux


# ------------------------------------------------------------------- metrics


def matched_control_aurocs(
    scores_binary: np.ndarray,      # signed score for one component on the binary subset
    labels: np.ndarray,
    metrics_binary: Dict[str, np.ndarray],
    specs: Dict[str, Sequence[str]],
    bins: int,
    min_per_class: int,
    seed: int,
    idx_cache: Dict[str, np.ndarray],
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for name, fields in specs.items():
        if name not in idx_cache:
            idx_cache[name] = matched_indices(labels, metrics_binary, list(fields), bins, min_per_class, seed)
        idx = idx_cache[name]
        if len(idx) == 0:
            out[name] = float("nan")
        else:
            out[name] = auroc_from_scores(labels[idx], scores_binary[idx])
    return out


def rank_binary_concept(
    S_dev: np.ndarray, S_test: np.ndarray,
    metrics_dev: Dict[str, np.ndarray], metrics_test: Dict[str, np.ndarray],
    concept: Dict[str, Any], controls_cfg: Dict[str, Any], evr: np.ndarray,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Rank all PCA components on a binary contrast (dev), return rows + signs.

    Signs oriented on dev; AUROC/enrichment/controls reported on dev for ranking
    and on test for the top components (validation columns).
    """
    pos_d = mask_from_cuts(metrics_dev, concept["positive"])
    neg_d = mask_from_cuts(metrics_dev, concept["negative"])
    signs = orient_signs(S_dev, pos_d, neg_d)                     # (C,)
    Sd = S_dev * signs
    St = S_test * signs
    C = Sd.shape[1]

    bin_d = pos_d | neg_d
    y_d = pos_d[bin_d]
    base_d = float(pos_d.mean())
    metrics_bin_d = {k: v[bin_d] for k, v in metrics_dev.items()}

    pos_t = mask_from_cuts(metrics_test, concept["positive"])
    neg_t = mask_from_cuts(metrics_test, concept["negative"])
    bin_t = pos_t | neg_t
    y_t = pos_t[bin_t]
    base_t = float(pos_t.mean())
    metrics_bin_t = {k: v[bin_t] for k, v in metrics_test.items()}

    bins = int(controls_cfg["quantile_bins"])
    mpc = int(controls_cfg["min_per_class_per_bin"])
    seed = int(controls_cfg["random_seed"])
    specs = controls_cfg["specs"]
    idx_cache_d: Dict[str, np.ndarray] = {}
    idx_cache_t: Dict[str, np.ndarray] = {}

    rows: List[Dict[str, Any]] = []
    for j in range(C):
        sd = Sd[bin_d, j]
        auroc_d = auroc_from_scores(y_d, sd)
        row: Dict[str, Any] = {
            "pc": j,
            "sign": int(signs[j]),
            "explained_var_ratio": float(evr[j]),
            "dev_auroc": auroc_d,
            "dev_delta": float(Sd[pos_d, j].mean() - Sd[neg_d, j].mean()),
        }
        for q in ENRICH_Q:
            m = top_mask(Sd[:, j], q)
            row[f"dev_top{int(q*100)}_enrichment"] = float(pos_d[m].mean()) / max(base_d, 1e-12)
        ctrl_d = matched_control_aurocs(sd, y_d, metrics_bin_d, specs, bins, mpc, seed, idx_cache_d)
        finite = [v for v in ctrl_d.values() if np.isfinite(v)]
        row["dev_min_control_auroc"] = min(finite) if finite else float("nan")
        rows.append(row)

    rows.sort(key=lambda r: (r["dev_auroc"] if np.isfinite(r["dev_auroc"]) else -1), reverse=True)

    # Validate the top components on test (held out).
    top_n = max(int(controls_cfg.get("validate_top_n", 8)), 1)
    for row in rows[:top_n]:
        j = row["pc"]
        st = St[bin_t, j]
        row["test_auroc"] = auroc_from_scores(y_t, st)
        row["test_delta"] = float(St[pos_t, j].mean() - St[neg_t, j].mean())
        for q in ENRICH_Q:
            m = top_mask(St[:, j], q)
            row[f"test_top{int(q*100)}_enrichment"] = float(pos_t[m].mean()) / max(base_t, 1e-12)
        ctrl_t = matched_control_aurocs(st, y_t, metrics_bin_t, specs, bins, mpc, seed, idx_cache_t)
        for name, v in ctrl_t.items():
            row[f"test_ctrl_{name}_auroc"] = v
        finite_t = [v for v in ctrl_t.values() if np.isfinite(v)]
        row["test_min_control_auroc"] = min(finite_t) if finite_t else float("nan")
    return rows, signs


def rank_charge_concept(
    S_dev: np.ndarray, S_test: np.ndarray,
    charge_dev: np.ndarray, charge_test: np.ndarray,
    metrics_dev: Dict[str, np.ndarray], metrics_test: Dict[str, np.ndarray],
    concept: Dict[str, Any], controls_cfg: Dict[str, Any], evr: np.ndarray,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """Rank components by |Spearman| against log10(total_charge) on dev.

    Sign oriented so higher score ↔ higher charge. Reports the continuous
    response (Spearman over log-width charge bins) for the top component and a
    secondary high/low binary AUROC.
    """
    logc_d = np.log10(np.clip(charge_dev, 1.0, None))
    logc_t = np.log10(np.clip(charge_test, 1.0, None))
    C = S_dev.shape[1]

    # sign: rho>=0 -> +1
    signs = np.ones(C, dtype=np.float32)
    dev_rho = np.empty(C)
    for j in range(C):
        rho = spearman_corr(S_dev[:, j], logc_d)
        dev_rho[j] = rho
        signs[j] = 1.0 if (not np.isfinite(rho) or rho >= 0) else -1.0
    Sd = S_dev * signs
    St = S_test * signs

    # high/low binary masks (dev + test) for a secondary AUROC + controls.
    hq = float(concept["binary"]["high_quantile"])
    lq = float(concept["binary"]["low_quantile"])
    hi_d = charge_dev >= np.quantile(charge_dev, hq)
    lo_d = charge_dev <= np.quantile(charge_dev, lq)
    bin_d = hi_d | lo_d
    y_d = hi_d[bin_d]
    hi_t = charge_test >= np.quantile(charge_test, hq)
    lo_t = charge_test <= np.quantile(charge_test, lq)
    bin_t = hi_t | lo_t
    y_t = hi_t[bin_t]

    bins = int(controls_cfg["quantile_bins"])
    mpc = int(controls_cfg["min_per_class_per_bin"])
    seed = int(controls_cfg["random_seed"])
    specs = controls_cfg["charge_target_specs"]      # never match on total_charge
    metrics_bin_d = {k: v[bin_d] for k, v in metrics_dev.items()}
    metrics_bin_t = {k: v[bin_t] for k, v in metrics_test.items()}
    idx_cache_d: Dict[str, np.ndarray] = {}
    idx_cache_t: Dict[str, np.ndarray] = {}

    rows: List[Dict[str, Any]] = []
    for j in range(C):
        row: Dict[str, Any] = {
            "pc": j,
            "sign": int(signs[j]),
            "explained_var_ratio": float(evr[j]),
            "dev_charge_spearman": float(abs(dev_rho[j])) if np.isfinite(dev_rho[j]) else float("nan"),
            "dev_charge_spearman_signed": float(dev_rho[j]),
            "dev_highlow_auroc": auroc_from_scores(y_d, Sd[bin_d, j]),
        }
        rows.append(row)
    rows.sort(key=lambda r: (r["dev_charge_spearman"] if np.isfinite(r["dev_charge_spearman"]) else -1), reverse=True)

    top_n = max(int(controls_cfg.get("validate_top_n", 8)), 1)
    # log-width charge bins for the monotonic response profile.
    n_bins = 10
    edges = np.linspace(logc_t.min(), logc_t.max(), n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    codes = np.clip(np.digitize(logc_t, edges[1:-1]), 0, n_bins - 1)
    for row in rows[:top_n]:
        j = row["pc"]
        row["test_charge_spearman_signed"] = spearman_corr(St[:, j], logc_t)
        row["test_highlow_auroc"] = auroc_from_scores(y_t, St[bin_t, j])
        bin_means = np.array([St[codes == b, j].mean() if (codes == b).any() else np.nan for b in range(n_bins)])
        row["test_bin_monotonic_spearman"] = spearman_corr(centers, bin_means)
        ctrl_t = matched_control_aurocs(St[bin_t, j], y_t, metrics_bin_t, specs, bins, mpc, seed, idx_cache_t)
        for name, v in ctrl_t.items():
            row[f"test_ctrl_{name}_auroc"] = v
        finite_t = [v for v in ctrl_t.values() if np.isfinite(v)]
        row["test_min_control_auroc"] = min(finite_t) if finite_t else float("nan")
    return rows, signs


# ------------------------------------------------------------------- confounds


def confound_rows(
    S_test: np.ndarray, metrics_test: Dict[str, np.ndarray],
    selected: List[Tuple[str, int]], variables: Sequence[str], threshold: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for concept_name, j in selected:
        row: Dict[str, Any] = {"axis": f"PC{j}", "selected_for": concept_name}
        mags = []
        for var in variables:
            if var not in metrics_test:
                row[f"rho_{var}"] = float("nan")
                continue
            rho = spearman_corr(S_test[:, j], metrics_test[var])
            row[f"rho_{var}"] = rho
            if np.isfinite(rho):
                mags.append((abs(rho), var))
        row["n_vars_abs_gt_thresh"] = int(sum(1 for m, _ in mags if m >= threshold))
        row["max_abs_corr"] = float(max((m for m, _ in mags), default=float("nan")))
        row["max_abs_corr_var"] = max(mags, default=(float("nan"), ""))[1]
        row["profile"] = "broad/mixed" if row["n_vars_abs_gt_thresh"] >= 3 else "concept-specific"
        rows.append(row)
    return rows


# ---------------------------------------------------------------------- plots


def plot_scree(model: PCAModel, out: Path):
    return None

def plot_concept_aurocs(concept_rank_curves: Dict[str, np.ndarray], out: Path):
    return None

def plot_confound_heatmap(rows: List[Dict[str, Any]], variables: Sequence[str], out: Path):
    return None

def plot_reconstruction(recon_rows: List[Dict[str, float]], k_sae: int, out: Path):
    return None

def sae_crosscheck(
    cfg: Dict[str, Any], device: torch.device,
    acts_test: np.ndarray, metrics_test: Dict[str, np.ndarray], charge_test: np.ndarray,
) -> Dict[int, Dict[str, float]]:
    """Encode the reference dictionary on the same test events and score the reference
    latents on their concepts, so the PCA-vs-SAE table is on identical events."""
    from experiments.atlas.validate_readouts import encode_sae, load_sae
    sae, mu, sigma, _ = load_sae(Path(cfg["paths"]["sae_checkpoint"]), device)
    z = encode_sae(sae, torch.from_numpy(acts_test), mu, sigma, device,
                   int(cfg["activations"]["data_batch_size"]))
    logc = np.log10(np.clip(charge_test, 1.0, None))
    out: Dict[int, Dict[str, float]] = {}
    concepts = cfg["concepts"]
    controls_cfg = cfg["controls"]
    for cname, ccfg in concepts.items():
        ref = ccfg.get("sae_reference", {})
        lat = ref.get("latent")
        if lat is None:
            continue
        rec: Dict[str, float] = {"firing_rate": float((z[:, lat] > 0).mean())}
        if ccfg["kind"] == "binary":
            pos = mask_from_cuts(metrics_test, ccfg["positive"])
            neg = mask_from_cuts(metrics_test, ccfg["negative"])
            b = pos | neg
            rec["test_auroc"] = auroc_from_scores(pos[b], z[b, lat])
            m = top_mask(z[:, lat], 0.01)
            rec["test_top1_enrichment"] = float(pos[m].mean()) / max(float(pos.mean()), 1e-12)
            idx = matched_indices(pos[b], {k: v[b] for k, v in metrics_test.items()},
                                  ["n_pulses", "total_charge", "zenith"],
                                  int(controls_cfg["quantile_bins"]),
                                  int(controls_cfg["min_per_class_per_bin"]),
                                  int(controls_cfg["random_seed"]))
            rec["matched_ctrl_auroc"] = (auroc_from_scores(pos[b][idx], z[b, lat][idx])
                                         if len(idx) else float("nan"))
        else:
            rec["test_charge_spearman"] = spearman_corr(z[:, lat], logc)
        out[int(lat)] = rec
    return out


# ------------------------------------------------------------------------ main


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-sae-crosscheck", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = args.output_dir or Path(cfg["paths"]["output_dir"])
    if cfg["paths"].get("timestamp_subdir") and args.output_dir is None:
        out_dir = out_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    device = torch.device("cpu")
    layer = int(cfg["activations"]["layer"])
    print(f"[pca] output: {out_dir}  layer: {layer}")

    # --- normalization frame (SAE checkpoint by default) ---
    try:
        sae_ckpt = torch.load(Path(cfg["paths"]["sae_checkpoint"]), map_location="cpu", weights_only=False)
    except TypeError:
        sae_ckpt = torch.load(Path(cfg["paths"]["sae_checkpoint"]), map_location="cpu")
    k_sae = int(sae_ckpt.get("k", 16))

    # --- load splits from cache ---
    acts_fit, _, _, _ = load_split_l8(cfg, cfg["activations"]["fit_split"], layer)
    acts_dev, _, charge_dev_t, metrics_dev = load_split_l8(cfg, cfg["activations"]["dev_split"], layer)
    acts_test, _, charge_test_t, metrics_test = load_split_l8(cfg, cfg["activations"]["test_split"], layer)
    acts_recon, _, _, _ = load_split_l8(cfg, cfg["activations"]["recon_split"], layer)
    charge_dev = charge_dev_t.numpy() if charge_dev_t is not None else metrics_dev["total_charge"]
    charge_test = charge_test_t.numpy() if charge_test_t is not None else metrics_test["total_charge"]

    if cfg["normalization"]["source"] == "sae_checkpoint":
        mu = sae_ckpt["mu"].numpy().reshape(-1)
        sigma = sae_ckpt["sigma"].numpy().reshape(-1)
        norm_source = "sae_checkpoint"
    else:
        mu = acts_fit.mean(0)
        sigma = acts_fit.std(0).clip(1e-4)
        norm_source = "sae_train"
    print(f"[pca] normalization source: {norm_source}")

    # --- fit PCA on sae_train ---
    model = fit_pca_streaming(acts_fit, mu, sigma, layer, norm_source,
                              n_components=int(cfg["pca"]["n_components"]))
    save_pca_model(out_dir / "pca_model_layer8.npz", model)
    print(f"[pca] fit done. cum var @16={model.cumulative_explained_variance_ratio[15]:.4f} "
          f"@64={model.cumulative_explained_variance_ratio[63]:.4f}")

    # --- score dev/test (normalized frame) ---
    S_dev = model.score(model.normalize(acts_dev))
    S_test = model.score(model.normalize(acts_test))
    np.savez(out_dir / "pca_scores_concept_dev_layer8.npz", scores=S_dev.astype(np.float32))
    np.savez(out_dir / "pca_scores_concept_test_layer8.npz", scores=S_test.astype(np.float32))

    controls_cfg = dict(cfg["controls"])
    controls_cfg["validate_top_n"] = 8
    evr = model.explained_variance_ratio

    selected: List[Tuple[str, int]] = []
    concept_curves: Dict[str, np.ndarray] = {}
    concept_best: Dict[str, Dict[str, Any]] = {}
    top_k = int(cfg["selection"]["top_components_per_concept"])

    for cname, ccfg in cfg["concepts"].items():
        if ccfg["kind"] == "binary":
            rows, _signs = rank_binary_concept(S_dev, S_test, metrics_dev, metrics_test,
                                               ccfg, controls_cfg, evr)
            curve = np.full(S_dev.shape[1], np.nan)
            for r in rows:
                curve[r["pc"]] = r["dev_auroc"]
            concept_curves[cname] = curve
        else:
            rows, _signs = rank_charge_concept(S_dev, S_test, charge_dev, charge_test,
                                               metrics_dev, metrics_test, ccfg, controls_cfg, evr)
            curve = np.full(S_dev.shape[1], np.nan)
            for r in rows:
                curve[r["pc"]] = r["dev_charge_spearman"]
            concept_curves[cname] = curve
        write_csv(out_dir / f"pca_component_rankings_{cname}.csv", rows)
        concept_best[cname] = rows[0]
        for r in rows[:top_k]:
            selected.append((cname, int(r["pc"])))
        print(f"[pca] {cname}: best PC{rows[0]['pc']} "
              f"dev={rows[0].get('dev_auroc', rows[0].get('dev_charge_spearman')):.3f}")

    # dedupe selected (keep first concept association)
    seen: set = set()
    selected_unique: List[Tuple[str, int]] = []
    for cname, j in selected:
        if j not in seen:
            seen.add(j)
            selected_unique.append((cname, j))

    # --- confounds on test ---
    conf_rows = confound_rows(S_test, metrics_test, selected_unique,
                              cfg["confounds"]["variables"],
                              float(cfg["confounds"]["spearman_flag_threshold"]))
    write_csv(out_dir / "pca_confounds.csv", conf_rows)

    # --- reconstruction R² on recon_val ---
    recon_rows = reconstruction_r2(model, model.normalize(acts_recon),
                                   cfg["pca"]["reconstruction_m_values"])
    write_csv(out_dir / "pca_reconstruction_r2.csv", [dict(r) for r in recon_rows])

    # --- SAE cross-check (same test events) ---
    sae_ref: Dict[int, Dict[str, float]] = {}
    if not args.no_sae_crosscheck:
        try:
            sae_ref = sae_crosscheck(cfg, device, acts_test, metrics_test, charge_test)
            print(f"[pca] SAE cross-check latents: {list(sae_ref.keys())}")
        except Exception as exc:  # noqa: BLE001 - cross-check is best-effort
            print(f"[pca] SAE cross-check skipped: {exc}")

    # --- PCA vs SAE summary ---
    summary_rows: List[Dict[str, Any]] = []
    for cname, ccfg in cfg["concepts"].items():
        best = concept_best[cname]
        j = best["pc"]
        conf = next((c for c in conf_rows if c["axis"] == f"PC{j}" and c["selected_for"] == cname), {})
        pca_row = {
            "concept": cname, "method": "PCA", "layer": f"L{layer-1}", "axis_id": f"PC{j}",
            "variance_or_density": round(float(best["explained_var_ratio"]), 5),
            "test_auroc": round(float(best.get("test_auroc", best.get("test_highlow_auroc", float("nan")))), 4),
            "matched_ctrl_auroc": round(float(best.get("test_min_control_auroc", float("nan"))), 4),
            "top1_enrichment": round(float(best.get("test_top1_enrichment", float("nan"))), 3),
            "charge_spearman": round(float(best.get("test_charge_spearman_signed", float("nan"))), 4),
            "n_confounds_gt_0p3": conf.get("n_vars_abs_gt_thresh", ""),
            "max_confound_corr": round(float(conf.get("max_abs_corr", float("nan"))), 3),
            "causal_delta_deg": "",  # filled by the PCA component removal driver
            "verdict": "",
        }
        summary_rows.append(pca_row)
        ref = ccfg.get("sae_reference", {})
        lat = ref.get("latent")
        sref = sae_ref.get(int(lat), {}) if lat is not None else {}
        summary_rows.append({
            "concept": cname, "method": "SAE", "layer": f"L{layer-1}",
            "axis_id": f"latent {lat}",
            "variance_or_density": round(float(sref.get("firing_rate", float("nan"))), 4),
            "test_auroc": round(float(sref.get("test_auroc", ref.get("test_auroc", float("nan")))), 4),
            "matched_ctrl_auroc": round(float(sref.get("matched_ctrl_auroc",
                                          ref.get("matched_ctrl_auroc", float("nan")))), 4),
            "top1_enrichment": round(float(sref.get("test_top1_enrichment", float("nan"))), 3),
            "charge_spearman": round(float(sref.get("test_charge_spearman",
                                      ref.get("charge_mono", float("nan")))), 4),
            "n_confounds_gt_0p3": "", "max_confound_corr": "",
            "causal_delta_deg": ref.get("causal_delta_deg", ""),
            "verdict": "",
        })
    write_csv(out_dir / "pca_vs_sae_summary.csv", summary_rows)

    # --- selected components for the removal test ---
    selected_json = {
        "layer": layer,
        "pca_model": str((out_dir / "pca_model_layer8.npz").resolve()),
        "selected": [{"concept": c, "pc": j} for c, j in selected_unique],
        "concept_best": {c: int(concept_best[c]["pc"]) for c in cfg["concepts"]},
        "sae_reference_latents": {c: cfg["concepts"][c].get("sae_reference", {}).get("latent")
                                  for c in cfg["concepts"]},
    }
    (out_dir / "selected_components.json").write_text(json.dumps(selected_json, indent=2))

    # --- figures ---
    if not args.no_plots and cfg.get("plots", {}).get("enabled", True):
        plot_scree(model, fig_dir)
        plot_concept_aurocs(concept_curves, fig_dir)
        plot_confound_heatmap(conf_rows, cfg["confounds"]["variables"], fig_dir)
        plot_reconstruction([dict(r) for r in recon_rows], k_sae, fig_dir)

    meta = {
        "config": cfg, "layer": layer, "norm_source": norm_source,
        "n_train": model.n_train, "n_dev": int(S_dev.shape[0]), "n_test": int(S_test.shape[0]),
        "selected_components": selected_json["selected"],
        "outputs": [
            "pca_model_layer8.npz", "pca_scores_concept_{dev,test}_layer8.npz",
            "pca_component_rankings_{clean_readout,auxiliary,charge}.csv",
            "pca_confounds.csv", "pca_reconstruction_r2.csv", "pca_vs_sae_summary.csv",
            "selected_components.json", "figures/",
        ],
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    print("[pca] baseline complete.")
    print(json.dumps({c: {"best_pc": concept_best[c]["pc"]} for c in cfg["concepts"]}, indent=2))


if __name__ == "__main__":
    main()
