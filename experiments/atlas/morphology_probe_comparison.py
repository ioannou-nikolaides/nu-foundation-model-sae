#!/usr/bin/env python
"""Morphology contrast ("elongated vs compact", not track vs cascade) at several layers (Appendix B.4).

Association step (concept_dev) -> held-out validation (concept_test) -> conditional causal
test (causal_test), run at layer 8 (reference dictionary) and at layers 2/3 (per-layer
dictionaries), because morphology may be represented in earlier layers than the final one.

Classes come from the concept_dev thresholds (`thresholds.json`), using the scheme selected by
the layer comparison (strict or relaxed):
  strict   elongated=(|v|>=P80 AND L>=P80)         compact=(|v|<=P20 AND L<=P20)
  relaxed  elongated=(|v|>=P80 AND NOT L<=P20)      compact=(|v|<=P20 AND NOT L>=P80)
Only events passing the pre-cut are used (precut_pass_min: 0.5). Matched-control schemes match
on {n_pulses, total_charge, f_aux, q_aux, zenith, azimuth} and never on |v|, L, t_extent,
top5_charge_frac or z_rms, which define the concept.

Criteria (same as the other contrasts):
  association: dev AUROC >= 0.70 AND min matched-control AUROC >= 0.65 AND top-1% enrichment >= 3x
  causal:      0.05 deg floor AND z >= 2 sigma vs 20 matched controls (density-excluded pool)
Conditional causal test: if no candidate survives validation at a layer, write
`causal/skipped.json` so the omission is reported.

Cross-checks: class-conditional median Delta_psi (expect elongated < compact); linear-probe
baseline for L and |v| per layer; surviving candidates are compared with the error read-out
Delta_psi latent list (a "morphology" latent that is really an error- or density-associated
latent is reported as such).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from experiments.uncertainty_head.compare_error_readouts import causal_zero_latent
from experiments.atlas.validate_readouts import (
    auroc_from_scores, encode_sae, load_sae, resolve_device,
)
from experiments.direction_head.removal_writing_dose import density_exclusion_set
from nu_foundation_model_sae.concept_validation.cuts import mask_from_cuts
from nu_foundation_model_sae.concept_validation.geometry import (
    DetectorGeometry, batch_geometry_metrics,
)
from nu_foundation_model_sae.concept_validation.matching import matched_control_rows
from nu_foundation_model_sae.concept_validation.metrics import association_metrics, pearson_corr
from nu_foundation_model_sae.concept_validation.morphology import batch_morphology_metrics
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import ActivationCache, batch_auxiliary_metrics
from nu_foundation_model_sae.fidelity import (
    angular_error_deg, build_directional_head, collect_fidelity_set,
)
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.splits import effective_window_size, resolve_split

CONTROL_SCHEMES: Dict[str, List[str]] = {
    "size_charge": ["n_pulses", "total_charge"],
    "size_charge_aux": ["n_pulses", "total_charge", "f_aux", "q_aux"],
    "size_charge_aux_dir": ["n_pulses", "total_charge", "f_aux", "q_aux", "zenith", "azimuth"],
}
NEVER_MATCH = {"linefit_speed", "linearity", "t_extent", "top5_charge_frac", "z_rms"}


# ---------------------------------------------------------------------------
# Collection: fidelity set + Delta_psi + features + per-layer SAE codes
# ---------------------------------------------------------------------------

def _fill_direction_metrics(metrics: Dict[str, np.ndarray], fid_truths: torch.Tensor) -> None:
    t = fid_truths.cpu().numpy().astype(np.float64)
    cos_z = np.clip(t[:, 2], -1.0, 1.0)
    metrics["zenith"] = np.arccos(cos_z).astype(np.float32)
    metrics["azimuth"] = (np.arctan2(t[:, 1], t[:, 0]) % (2 * np.pi)).astype(np.float32)
    metrics["cos_zenith"] = cos_z.astype(np.float32)
    metrics["abs_cos_zenith"] = np.abs(cos_z).astype(np.float32)


def compute_features(fid_x: torch.Tensor, fid_l: torch.Tensor, fid_truths: torch.Tensor,
                     geo: DetectorGeometry, min_doms: int, min_strings: int,
                     batch_size: int) -> Dict[str, np.ndarray]:
    x = fid_x.numpy(); lengths = fid_l.numpy()
    parts: Dict[str, list] = {}
    for s in range(0, x.shape[0], batch_size):
        xb, lb = x[s:s + batch_size], lengths[s:s + batch_size]
        bm = batch_auxiliary_metrics(xb, lb, y=None)  # zenith/azimuth NaN here...
        bm.update(batch_geometry_metrics(xb, lb, geo))
        bm.update(batch_morphology_metrics(xb, lb, geo, min_doms, min_strings))
        for key, value in bm.items():
            parts.setdefault(key, []).append(value)
    metrics = {key: np.concatenate(value) for key, value in parts.items()}
    _fill_direction_metrics(metrics, fid_truths)  # filled exactly from the truth
    metrics["precut_pass"] = metrics["precut_pass"].astype(np.float32)
    return metrics


@torch.no_grad()
def collect_multi_cls(backbone, fid_x: torch.Tensor, fid_l: torch.Tensor,
                      layers: Sequence[int], device, batch_size: int) -> Dict[int, torch.Tensor]:
    """One backbone pass; return CLS residual for each requested layer."""
    outs: Dict[int, list] = {l: [] for l in layers}
    for s in range(0, fid_x.shape[0], batch_size):
        xb = fid_x[s:s + batch_size].to(device)
        lb = fid_l[s:s + batch_size].to(device)
        with ActivationCache(backbone) as cache:
            _ = backbone((xb, lb))
            stack = cache.residual_stack(token_idx=0).cpu()  # (n_layers+1, B, D)
        for l in layers:
            outs[l].append(stack[l])
    return {l: torch.cat(v).float() for l, v in outs.items()}


def collect_split(cfg, backbone, head, saes, layers, geo, split, batch_size, device,
                  min_doms, min_strings) -> Dict[str, Any]:
    start, end = resolve_split(split)
    n_events = effective_window_size(start, end, batch_size)
    print(f"[collect] {split} [{start},{end}) ~{n_events} events")
    fid_x, fid_l, fid_truths, fid_base = collect_fidelity_set(
        head, Path(cfg["paths"]["data_dir"]), n_events, batch_size, device, start=start, end=end)
    delta_psi = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()
    metrics = compute_features(fid_x, fid_l, fid_truths, geo, min_doms, min_strings, batch_size)
    metrics["delta_psi"] = delta_psi.astype(np.float32)
    cls = collect_multi_cls(backbone, fid_x, fid_l, layers, device, batch_size)
    z = {l: encode_sae(saes[l][0], cls[l], saes[l][1], saes[l][2], device, batch_size) for l in layers}
    return {"fid_x": fid_x, "fid_l": fid_l, "fid_truths": fid_truths, "fid_base": fid_base,
            "delta_psi": delta_psi, "metrics": metrics, "z": z,
            "cls_raw": {l: cls[l].numpy() for l in layers}, "n_events": int(fid_x.shape[0])}


# ---------------------------------------------------------------------------
# Class cuts from frozen thresholds
# ---------------------------------------------------------------------------

def class_cuts(thr: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    v_hi, v_lo = thr["linefit_speed_p_high"], thr["linefit_speed_p_low"]
    L_hi, L_lo = thr["linearity_p_high"], thr["linearity_p_low"]
    scheme = thr.get("class_scheme", "relaxed")
    base = {"precut_pass_min": 0.5}
    if scheme == "strict":
        elong = {**base, "linefit_speed_min": v_hi, "linearity_min": L_hi}
        compact = {**base, "linefit_speed_max": v_lo, "linearity_max": L_lo}
    else:  # relaxed: primary extreme AND secondary not in opposite quintile
        elong = {**base, "linefit_speed_min": v_hi, "linearity_min": L_lo}
        compact = {**base, "linefit_speed_max": v_lo, "linearity_max": L_hi}
    return {"elongated": elong, "compact": compact, "scheme": scheme}


# ---------------------------------------------------------------------------
# Isolation
# ---------------------------------------------------------------------------

def isolate(z: np.ndarray, metrics: Dict[str, np.ndarray], pos: np.ndarray, neg: np.ndarray,
            schemes: Dict[str, List[str]], bins: int, min_per: int, seed: int,
            thr: Dict[str, float], top_k: int) -> List[Dict[str, Any]]:
    binary = pos | neg
    labels = pos[binary]
    rows: List[Dict[str, Any]] = []
    for j in range(z.shape[1]):
        s = z[:, j]
        a = association_metrics(s, pos, neg)
        rows.append({"latent": j, "auroc": float(a["auroc"]), "delta": float(a["delta"]),
                     "firing_rate": float(a["firing_rate"]),
                     "top1_enrichment": float(a.get("top1_enrichment", float("nan"))),
                     "top5_enrichment": float(a.get("top5_enrichment", float("nan")))})
    rows.sort(key=lambda r: (-(r["auroc"] if np.isfinite(r["auroc"]) else -1), -abs(r["delta"])))
    for r in rows[:top_k]:
        ctrl = matched_control_rows(z[:, r["latent"]], pos, neg, metrics, schemes, bins,
                                    min_per, seed, thr["min_control_auroc"])
        finite = [c["auroc"] for c in ctrl if np.isfinite(c["auroc"])]
        r["min_control_auroc"] = float(min(finite)) if finite else float("nan")
        r["n_control_schemes"] = len(finite)
        r["survives"] = bool(np.isfinite(r["auroc"]) and r["auroc"] >= thr["min_raw_auroc"]
                             and r["top1_enrichment"] >= thr["min_top1_enrichment"]
                             and np.isfinite(r["min_control_auroc"])
                             and r["min_control_auroc"] >= thr["min_control_auroc"])
        r["control_rows"] = ctrl
    return rows


# ---------------------------------------------------------------------------
# Linear-probe baseline (per layer, continuous L and |v|)
# ---------------------------------------------------------------------------

def probe_ceiling(cls_dev: np.ndarray, cls_test: np.ndarray, metrics_dev, metrics_test,
                  pass_dev: np.ndarray, pass_test: np.ndarray) -> Dict[str, float]:
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    out: Dict[str, float] = {}
    scaler = StandardScaler().fit(cls_dev[pass_dev])
    Xd, Xt = scaler.transform(cls_dev[pass_dev]), scaler.transform(cls_test[pass_test])
    for var in ("linearity", "linefit_speed"):
        yd, yt = metrics_dev[var][pass_dev], metrics_test[var][pass_test]
        m = np.isfinite(yd)
        clf = Ridge(alpha=1.0).fit(Xd[m], yd[m])
        mt = np.isfinite(yt)
        pred = clf.predict(Xt[mt])
        ss_res = float(np.sum((yt[mt] - pred) ** 2))
        ss_tot = float(np.sum((yt[mt] - yt[mt].mean()) ** 2))
        out[f"{var}_probe_test_r2"] = 1.0 - ss_res / max(ss_tot, 1e-12)
    return out


# ---------------------------------------------------------------------------
# Main per-layer pipeline
# ---------------------------------------------------------------------------

def run_layer(layer: int, saes, dev, test, causal, cuts: Dict[str, Any], cfg, seed: int,
              thr: Dict[str, float], watchlist: set, device, batch_size: int,
              out_dir: Path, backbone, head) -> Dict[str, Any]:
    ldir = out_dir / f"layer_{layer}"; ldir.mkdir(parents=True, exist_ok=True)
    (ldir / "causal").mkdir(exist_ok=True)
    bins = int(cfg.get("controls", {}).get("quantile_bins", 8))
    min_per = int(cfg.get("controls", {}).get("min_per_class_per_bin", 5))
    top_k = int(cfg.get("ranking", {}).get("top_latents", 30))

    pos_dev = mask_from_cuts(dev["metrics"], cuts["elongated"])
    neg_dev = mask_from_cuts(dev["metrics"], cuts["compact"])
    rows = isolate(dev["z"][layer], dev["metrics"], pos_dev, neg_dev, CONTROL_SCHEMES,
                   bins, min_per, seed, thr, top_k)
    iso_rows = [{k: v for k, v in r.items() if k != "control_rows"} for r in rows]
    write_csv(ldir / "isolation.csv", iso_rows)
    write_csv(ldir / "controls_dev.csv",
              [{"latent": r["latent"], **c} for r in rows[:top_k] for c in r.get("control_rows", [])])
    survivors = [r for r in rows[:top_k] if r.get("survives")]

    # Held-out validation on concept_test for association survivors.
    pos_test = mask_from_cuts(test["metrics"], cuts["elongated"])
    neg_test = mask_from_cuts(test["metrics"], cuts["compact"])
    val_rows = []
    validated = []
    for r in survivors:
        lat = r["latent"]
        s = test["z"][layer][:, lat]
        a = association_metrics(s, pos_test, neg_test)
        ctrl = matched_control_rows(s, pos_test, neg_test, test["metrics"], CONTROL_SCHEMES,
                                    bins, min_per, seed, thr["min_control_auroc"])
        finite = [c["auroc"] for c in ctrl if np.isfinite(c["auroc"])]
        min_ctrl = float(min(finite)) if finite else float("nan")
        passes = bool(a["auroc"] >= thr["min_raw_auroc"] and a.get("top1_enrichment", 0) >= thr["min_top1_enrichment"]
                      and np.isfinite(min_ctrl) and min_ctrl >= thr["min_control_auroc"])
        dp_corr = pearson_corr(test["z"][layer][:, lat], test["metrics"]["delta_psi"])
        val_rows.append({"latent": lat, "test_auroc": float(a["auroc"]),
                         "test_top1_enrichment": float(a.get("top1_enrichment", float("nan"))),
                         "min_control_auroc": min_ctrl, "delta_psi_corr": dp_corr,
                         "in_error_watchlist": lat in watchlist, "validated": passes})
        if passes:
            validated.append(lat)
    write_csv(ldir / "validation.csv", val_rows)

    # Conditional causal test on causal_test.
    causal_summaries = []
    if validated:
        z_causal = causal["z"][layer]
        excluded = density_exclusion_set(
            z_causal, float(cfg.get("controls", {}).get("density_firing_rate_threshold", 0.30)),
            float(cfg.get("controls", {}).get("density_top_decile_frac", 0.90)))
        n_ctrl = int(cfg.get("causal", {}).get("n_controls", 20))
        for lat in validated:
            summ = causal_zero_latent(
                backbone, head, saes[layer][0], layer, saes[layer][1], saes[layer][2],
                causal["fid_x"], causal["fid_l"], causal["fid_truths"], causal["fid_base"],
                causal["metrics"], z_causal, lat, cuts["elongated"], cuts["compact"],
                "elongated", "compact", excluded, n_ctrl, device, batch_size,
                ldir / "causal" / f"latent_{lat}.csv")
            causal_summaries.append(summ)
        write_json(ldir / "causal" / "summary.json", {"latents": validated, "summaries": causal_summaries})
    else:
        write_json(ldir / "causal" / "skipped.json",
                   {"reason": "no candidate survived held-out validation at this layer",
                    "n_isolation_survivors": len(survivors)})

    return {"layer": layer, "n_isolation_survivors": len(survivors),
            "isolation_survivors": [r["latent"] for r in survivors],
            "validated": validated, "causal": causal_summaries,
            "n_pos_dev": int(pos_dev.sum()), "n_neg_dev": int(neg_dev.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--thresholds", type=Path, required=True, help="thresholds.json from the morphology layer comparison")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    thr_json = json.loads(Path(args.thresholds).read_text())
    device = resolve_device(args.device or cfg.get("device", "auto"))
    seed = int(cfg["activations"].get("random_seed", 123))
    batch_size = int(cfg["activations"].get("data_batch_size", 256))
    np.random.seed(seed); torch.manual_seed(seed)
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)

    if thr_json.get("track_a_decision") == "stop":
        write_json(out_dir / "track_a_stopped.json",
                   {"reason": "relaxed consensus still < min_class_events", "thresholds": thr_json})
        raise SystemExit("probe comparison stopped by the class-size check (reported); nothing to run.")

    verdict_thr = {
        "min_raw_auroc": float(cfg["isolation"]["min_raw_auroc"]),
        "min_control_auroc": float(cfg["isolation"]["min_control_auroc"]),
        "min_top1_enrichment": float(cfg["isolation"]["min_top1_enrichment"]),
    }
    watchlist = set(int(x) for x in cfg.get("error_watchlist", [640, 195, 973, 946]))
    min_doms = int(thr_json["precut"]["min_hit_doms"]); min_strings = int(thr_json["precut"]["min_hit_strings"])
    cuts = class_cuts(thr_json)

    # SAEs per layer: layer-8 reference dictionary + layer-2/3 per-layer dictionaries (paths from config).
    sae_paths: Dict[int, str] = {int(k): v for k, v in cfg["sae_by_layer"].items()}
    layers = sorted(sae_paths.keys())
    saes = {}
    for l in layers:
        sae, mu, sigma, ckpt = load_sae(Path(sae_paths[l]), device)
        ck_layer = int(ckpt.get("layer", l))
        if ck_layer != l:
            raise SystemExit(f"SAE for configured layer {l} reports layer {ck_layer} in checkpoint.")
        saes[l] = (sae, mu, sigma)
    geo = DetectorGeometry.from_config(cfg, Path(cfg["paths"]["sensor_geometry"]))
    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("probe comparison requires the fine-tuned directional head.")

    splits = {}
    for split in ("concept_dev", "concept_test", "causal_test"):
        np.random.seed(seed)
        splits[split] = collect_split(cfg, backbone, head, saes, layers, geo, split, batch_size, device,
                                       min_doms, min_strings)

    # Sanity check: class-conditional median Delta_psi on concept_dev (expect elongated < compact).
    md = splits["concept_dev"]["metrics"]
    pos = mask_from_cuts(md, cuts["elongated"]); neg = mask_from_cuts(md, cuts["compact"])
    med_e = float(np.median(md["delta_psi"][pos])); med_c = float(np.median(md["delta_psi"][neg]))
    primary = md["linefit_speed"] > thr_json["linefit_speed_p_high"]
    dropped = int((primary & ~pos & (md["precut_pass"] > 0.5)).sum())
    sanity = {"median_delta_psi_elongated": med_e, "median_delta_psi_compact": med_c,
              "expected_elongated_lt_compact": bool(med_e < med_c),
              "n_elongated": int(pos.sum()), "n_compact": int(neg.sum()),
              "primary_extreme_dropped_by_secondary": dropped, "class_scheme": cuts["scheme"]}
    write_json(out_dir / "class_sanity.json", sanity)

    layer_results = []
    probes = {}
    for l in layers:
        pass_dev = splits["concept_dev"]["metrics"]["precut_pass"] > 0.5
        pass_test = splits["concept_test"]["metrics"]["precut_pass"] > 0.5
        probes[l] = probe_ceiling(splits["concept_dev"]["cls_raw"][l], splits["concept_test"]["cls_raw"][l],
                                  splits["concept_dev"]["metrics"], splits["concept_test"]["metrics"],
                                  pass_dev, pass_test)
        layer_results.append(run_layer(l, saes, splits["concept_dev"], splits["concept_test"],
                                        splits["causal_test"], cuts, cfg, seed, verdict_thr,
                                        watchlist, device, batch_size, out_dir, backbone, head))
    write_json(out_dir / "verdicts.json",
               {"scheme": cuts["scheme"], "sanity": sanity, "probe_ceiling": probes,
                "layers": layer_results, "thresholds": thr_json, "verdict_criteria": verdict_thr})
    print(f"[probe comparison] done -> {out_dir}")


if __name__ == "__main__":
    main()
