#!/usr/bin/env python
"""functionally trained SAE robustness sweep + anchored-loss variant.

Answers two exposed flanks of the one-shot functionally_trained SAE: (i) it is worse on its own
objective than the activation SAE and off-manifold -- a referee could blame a
badly-conditioned run; (ii) its training deviations were forced fixes, not
swept choices. This small PRE-REGISTERED sweep varies the TRAINING REGIME
(LR, k, expansion) and adds an ANCHORED variant (L = L_out + alpha*L_mse) to
trace concept isolability vs. the reconstruction share of the objective. The
concept-facing architecture (exp=4, k=16) is inherited from the canonical
activation SAE BY DESIGN, so the objective is the only thing that differs
between the two dictionaries (objective-isolation argument).

Robustness study only: training on sae_train, all selection/characterization on
sae_reconstruction_val, concept-stability readout on concept_dev. concept_test /
causal_test are NOT used (no held-out or causal claims here). functionally_trained latent indices
are dictionary-local.

Modes: --run-id N (train+characterize+readout one grid point; array) and
--mode aggregation (combine run rows -> sweep_summary.csv).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.functionally_trained_dictionaries.train_dictionary import (
    head_from_cls, set_seed, train_functionally_preserving_dictionary, verify_patch_path_identity,
)
from experiments.functionally_trained_dictionaries.validate_readouts import f_aux_landscape_counts, isolation_cfg
from experiments.atlas.replicate_readouts_across_dictionaries import concept_specs
from experiments.atlas.validate_readouts import encode_sae, rank_latents, resolve_device
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.concept_validation.reports import write_csv, write_json
from nu_foundation_model_sae.data import normalize_from_train
from nu_foundation_model_sae.fidelity import angular_error_deg, build_directional_head
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.sae import TopKSparseAutoencoder

# Reference numbers for the R2 seed-check.
REF_FIDELITY_DEG = 1.276
REF_CLEAN_MONO = 110
REF_AUX_MONO = 105


def resolve_runs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Pre-registered grid (functionally_preserving_variant-reconstruction_anchored_variant_a). base_lr is the  value.
    capacity_confounded flags the k/exp runs (concept readout reported but not
    used for the regime-robust statement)."""
    base_lr = float(cfg["training"]["lr"])
    return [
        {"id": "functionally_preserving_variant", "label": "lr_0.3x", "lr": 0.3 * base_lr, "k": 16, "expansion": 4.0, "alpha_mse": 0.0, "seed": 1, "capacity_confounded": False, "anchored": False},
        {"id": "R2", "label": "lr_1x_seed2", "lr": base_lr, "k": 16, "expansion": 4.0, "alpha_mse": 0.0, "seed": 2, "capacity_confounded": False, "anchored": False},
        {"id": "R3", "label": "lr_3x", "lr": 3.0 * base_lr, "k": 16, "expansion": 4.0, "alpha_mse": 0.0, "seed": 1, "capacity_confounded": False, "anchored": False},
        {"id": "R4", "label": "k8", "lr": base_lr, "k": 8, "expansion": 4.0, "alpha_mse": 0.0, "seed": 1, "capacity_confounded": True, "anchored": False},
        {"id": "R5", "label": "k32", "lr": base_lr, "k": 32, "expansion": 4.0, "alpha_mse": 0.0, "seed": 1, "capacity_confounded": True, "anchored": False},
        {"id": "R6", "label": "exp8_k16", "lr": base_lr, "k": 16, "expansion": 8.0, "alpha_mse": 0.0, "seed": 1, "capacity_confounded": True, "anchored": False},
        {"id": "R7", "label": "anchor_a0.01", "lr": base_lr, "k": 16, "expansion": 4.0, "alpha_mse": 0.01, "seed": 1, "capacity_confounded": False, "anchored": True},
        {"id": "R8", "label": "anchor_a0.1", "lr": base_lr, "k": 16, "expansion": 4.0, "alpha_mse": 0.1, "seed": 1, "capacity_confounded": False, "anchored": True},
        {"id": "reconstruction_anchored_variant_a", "label": "anchor_a1.0", "lr": base_lr, "k": 16, "expansion": 4.0, "alpha_mse": 1.0, "seed": 1, "capacity_confounded": False, "anchored": True},
    ]


# ---------------------------------------------------------------------------
# Characterization on sae_reconstruction_val (head-direct == hook path, since
# the SAE is at the LAST layer: head_from_cls(head, x_hat) equals the patched
# prediction, so no backbone pass is needed and the numbers match the corresponding analysis).
# ---------------------------------------------------------------------------

@torch.no_grad()
def characterize_on_val(sae, head_model, val_raw, val_pred_clean, mu, sigma, device, batch_size) -> dict[str, float]:
    fids: list[np.ndarray] = []
    x_hat_all: list[torch.Tensor] = []
    z_all: list[torch.Tensor] = []
    for s in range(0, val_raw.shape[0], batch_size):
        xb = val_raw[s:s + batch_size]
        x_norm = (xb - mu) / sigma
        pre = sae.encode_pre_topk(x_norm)
        z = sae._select(pre)
        x_hat = sae.decoder(z) + sae.pre_bias
        x_hat_raw = x_hat * sigma + mu
        pred = head_from_cls(head_model, x_hat_raw)
        fids.append(angular_error_deg(pred, val_pred_clean[s:s + batch_size]).cpu().numpy())
        x_hat_all.append(x_hat_raw.cpu())
        z_all.append((z > 0).cpu())
    fid = np.concatenate(fids)
    x_hat_raw = torch.cat(x_hat_all).to(torch.float64)
    x = val_raw.cpu().to(torch.float64)
    resid = ((x - x_hat_raw) ** 2).sum()
    total = ((x - x.mean(dim=0, keepdim=True)) ** 2).sum()
    r2_raw = float(1.0 - resid / total.clamp_min(1e-12))
    cos = torch.nn.functional.cosine_similarity(x_hat_raw, x, dim=1)
    firing = torch.cat(z_all).float().mean(dim=0).numpy()
    l0 = torch.cat(z_all).float().sum(dim=1).mean().item()
    return {
        "fid_deg_mean": float(np.mean(fid)), "fid_deg_median": float(np.median(fid)),
        "r2_raw": r2_raw, "recon_cos_mean": float(cos.mean()), "recon_cos_p05": float(torch.quantile(cos, 0.05)),
        "dead_latents": int(np.sum(firing == 0.0)), "effective_alive_latents": int(np.sum(firing > 0.0)),
        "avg_l0": float(l0),
    }


# ---------------------------------------------------------------------------
# Concept-stability readout on concept_dev (descriptive; identical code path to
# the  probe: rank_latents + concept_specs clean + landscape).
# ---------------------------------------------------------------------------

def concept_readout(sae, mu, sigma, dev_acts, metrics_dev, device, batch_size) -> dict[str, Any]:
    z_dev = encode_sae(sae, dev_acts, mu, sigma, device, batch_size)
    specs = concept_specs()["clean"]
    pos_cuts, neg_cuts = specs["positive_class"]["cuts"], specs["negative_class"]["cuts"]
    ctrl_specs = {"n_pulses": ["n_pulses"], "total_charge": ["total_charge"], "zenith": ["zenith"],
                  "n_non_aux": ["n_non_aux"], "size_charge": ["n_pulses", "total_charge"],
                  "size_charge_zenith": ["n_pulses", "total_charge", "zenith"]}
    cfg = isolation_cfg("clean_sweep", pos_cuts, neg_cuts, "clean", "auxiliary_dominated", ctrl_specs)
    rows, _controls = rank_latents(z_dev, metrics_dev, cfg)
    best = max(rows, key=lambda r: (r["auroc"] if np.isfinite(r["auroc"]) else -1))
    clean_mono, aux_mono, _ams = f_aux_landscape_counts(z_dev, metrics_dev)
    return {
        "best_clean_latent": int(best["latent"]), "best_clean_auroc": float(best["auroc"]),
        "best_clean_min_ctrl_auroc": float(best["min_control_auroc"]),
        "best_clean_survives": bool(best["survives_controls"]),
        "clean_monotonic": int(clean_mono), "aux_monotonic": int(aux_mono),
    }


# ---------------------------------------------------------------------------
# One run
# ---------------------------------------------------------------------------

def run_one(cfg: dict[str, Any], spec: dict[str, Any], out_dir: Path, device) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = int(spec["seed"])
    set_seed(seed)
    tr = cfg["training"]
    sae_cfg = cfg["sae"]
    layer = int(sae_cfg.get("layer", 8))
    bs_collect = int(cfg["activations"]["data_batch_size"])
    data_dir = Path(cfg["paths"]["data_dir"])
    cache_root = Path(cfg["paths"]["cache_root"])

    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head is None:
        raise SystemExit("No directional head found.")
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head.parameters():
        p.requires_grad = False
    backbone.eval(); head.eval()

    identity = verify_patch_path_identity(backbone, head, data_dir, bs_collect, device)
    if identity["max_abs_diff_full_vs_shortcut"] > 1e-4 or identity["max_abs_diff_full_vs_identity_hook"] > 1e-4:
        raise SystemExit(f"[{spec['id']}] Sanity 1 (patch-path identity) FAILED: {identity}")

    train_acts, *_ = collect_or_load_split(model=backbone, data_dir=data_dir, split_name="sae_train", layers=[layer],
                                           batch_size=bs_collect, device=device, output_root=cache_root, use_cache=True, random_seed=seed)
    val_acts, *_ = collect_or_load_split(model=backbone, data_dir=data_dir, split_name="sae_reconstruction_val", layers=[layer],
                                         batch_size=bs_collect, device=device, output_root=cache_root, use_cache=True, random_seed=seed)
    train_raw = train_acts[layer].to(device)
    val_raw = val_acts[layer].to(device)
    _tn, _vn, mu, sigma = normalize_from_train(train_raw.cpu(), val_raw.cpu())
    mu, sigma = mu.to(device), sigma.to(device)
    with torch.no_grad():
        train_pred_clean = head_from_cls(head, train_raw)
        val_pred_clean = head_from_cls(head, val_raw)

    input_dim = train_raw.shape[-1]
    hidden = int(round(input_dim * float(spec["expansion"])))
    sae = TopKSparseAutoencoder(
        input_dim=input_dim, hidden_dim=hidden, k=int(spec["k"]),
        aux_k=int(sae_cfg["aux_k"]), aux_coef=float(sae_cfg["aux_coef"]),
        dead_steps_threshold=int(sae_cfg["dead_steps_threshold"]),
        batch_topk=(sae_cfg.get("sae_mode", "topk") == "batchtopk"),
        encoder_init_decoder=bool(sae_cfg.get("encoder_init_decoder", True)),
    ).to(device)
    print(f"[{spec['id']}/{spec['label']}] hidden={hidden} k={spec['k']} lr={spec['lr']:g} alpha_mse={spec['alpha_mse']:g} seed={seed}")

    history = train_functionally_preserving_dictionary(
        sae=sae, head_model=head, train_raw=train_raw, train_pred_clean=train_pred_clean,
        val_raw=val_raw, val_pred_clean=val_pred_clean, mu=mu, sigma=sigma,
        epochs=int(tr["epochs"]), batch_size=int(tr["sae_batch_size"]), lr=float(spec["lr"]),
        weight_decay=float(tr.get("weight_decay", 0.0)), device=device, adam_beta1=float(tr.get("adam_beta1", 0.0)),
        early_stop_patience=int(tr.get("early_stop_patience", 40)), log_interval=int(tr.get("log_interval", 10)),
        grad_clip_norm=float(tr.get("grad_clip_norm", 0.0)), alpha_mse=float(spec["alpha_mse"]),
    )

    # Training-stability flags: divergence / scale drift from the r2 diagnostic.
    r2diag = history.get("train_r2_norm", [0.0])
    diverged = bool(min(r2diag) < -50.0)
    scale_drift = bool(r2diag[-1] < -1.0)

    ckpt = out_dir / f"sae_layer{layer}_seed{seed}_exp{spec['expansion']:g}_k{spec['k']}_a{spec['alpha_mse']:g}_functionally_trained.pt"
    torch.save({"model_state_dict": sae.state_dict(), "layer": layer, "seed": seed,
                "expansion": float(spec["expansion"]), "hidden_dim": hidden, "k": int(spec["k"]),
                "lr": float(spec["lr"]), "mu": mu.cpu(), "sigma": sigma.cpu(),
                "row": {"aux_k": int(sae_cfg["aux_k"]), "aux_coef": float(sae_cfg["aux_coef"]),
                        "dead_steps_threshold": int(sae_cfg["dead_steps_threshold"]),
                        "sae_mode": sae_cfg.get("sae_mode", "topk"),
                        "encoder_init_decoder": bool(sae_cfg.get("encoder_init_decoder", True)),
                        "objective": "functionally_trained_output_fidelity_1mcos" + ("+anchored_mse" if spec["anchored"] else ""),
                        "alpha_mse": float(spec["alpha_mse"]), "beta_ds": 0.0}}, ckpt)
    write_json(out_dir / "training_history.json", history)

    char = characterize_on_val(sae, head, val_raw, val_pred_clean, mu, sigma, device, int(tr["sae_batch_size"]))

    dev_acts, _dd, _dc, _dl, metrics_dev, _dm = collect_or_load_split(
        model=backbone, data_dir=data_dir, split_name="concept_dev", layers=[layer],
        batch_size=bs_collect, device=device, output_root=cache_root, use_cache=True, random_seed=seed)
    readout = concept_readout(sae, mu, sigma, dev_acts[layer].float(), metrics_dev, device, int(tr["sae_batch_size"]))

    row = {"run_id": spec["id"], "label": spec["label"], "lr": float(spec["lr"]), "k": int(spec["k"]),
           "expansion": float(spec["expansion"]), "alpha_mse": float(spec["alpha_mse"]), "seed": seed,
           "anchored": spec["anchored"], "capacity_confounded": spec["capacity_confounded"],
           "best_val_l_out": float(history["best_val_l_out"][0]), "final_epoch": len(history["train_l_out"]) - 1,
           "diverged": diverged, "scale_drift": scale_drift, "checkpoint": str(ckpt), **char, **readout}
    write_json(out_dir / "summary_row.json", row)
    print(json.dumps({k: row[k] for k in ("run_id", "fid_deg_mean", "r2_raw", "recon_cos_mean",
                                          "best_clean_auroc", "best_clean_min_ctrl_auroc",
                                          "clean_monotonic", "aux_monotonic")}, indent=2))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["run", "aggregation"], default="run")
    ap.add_argument("--run-id", type=int, default=None, help="0-based index into the pre-registered grid.")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.device is not None:
        cfg["device"] = args.device
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    runs = resolve_runs(cfg)

    if args.mode == "aggregation":
        rows = []
        for spec in runs:
            p = out_root / f"run_{spec['id']}" / "summary_row.json"
            if p.exists():
                rows.append(json.loads(p.read_text()))
            else:
                print(f"WARN missing {p}")
        rows.sort(key=lambda r: r["run_id"])
        write_csv(out_root / "sweep_summary.csv", rows)
        # R2 seed-check sanity + pre-registered stability statement + reconstruction_anchored_variant_b recommendation.
        r2 = next((r for r in rows if r["run_id"] == "R2"), None)
        checks = {}
        if r2 is not None:
            checks["R2_seed_check"] = {
                "fid_deg_mean": r2["fid_deg_mean"], "ref": REF_FIDELITY_DEG,
                "fid_ok": bool(abs(r2["fid_deg_mean"] - REF_FIDELITY_DEG) <= 0.15),
                "clean_monotonic": r2["clean_monotonic"], "aux_monotonic": r2["aux_monotonic"],
                "landscape_ok": bool(abs(r2["clean_monotonic"] - REF_CLEAN_MONO) <= 0.20 * REF_CLEAN_MONO),
            }
        non_anchored = [r for r in rows if not r["anchored"]]
        regime_robust = bool(non_anchored) and all(
            r["best_clean_auroc"] < 0.70 and r["clean_monotonic"] < 0.60 * REF_CLEAN_MONO for r in non_anchored)
        anchored = sorted((r for r in rows if r["anchored"]), key=lambda r: r["alpha_mse"])
        analog_alpha = next((r["alpha_mse"] for r in anchored
                             if r["best_clean_auroc"] >= 0.80 and r["best_clean_survives"]), None)
        checks["regime_robust_functionally_preserving_variant_R6"] = regime_robust
        checks["anchor_analog_reappears_at_alpha"] = analog_alpha
        checks["recommend_reconstruction_anchored_variant_b"] = bool(analog_alpha is not None)
        write_json(out_root / "sweep_checks.json", checks)
        print(json.dumps(checks, indent=2))
        return

    if args.run_id is None or not (0 <= args.run_id < len(runs)):
        raise SystemExit(f"--run-id must be in [0,{len(runs)}) for mode=run")
    spec = runs[args.run_id]
    device = resolve_device(cfg.get("device", "auto"))
    run_one(cfg, spec, out_root / f"run_{spec['id']}", device)


if __name__ == "__main__":
    main()
