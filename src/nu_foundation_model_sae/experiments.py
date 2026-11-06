"""Orchestrators for the three experiment kinds.

All three take a single nested ``cfg`` dict (loaded from YAML by the thin CLI
entry points) and dispatch into the package. Keeping orchestration out of the
scripts makes it trivial to drive the same code from a notebook, a test, or a
concurrent submission.

Config shape (see ``configs/*.yaml`` for examples):

    paths:
      checkpoint:  ${POLARBERT_CHECKPOINT}
      data_dir:    ${POLARBERT_DATA_DIR}
      output_dir:  ${NFM_ARTIFACT_ROOT}/reproduced/grid
      timestamp_subdir: true        # appends YYYYMMDD-HHMMSS
    activations:
      n_batches: 512
      data_batch_size: 256
      val_frac: 0.2
    sae:
      layers: [3, 4, 7, 8]
      k_values: [16, 24, 32]
      expansion_values: [2.0]
      lr_values: [3.0e-4]
      seeds: [0, 1, 2]
      sae_mode: batchtopk            # or "topk"
      aux_k: 512
      aux_coef: 0.03125              # 1/32
      dead_steps_threshold: 256
      encoder_init_decoder: true
    training:
      epochs: 150
      sae_batch_size: 512
      weight_decay: 0.0
      adam_beta1: 0.0
      log_interval: 0
    fidelity:
      enabled: true
      events: 2048
      batch_size: 256
    physics_targets: [direction_xyz, charge, n_hits]
    objective: { ... }               # see DEFAULT_OBJECTIVE
    save_models: true
    smoke:
      enabled: false
      samples: 256
      dim: 32
      activation_seed: 123
    device: auto
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime
from itertools import product
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch

from .cache import collect_or_load_split
from .data import (
    collect_cls_activations, normalize_from_train, split_train_val, synthetic_activations,
)
from .eval import evaluate_topk_sae
from .fidelity import build_directional_head, collect_fidelity_set, fidelity_metrics
from .io import load_polarbert_model, set_seed
from .splits import effective_window_size, resolve_split
from .objective import (
    DEFAULT_OBJECTIVE, annotate_objective_fields, choose_best_row, write_rows_csv,
)
from .physics import (
    physics_correlation_summary, print_target_summary, residual_layer_label,
)
from .sae import TopKSparseAutoencoder
from .train import train_topk_sae


# --------------------------------------------------------------------- helpers


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def resolve_output_dir(cfg_paths: Dict[str, Any]) -> Path:
    out = Path(cfg_paths["output_dir"])
    if cfg_paths.get("timestamp_subdir", False):
        out = out / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    return out


def _save_sae(out_dir: Path, layer: int, seed: int, expansion: float, k: int, lr: float,
              model: TopKSparseAutoencoder, hidden_dim: int,
              mu: torch.Tensor, sigma: torch.Tensor, row: Dict[str, Any]) -> None:
    pt = out_dir / f"sae_layer{layer}_seed{seed}_exp{expansion:g}_k{k}_lr{lr:g}.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "layer": layer, "seed": seed, "expansion": expansion,
        "hidden_dim": hidden_dim, "k": k, "lr": lr,
        "mu": mu, "sigma": sigma, "row": row,
    }, pt)


# --------------------------------------------------------------- run_grid


def run_grid(cfg: Dict[str, Any]) -> Path:
    """Production grid search over layers x k x expansion x lr x seeds."""
    device = resolve_device(cfg.get("device", "auto"))
    print(f"Device: {device}")

    paths = cfg["paths"]
    out_dir = resolve_output_dir(paths)
    sae_cfg = cfg["sae"]
    train_cfg = cfg["training"]
    fid_cfg = cfg.get("fidelity", {"enabled": False})
    obj_cfg = {**DEFAULT_OBJECTIVE, **cfg.get("objective", {})}
    targets = cfg.get("physics_targets", ["direction_xyz", "charge", "n_hits"])
    smoke = cfg.get("smoke", {}).get("enabled", False)

    act_cfg = cfg["activations"]
    batch_size = act_cfg["data_batch_size"]
    train_split = act_cfg.get("train_split")
    val_split = act_cfg.get("val_split")
    disjoint = bool(train_split and val_split) and not smoke
    use_cache = bool(act_cfg.get("use_cache", True))
    cache_root = Path(paths.get("cache_root", os.environ.get("NFM_ARTIFACT_ROOT", str(out_dir))))
    data_dir = Path(paths["data_dir"]) if paths.get("data_dir") else None

    layers = list(sae_cfg["layers"])
    head_model = None
    fid_data: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
    backbone_cfg: Optional[Dict[str, Any]] = None
    # Disjoint-mode per-layer activations (populated below when ``disjoint``).
    train_acts_by_layer: Dict[int, torch.Tensor] = {}
    val_acts_by_layer: Dict[int, torch.Tensor] = {}
    val_dirs_all = val_ch_all = val_l_all = None
    split_meta: Dict[str, Any] = {}

    if smoke:
        s = cfg["smoke"]
        acts_by_layer, directions, charges, lengths = synthetic_activations(
            n_samples=s.get("samples", 256), input_dim=s.get("dim", 32),
            layers=layers, seed=s.get("activation_seed", 123),
        )
    else:
        # The "model" sub-tree of cfg is the PolarBERT backbone config that
        # gets passed into SimpleTransformerCls(config). We pass the full cfg
        # through; PolarBERT only reads the keys it cares about.
        backbone_cfg = cfg
        backbone = load_polarbert_model(
            checkpoint=Path(paths["checkpoint"]),
            config=backbone_cfg,
            device=device,
            checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
        )
        if disjoint:
            # Disjoint mode: SAE train and reconstruction-val are DISJOINT
            # event windows (no random split of a shared pool). Loaded from the
            # per-split activation cache when available.
            (train_acts_by_layer, directions, charges, lengths,
             _train_aux, train_meta) = collect_or_load_split(
                model=backbone, data_dir=data_dir, split_name=train_split,
                layers=layers, batch_size=batch_size, device=device,
                output_root=cache_root, use_cache=use_cache,
            )
            (val_acts_by_layer, val_dirs_all, val_ch_all, val_l_all,
             _val_aux, val_meta) = collect_or_load_split(
                model=backbone, data_dir=data_dir, split_name=val_split,
                layers=layers, batch_size=batch_size, device=device,
                output_root=cache_root, use_cache=use_cache,
            )
            acts_by_layer = train_acts_by_layer
            split_meta = {"train_split": train_meta, "val_split": val_meta}
        else:
            acts_by_layer, directions, charges, lengths = collect_cls_activations(
                model=backbone, data_dir=data_dir,
                n_batches=act_cfg["n_batches"],
                batch_size=batch_size,
                device=device, layers=layers,
            )
        if fid_cfg.get("enabled", False):
            head_model = build_directional_head(backbone, Path(paths["checkpoint"]), backbone_cfg, device)
            if head_model is not None:
                fid_start, fid_end = 0, None
                n_fid = fid_cfg["events"]
                if disjoint:
                    fid_split = fid_cfg.get("split", val_split)
                    fid_start, fid_end = resolve_split(fid_split)
                    n_fid = min(n_fid, effective_window_size(fid_start, fid_end, batch_size))
                    print(f"Fidelity set from split {fid_split!r} [{fid_start},{fid_end}) (n={n_fid})")
                print(f"Collecting {n_fid} held-out events for fidelity...")
                fx, fl, ftruth, fbase = collect_fidelity_set(
                    head_model=head_model, data_dir=data_dir,
                    n_events=n_fid, batch_size=batch_size, device=device,
                    start=fid_start, end=fid_end,
                )
                fid_data = (fx, fl, fbase)

    metadata = {
        "cfg": cfg, "device": str(device),
        "n_samples": int(next(iter(acts_by_layer.values())).shape[0]),
        "disjoint_splits": disjoint, "splits": split_meta,
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str))

    if not smoke:
        print_target_summary(directions, charges, lengths, targets)

    all_rows: List[Dict[str, Any]] = []
    seeds = list(sae_cfg["seeds"])
    expansions = list(sae_cfg["expansion_values"])
    lr_values = list(sae_cfg["lr_values"])
    k_values = list(sae_cfg["k_values"])

    for layer in layers:
        if disjoint:
            # Prespecified train/val windows; normalization is seed-independent.
            train_raw = train_acts_by_layer[layer]
            val_raw = val_acts_by_layer[layer]
            input_dim = train_raw.shape[-1]
            train_norm, val_norm, mu, sigma = normalize_from_train(train_raw, val_raw)
            print(f"\nLayer {layer} ({residual_layer_label(layer)}): "
                  f"train {tuple(train_raw.shape)} / val {tuple(val_raw.shape)} (disjoint splits)")
        else:
            raw_acts = acts_by_layer[layer]
            input_dim = raw_acts.shape[-1]
            print(f"\nLayer {layer} ({residual_layer_label(layer)}): activations {tuple(raw_acts.shape)}")

        for seed in seeds:
            set_seed(seed)
            if disjoint:
                # Data is prespecified by the windows; seed governs SAE init/optimization only.
                val_dirs, val_ch, val_l = val_dirs_all, val_ch_all, val_l_all
            else:
                (train_raw, val_raw, train_dirs, val_dirs,
                 train_ch, val_ch, train_l, val_l) = split_train_val(
                    raw_acts, directions, charges, lengths, cfg["activations"]["val_frac"], seed,
                )
                train_norm, val_norm, mu, sigma = normalize_from_train(train_raw, val_raw)

            for expansion in expansions:
                hidden_dim = int(round(input_dim * expansion))
                for lr in lr_values:
                    for k in k_values:
                        if k > hidden_dim:
                            print(f"Skipping layer={layer} seed={seed} expansion={expansion} k={k}: k > hidden_dim")
                            continue
                        print(f"\nRun layer={layer} seed={seed} expansion={expansion:g} hidden={hidden_dim} k={k} lr={lr:g}")

                        set_seed(seed)
                        sae = TopKSparseAutoencoder(
                            input_dim=input_dim, hidden_dim=hidden_dim, k=k,
                            aux_k=sae_cfg["aux_k"], aux_coef=sae_cfg["aux_coef"],
                            dead_steps_threshold=sae_cfg["dead_steps_threshold"],
                            batch_topk=(sae_cfg["sae_mode"] == "batchtopk"),
                            encoder_init_decoder=sae_cfg.get("encoder_init_decoder", True),
                        ).to(device)
                        history = train_topk_sae(
                            model=sae, train_norm=train_norm,
                            epochs=train_cfg["epochs"], batch_size=train_cfg["sae_batch_size"],
                            lr=lr, weight_decay=train_cfg["weight_decay"], device=device,
                            log_interval=train_cfg.get("log_interval", 0),
                            adam_beta1=train_cfg.get("adam_beta1", 0.0),
                        )
                        train_metrics = evaluate_topk_sae(sae, train_norm, train_raw, mu, sigma, device)
                        val_metrics = evaluate_topk_sae(sae, val_norm, val_raw, mu, sigma, device)
                        corr_metrics = physics_correlation_summary(
                            model=sae, val_norm=val_norm, val_dirs=val_dirs,
                            val_charges=val_ch, val_lengths=val_l, device=device, target_groups=targets,
                        )
                        fid_result = {
                            "fid_angle_sae": float("nan"), "fid_angle_mean": float("nan"),
                            "fid_recovered": float("nan"),
                        }
                        if head_model is not None and fid_data is not None and layer >= 1:
                            fx, fl, fbase = fid_data
                            fid_result = fidelity_metrics(
                                backbone=head_model.pretrained_model, head_model=head_model,
                                sae=sae, layer=layer, mu=mu, sigma=sigma,
                                fid_x=fx, fid_l=fl, fid_base=fbase, device=device,
                                batch_size=fid_cfg.get("batch_size", 256),
                            )

                        row: Dict[str, Any] = {
                            "layer": layer, "seed": seed, "expansion": expansion,
                            "input_dim": input_dim, "hidden_dim": hidden_dim, "k": k, "lr": lr,
                            "sae_mode": sae_cfg["sae_mode"], "epochs": train_cfg["epochs"],
                            "train_mse_norm": train_metrics.mse_norm, "train_r2_raw": train_metrics.r2_raw,
                            "val_mse_norm": val_metrics.mse_norm, "val_r2_norm": val_metrics.r2_norm,
                            "val_mse_raw": val_metrics.mse_raw, "val_r2_raw": val_metrics.r2_raw,
                            "avg_l0": val_metrics.avg_l0, "pre_topk_l0": val_metrics.pre_topk_l0,
                            "topk_saturated_frac": val_metrics.topk_saturated_frac,
                            "alive_frac": val_metrics.alive_frac, "dead_latents": val_metrics.dead_latents,
                            "alive_gt_1pct": val_metrics.alive_gt_1pct,
                            "activation_freq_mean": val_metrics.activation_freq_mean,
                            "activation_freq_median": val_metrics.activation_freq_median,
                            "activation_freq_entropy": val_metrics.activation_freq_entropy,
                            "effective_alive_latents": val_metrics.effective_alive_latents,
                            "frac_dense_gt_10pct": val_metrics.frac_dense_gt_10pct,
                            "frac_dense_gt_50pct": val_metrics.frac_dense_gt_50pct,
                            "decoder_cos_max_mean": val_metrics.decoder_cos_max_mean,
                            "decoder_cos_max_p95": val_metrics.decoder_cos_max_p95,
                            "frac_decoder_cos_gt_0p9": val_metrics.frac_decoder_cos_gt_0p9,
                            "l2_ratio": val_metrics.l2_ratio,
                            "final_train_epoch_mse": history["mse"][-1],
                            "final_aux_main_ratio": history.get("aux_main_ratio", [0.0])[-1],
                        }
                        row.update(corr_metrics)
                        row.update(fid_result)
                        annotate_objective_fields(row, obj_cfg)
                        all_rows.append(row)

                        fid_str = (
                            f"fid(sae/mean)={row['fid_angle_sae']:.2f}/{row['fid_angle_mean']:.2f}deg "
                            f"rec={row['fid_recovered']:.2f} | "
                            if math.isfinite(row["fid_angle_sae"]) else ""
                        )
                        print(
                            f"  val R2(raw)={row['val_r2_raw']:.4f} | "
                            f"R2(norm)={row['val_r2_norm']:.4f} | "
                            f"L0={row['avg_l0']:.1f}/{hidden_dim} | "
                            f"alive>1%={row['alive_gt_1pct']} | "
                            f"eff_alive={row['effective_alive_latents']:.1f} | "
                            f"dense>10%={row['frac_dense_gt_10pct']:.3f} | "
                            f"dec_cos_p95={row['decoder_cos_max_p95']:.3f} | "
                            f"corr_p95={row['corr_max_abs_p95']:.3f} | "
                            f"{fid_str}"
                            f"objective={'PASS' if row['objective_pass'] else row['objective_failed']}"
                        )
                        if cfg.get("save_models", False):
                            _save_sae(out_dir, layer, seed, expansion, k, lr, sae, hidden_dim, mu, sigma, row)
                        write_rows_csv(out_dir / "results.csv", all_rows)

    best = choose_best_row(all_rows)
    (out_dir / "best_run.json").write_text(json.dumps(best, indent=2, default=str))
    write_rows_csv(out_dir / "results.csv", all_rows)
    print("\nBest run under objective:")
    print(json.dumps(best, indent=2, default=str))
    print(f"\nWrote results to {out_dir}")
    return out_dir


# ----------------------------------------------------------- run_ablation


def run_ablation(cfg: Dict[str, Any]) -> Path:
    """2x2x2 factorial over (encoder_init, AuxK, BatchTopK) or AuxK hyperparameter selection (Table 2).

    Shares activation collection + fidelity set across configs. The matched-
    config defaults (layer 8, k=16, expansion 2, seed 1) are the setting at
    which the dead-latent fixes are compared.
    """
    device = resolve_device(cfg.get("device", "auto"))
    print(f"Device: {device}")
    paths = cfg["paths"]
    out_dir = resolve_output_dir(paths)

    matched = cfg["matched"]            # {layer, k, expansion, seed}
    train_cfg = cfg["training"]
    fid_cfg = cfg.get("fidelity", {"enabled": False})
    sae_cfg = cfg["sae"]                # aux_k, aux_coef, dead_steps_threshold; varied per config
    smoke = cfg.get("smoke", {}).get("enabled", False)

    act_cfg = cfg["activations"]
    batch_size = act_cfg["data_batch_size"]
    train_split = act_cfg.get("train_split")
    val_split = act_cfg.get("val_split")
    disjoint = bool(train_split and val_split) and not smoke
    use_cache = bool(act_cfg.get("use_cache", True))
    cache_root = Path(paths.get("cache_root", os.environ.get("NFM_ARTIFACT_ROOT", str(out_dir))))
    data_dir = Path(paths["data_dir"]) if paths.get("data_dir") else None
    the_layer = matched["layer"]

    if smoke:
        s = cfg["smoke"]
        acts_by_layer, directions, charges, lengths = synthetic_activations(
            n_samples=s.get("samples", 512), input_dim=s.get("dim", 32),
            layers=[the_layer], seed=s.get("activation_seed", 123),
        )
        head_model = None
        fid_data = None
    else:
        backbone = load_polarbert_model(
            checkpoint=Path(paths["checkpoint"]), config=cfg, device=device,
            checkpoint_kind=cfg.get("checkpoint_kind", "auto"),
        )
        head_model = None
        fid_data = None
        if disjoint:
            (train_acts, _td, _tc, _tl, _ta, _tm) = collect_or_load_split(
                model=backbone, data_dir=data_dir, split_name=train_split,
                layers=[the_layer], batch_size=batch_size, device=device,
                output_root=cache_root, use_cache=use_cache,
            )
            (val_acts, val_dirs, val_ch, val_l, _va, _vm) = collect_or_load_split(
                model=backbone, data_dir=data_dir, split_name=val_split,
                layers=[the_layer], batch_size=batch_size, device=device,
                output_root=cache_root, use_cache=use_cache,
            )
            train_raw = train_acts[the_layer]
            val_raw = val_acts[the_layer]
        else:
            acts_by_layer, directions, charges, lengths = collect_cls_activations(
                model=backbone, data_dir=data_dir,
                n_batches=act_cfg["n_batches"], batch_size=batch_size,
                device=device, layers=[the_layer],
            )
        if fid_cfg.get("enabled", False):
            head_model = build_directional_head(backbone, Path(paths["checkpoint"]), cfg, device)
            if head_model is not None:
                fid_start, fid_end = 0, None
                n_fid = fid_cfg["events"]
                if disjoint:
                    fid_split = fid_cfg.get("split", val_split)
                    fid_start, fid_end = resolve_split(fid_split)
                    n_fid = min(n_fid, effective_window_size(fid_start, fid_end, batch_size))
                print(f"Collecting {n_fid} fidelity events...")
                fx, fl, _truth, fbase = collect_fidelity_set(
                    head_model=head_model, data_dir=data_dir,
                    n_events=n_fid, batch_size=batch_size, device=device,
                    start=fid_start, end=fid_end,
                )
                fid_data = (fx, fl, fbase)

    if disjoint:
        # Prespecified disjoint windows; seed only governs SAE init/optimization.
        set_seed(matched["seed"])
        train_norm, val_norm, mu, sigma = normalize_from_train(train_raw, val_raw)
    else:
        raw = acts_by_layer[the_layer]
        set_seed(matched["seed"])
        (train_raw, val_raw, train_dirs, val_dirs, train_ch, val_ch, train_l, val_l) = split_train_val(
            raw, directions, charges, lengths, cfg["activations"]["val_frac"], matched["seed"],
        )
        train_norm, val_norm, mu, sigma = normalize_from_train(train_raw, val_raw)

    sweep_kind = cfg.get("sweep", "factorial")
    if sweep_kind == "factorial":
        entries: List[Tuple[Optional[str], str, bool, float, int, int, str]] = [
            (None, f"enc{'+' if e else '-'}_aux{'+' if a else '-'}_{m}", e,
             sae_cfg["aux_coef"] if a else 0.0,
             sae_cfg["dead_steps_threshold"], sae_cfg["aux_k"], m)
            for e, a, m in product([False, True], [False, True], ["topk", "batchtopk"])
        ]
    elif sweep_kind == "hyperparameter_sweep":
        hyperparameters = cfg["hyperparameter_sweep"]
        entries = []
        for coef in hyperparameters.get("aux_coef", [sae_cfg["aux_coef"]]):
            entries.append(("coef", f"coef={coef:.5f}", hyperparameters.get("enc_init", False),
                            coef, sae_cfg["dead_steps_threshold"], sae_cfg["aux_k"], "topk"))
        for ds in hyperparameters.get("dead_steps_threshold", [sae_cfg["dead_steps_threshold"]]):
            entries.append(("dead_steps", f"dead_steps={ds}", hyperparameters.get("enc_init", False),
                            sae_cfg["aux_coef"], ds, sae_cfg["aux_k"], "topk"))
        for ak in hyperparameters.get("aux_k", [sae_cfg["aux_k"]]):
            entries.append(("aux_k", f"aux_k={ak}", hyperparameters.get("enc_init", False),
                            sae_cfg["aux_coef"], sae_cfg["dead_steps_threshold"], ak, "topk"))
    else:
        raise ValueError(f"Unknown sweep kind: {sweep_kind}")

    # Optional single-entry selection so a job array can run one config per
    # task in parallel (entry order is deterministic given the config).
    entry_index = cfg.get("entry_index")
    if entry_index is not None:
        if not (0 <= entry_index < len(entries)):
            raise IndexError(f"entry_index {entry_index} out of range [0,{len(entries)})")
        print(f"Running only entry {entry_index}/{len(entries)}: {entries[entry_index][1]}")
        entries = [entries[entry_index]]

    targets = cfg.get("physics_targets", ["direction_xyz", "charge", "n_hits"])
    input_dim = train_raw.shape[-1]
    hidden_dim = int(round(input_dim * matched["expansion"]))
    rows: List[Dict[str, Any]] = []

    for hyperparameter, label, enc_init, aux_coef, ds_thresh, ak, mode in entries:
        print(f"\n=== {label} ===")
        set_seed(matched["seed"])
        sae = TopKSparseAutoencoder(
            input_dim=input_dim, hidden_dim=hidden_dim, k=matched["k"],
            aux_k=ak, aux_coef=aux_coef, dead_steps_threshold=ds_thresh,
            batch_topk=(mode == "batchtopk"), encoder_init_decoder=enc_init,
        ).to(device)
        hist = train_topk_sae(
            model=sae, train_norm=train_norm,
            epochs=train_cfg["epochs"], batch_size=train_cfg["sae_batch_size"],
            lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"],
            device=device, log_interval=0, adam_beta1=train_cfg.get("adam_beta1", 0.0),
        )
        v = evaluate_topk_sae(sae, val_norm, val_raw, mu, sigma, device)
        corr = physics_correlation_summary(sae, val_norm, val_dirs, val_ch, val_l, device, targets)
        fid_row = {"fid_angle_sae": float("nan"), "fid_angle_mean": float("nan"),
                   "fid_recovered": float("nan")}
        if not smoke and head_model is not None and fid_data is not None:
            fid_row = fidelity_metrics(
                backbone=head_model.pretrained_model, head_model=head_model, sae=sae,
                layer=matched["layer"], mu=mu, sigma=sigma,
                fid_x=fid_data[0], fid_l=fid_data[1], fid_base=fid_data[2],
                device=device, batch_size=fid_cfg.get("batch_size", 256),
            )
        rows.append({
            "hyperparameter": hyperparameter, "label": label, "enc_init": enc_init, "mode": mode,
            "aux_coef": aux_coef, "dead_steps_threshold": ds_thresh, "aux_k": ak,
            "k": matched["k"], "hidden_dim": hidden_dim, "epochs": train_cfg["epochs"],
            "dead_latents": v.dead_latents, "alive_gt_1pct": v.alive_gt_1pct,
            "effective_alive_latents": v.effective_alive_latents, "avg_l0": v.avg_l0,
            "val_r2_raw": v.r2_raw, "val_r2_norm": v.r2_norm,
            "corr_max_abs_p95": corr["corr_max_abs_p95"],
            "final_aux_main_ratio": hist.get("aux_main_ratio", [0.0])[-1],
            **fid_row,
        })
        print(f"  dead={rows[-1]['dead_latents']:4d}/{hidden_dim}, "
              f"alive>1%={rows[-1]['alive_gt_1pct']:4d}, "
              f"R2raw={rows[-1]['val_r2_raw']:.4f}, "
              f"beta*aux/mse={rows[-1]['final_aux_main_ratio']:.4f}, "
              f"fid_rec={rows[-1]['fid_recovered']:.3f}")
        write_rows_csv(out_dir / "results.csv", rows)

    (out_dir / "results.json").write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nWrote {out_dir}/results.csv ({len(rows)} rows)")
    return out_dir


# ----------------------------------------------------------- run_baseline


def run_baseline(cfg: Dict[str, Any]) -> Path:
    """Matched A/B baseline: reproduces the old architecture at the selected
    config (per-sample TopK, no AuxK, no encoder-init, Adam beta1=0.9).

    This is just a single-config grid; it is routed through ``run_grid`` after
    pinning the architectural hyperparameters to their baseline values.
    """
    cfg = json_deepcopy(cfg)
    cfg.setdefault("sae", {})
    cfg["sae"]["sae_mode"] = "topk"
    cfg["sae"]["aux_coef"] = 0.0
    cfg["sae"]["encoder_init_decoder"] = False
    cfg.setdefault("training", {})["adam_beta1"] = 0.9
    return run_grid(cfg)


def json_deepcopy(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))
