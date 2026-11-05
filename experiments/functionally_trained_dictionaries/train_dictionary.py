#!/usr/bin/env python
"""End-to-end (functionally-trained) SAE at L8 CLS.

Every published SAE in this program is trained on ACTIVATION reconstruction
(MSE at the hook site). This script trains the SAME architecture
(`TopKSparseAutoencoder`, BatchTopK k=16, hidden=1024, AuxK) with the
end-to-end + downstream objective (Braun et al. 2024): select features for
functional relevance -- does removal_writing the reconstruction into the model
PRESERVE THE FROZEN DIRECTION HEAD'S OUTPUT -- rather than activation
variance.

SETTING NOTE (state in the report verbatim): this objective is label-free
w.r.t. concepts -- the target is the frozen model's own direction
prediction; no clean/aux/charge label enters training. It does require a
defined downstream task (the frozen head).

ARCHITECTURE FACT (verified, not assumed -- see `verify_patch_path_identity`
and the module-level comment below): the backbone has exactly 8 transformer
blocks, and `DirectionalHead.forward` calls `pretrained_model(inp)` (which
runs all 8 blocks and returns the block-7 CLS token) then feeds that
DIRECTLY into `fc1` -- nothing sits between the L8 hook site and the head.
Consequently:
  - beta_ds = 0 by construction (no intermediate layers to match) -- the
    functionally_trained+downstream loss reduces to pure functionally_trained-on-outputs. This is NOT a
    tuning choice; L_ds is architecturally undefined here.
  - training needs NO live backbone/head forward pass. The "clean" and
    "patched" head outputs are both pure functions of the L8 CLS
    activation (clean: the cached raw activation; patched: the SAE
    reconstruction of it), so training runs entirely on the EXISTING
    activation cache plus the head's fc1/relu/fc2 submodules applied
    directly -- as cheap as the canonical activation-MSE training loop.

L_out: 1 - cos(angle) between the patched and clean head outputs (both are
already unit vectors by construction -- `DirectionalHead` L2-normalizes its
output). Justification for this choice over raw-output MSE: it is exactly
the angular-error convention (`angular_error_deg`) used for every fidelity/
causal number elsewhere in this program, bounded, and standard for
unit-vector regression. Both 1-cos and MSE are logged as eval metrics
regardless of which drives the gradient.

Gradients flow ONLY into the SAE: `head_model`/`backbone` parameters are set
`requires_grad=False` before training, and a post-step review asserts zero
populated `.grad` on all of them (sanity check 3).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from experiments.atlas.validate_readouts import resolve_device
from nu_foundation_model_sae.cache import collect_or_load_split
from nu_foundation_model_sae.data import ActivationCache, normalize_from_train
from nu_foundation_model_sae.fidelity import build_directional_head, collect_fidelity_set
from nu_foundation_model_sae.io import load_config, load_polarbert_model
from nu_foundation_model_sae.sae import TopKSparseAutoencoder


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def head_from_cls(head_model: torch.nn.Module, cls_embed: torch.Tensor) -> torch.Tensor:
    """The post-backbone half of `DirectionalHead.forward`, applied directly
    to a supplied CLS embedding (raw activation, or an SAE reconstruction of
    one) instead of running the backbone. Architecturally exact -- see
    module docstring and `verify_patch_path_identity`."""
    x = head_model.fc1(cls_embed)
    x = head_model.relu(x)
    x = head_model.fc2(x)
    norm = torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True))
    return x / (norm + 1e-8)


@torch.no_grad()
def verify_patch_path_identity(backbone: torch.nn.Module, head_model: torch.nn.Module, data_dir: Path, batch_size: int, device: torch.device) -> dict[str, float]:
    """Sanity check 1. Three independent routes to the same clean forward
    pass must agree exactly:
      (a) the ordinary full forward, `head_model((x, l))`;
      (b) the training-loop shortcut, `head_from_cls` on the backbone's own
          CLS output (this is what training actually uses);
      (c) the standard causal-ablation hook mechanism (clone + overwrite
          position 0 of block 7's output), with the "SAE" replaced by the
          identity function, exactly as the task's sanity check specifies.
    Route (b) matching (a)/(c) is what justifies never running the backbone
    during functionally_trained training.
    """
    fx, fl, _ft, _fb = collect_fidelity_set(head_model, data_dir, 512, batch_size, device, start=0, end=None)
    xb, lb = fx[:256].to(device), fl[:256].to(device)

    pred_full = head_model((xb, lb))

    with ActivationCache(backbone) as cache:
        _ = backbone((xb, lb))
        cls_stack = cache.residual_stack(token_idx=0)
    cls8 = cls_stack[8]
    pred_shortcut = head_from_cls(head_model, cls8)

    block = backbone.transformer_blocks[7]

    def identity_patch_hook(module: Any, inp: Any, out: torch.Tensor) -> torch.Tensor:
        cls = out[:, 0, :]
        x_hat = cls  # identity "SAE": reconstruction = input, unchanged
        patched = out.clone()
        patched[:, 0, :] = x_hat
        return patched

    handle = block.register_forward_hook(identity_patch_hook)
    try:
        pred_hooked = head_model((xb, lb))
    finally:
        handle.remove()

    return {
        "max_abs_diff_full_vs_shortcut": float((pred_full - pred_shortcut).abs().max().item()),
        "max_abs_diff_full_vs_identity_hook": float((pred_full - pred_hooked).abs().max().item()),
    }


def train_functionally_preserving_dictionary(
    sae: TopKSparseAutoencoder,
    head_model: torch.nn.Module,
    train_raw: torch.Tensor,
    train_pred_clean: torch.Tensor,
    val_raw: torch.Tensor,
    val_pred_clean: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    device: torch.device,
    adam_beta1: float = 0.0,
    early_stop_patience: int = 20,
    log_interval: int = 5,
    grad_clip_norm: float = 0.0,
    alpha_mse: float = 0.0,
) -> dict[str, list[float]]:
    sae.train()
    # Anchored variant (R7-reconstruction_anchored_variant_a): total = L_out + eff_alpha * L_mse(hook) + auxk.
    # alpha_mse is expressed in units of the "natural MSE scale": eff_alpha is
    # prespecified once from the first batch so that eff_alpha * L_mse == alpha_mse * L_out
    # at init (alpha_mse=1.0 -> the two terms are equal at init). alpha_mse=0.0
    # is pure functionally_trained-on-outputs (identical to ).
    eff_alpha: float | None = None if alpha_mse > 0.0 else 0.0
    train_norm = (train_raw - mu) / sigma
    val_norm = (val_raw - mu) / sigma
    with torch.no_grad():
        sae.pre_bias.data = train_norm.mean(dim=0)

    optimizer = torch.optim.AdamW(sae.parameters(), lr=lr, weight_decay=weight_decay, betas=(adam_beta1, 0.999))
    history: dict[str, list[float]] = defaultdict(list)
    best_val_l_out = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_since_improve = 0
    n = train_raw.shape[0]
    grad_review_done = False

    for epoch in range(epochs):
        sae.train()
        perm = torch.randperm(n, device=device)
        epoch_l_out = epoch_mse_out = epoch_aux = epoch_r2 = epoch_l_mse = 0.0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            x_norm = train_norm[idx]
            pred_clean_b = train_pred_clean[idx]

            pre = sae.encode_pre_topk(x_norm)
            z = sae._select(pre)
            x_hat_norm = sae.decoder(z) + sae.pre_bias
            x_hat_raw = x_hat_norm * sigma + mu
            pred_patched = head_from_cls(head_model, x_hat_raw)

            l_out = (1.0 - (pred_patched * pred_clean_b).sum(dim=1)).mean()
            aux = sae._aux_loss(pre, x_norm - x_hat_norm)
            l_mse = F.mse_loss(x_hat_norm, x_norm)
            if alpha_mse > 0.0:
                if eff_alpha is None:
                    eff_alpha = alpha_mse * float(l_out.detach()) / max(float(l_mse.detach()), 1e-8)
                    print(f"[anchor] alpha_mse={alpha_mse:g} -> eff_alpha={eff_alpha:.4g} "
                          f"(L_out_init={float(l_out.detach()):.4g}, L_mse_init={float(l_mse.detach()):.4g})")
                total = l_out + eff_alpha * l_mse + sae.aux_coef * aux
            else:
                total = l_out + sae.aux_coef * aux

            optimizer.zero_grad()
            total.backward()

            if not grad_review_done:
                # Sanity check 3: zero gradient on every frozen parameter.
                head_grad_norms = [float(p.grad.norm()) for p in head_model.parameters() if p.grad is not None]
                backbone_grad_norms = [float(p.grad.norm()) for p in _backbone_of(head_model).parameters() if p.grad is not None]
                if head_grad_norms or backbone_grad_norms:
                    raise SystemExit(
                        f"Frozen-parameter review FAILED: head has {len(head_grad_norms)} params with "
                        f"populated grad, backbone has {len(backbone_grad_norms)} -- gradients are leaking "
                        f"into frozen weights. Stop and debug before trusting any training."
                    )
                print("[sanity 3] Frozen-parameter review OK: zero populated gradients on head/backbone after backward().")
                grad_review_done = True

            if grad_clip_norm > 0:
                # The head normalizes away output scale, so the functionally_trained loss does
                # not bound the SAE's activation magnitude; without clipping the
                # encoder weights drift upward and destabilize training after a
                # few epochs (r2_diag -> -13910, dead latents
                # oscillating 260/92/356). Clipping caps the destabilizing
                # updates without biasing the solution toward small weights.
                torch.nn.utils.clip_grad_norm_(sae.parameters(), grad_clip_norm)

            optimizer.step()
            sae.normalize_decoder()
            with torch.no_grad():
                sae._update_activity(z)
                epoch_l_out += float(l_out.detach())
                epoch_mse_out += float(F.mse_loss(pred_patched, pred_clean_b).detach())
                epoch_aux += float(aux.detach())
                epoch_l_mse += float(l_mse.detach())
                total_var = x_norm.var(dim=0, unbiased=False).sum()
                resid_var = (x_norm - x_hat_norm).detach().var(dim=0, unbiased=False).sum()
                epoch_r2 += float((1.0 - resid_var / total_var.clamp_min(1e-12)))
            n_batches += 1

        sae.eval()
        with torch.no_grad():
            pre_v = sae.encode_pre_topk(val_norm)
            z_v = sae._select(pre_v)
            x_hat_norm_v = sae.decoder(z_v) + sae.pre_bias
            x_hat_raw_v = x_hat_norm_v * sigma + mu
            pred_patched_v = head_from_cls(head_model, x_hat_raw_v)
            val_l_out = float((1.0 - (pred_patched_v * val_pred_clean).sum(dim=1)).mean())
            val_mse_out = float(F.mse_loss(pred_patched_v, val_pred_clean))
            n_dead = int((sae.steps_since_active >= sae.dead_steps_threshold).sum().item())
            mean_l0 = float(z_v.gt(0).float().sum(dim=1).mean())

        history["train_l_out"].append(epoch_l_out / n_batches)
        history["train_mse_out"].append(epoch_mse_out / n_batches)
        history["train_aux"].append(epoch_aux / n_batches)
        history["train_l_mse"].append(epoch_l_mse / n_batches)
        history["train_r2_norm"].append(epoch_r2 / n_batches)
        history["val_l_out"].append(val_l_out)
        history["val_mse_out"].append(val_mse_out)
        history["dead_latents"].append(n_dead)
        history["mean_l0"].append(mean_l0)

        if log_interval > 0 and (epoch % log_interval == 0 or epoch == epochs - 1):
            print(
                f"  epoch {epoch:4d} | train_l_out={history['train_l_out'][-1]:.5f} "
                f"val_l_out={val_l_out:.5f} val_mse_out={val_mse_out:.6f} "
                f"dead={n_dead} mean_l0={mean_l0:.2f} r2_diag={history['train_r2_norm'][-1]:.4f}"
            )

        if val_l_out < best_val_l_out - 1e-6:
            best_val_l_out = val_l_out
            best_state = {k: v.detach().clone() for k, v in sae.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
        if epochs_since_improve >= early_stop_patience:
            print(f"Early stopping at epoch {epoch} (no val_l_out improvement for {early_stop_patience} epochs).")
            break

    if best_state is not None:
        sae.load_state_dict(best_state)
    history["best_val_l_out"] = [best_val_l_out]
    return dict(history)


def _backbone_of(head_model: torch.nn.Module) -> torch.nn.Module:
    return head_model.pretrained_model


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
    out_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}\nOutput: {out_dir}")

    sae_cfg = cfg["sae"]
    train_cfg = cfg["training"]
    seed = int(sae_cfg.get("seed", 1))
    set_seed(seed)

    data_dir = Path(cfg["paths"]["data_dir"])
    cache_root = Path(cfg["paths"]["cache_root"])
    layer = int(sae_cfg.get("layer", 8))
    batch_size_collect = int(cfg["activations"]["data_batch_size"])

    backbone = load_polarbert_model(Path(cfg["paths"]["checkpoint"]), cfg, device, cfg.get("checkpoint_kind", "auto"))
    head_model = build_directional_head(backbone, Path(cfg["paths"]["checkpoint"]), cfg, device)
    if head_model is None:
        raise SystemExit("No directional head found; functionally_trained training requires the fine-tuned directional head.")
    for p in backbone.parameters():
        p.requires_grad = False
    for p in head_model.parameters():
        p.requires_grad = False
    backbone.eval()
    head_model.eval()

    print("Running sanity check 1 (patch-path identity)...")
    identity_check = verify_patch_path_identity(backbone, head_model, data_dir, batch_size_collect, device)
    print(f"[sanity 1] {identity_check}")
    tol = 1e-4
    if identity_check["max_abs_diff_full_vs_shortcut"] > tol or identity_check["max_abs_diff_full_vs_identity_hook"] > tol:
        raise SystemExit(f"Sanity 1 FAILED: patch-path identity check exceeds tolerance {tol}: {identity_check}")
    print("[sanity 1] OK: full forward, the training shortcut, and the identity-patched hook all agree exactly.")

    print(f"Loading/collecting sae_train and sae_reconstruction_val L{layer} activations...")
    train_acts, _d1, _c1, _l1, _aux1, _m1 = collect_or_load_split(
        model=backbone, data_dir=data_dir, split_name="sae_train", layers=[layer],
        batch_size=batch_size_collect, device=device, output_root=cache_root, use_cache=True, random_seed=seed,
    )
    val_acts, _d2, _c2, _l2, _aux2, _m2 = collect_or_load_split(
        model=backbone, data_dir=data_dir, split_name="sae_reconstruction_val", layers=[layer],
        batch_size=batch_size_collect, device=device, output_root=cache_root, use_cache=True, random_seed=seed,
    )
    train_raw = train_acts[layer].to(device)
    val_raw = val_acts[layer].to(device)
    print(f"train_raw {tuple(train_raw.shape)}, val_raw {tuple(val_raw.shape)}")

    _train_norm_ref, _val_norm_ref, mu, sigma = normalize_from_train(train_raw.cpu(), val_raw.cpu())
    mu, sigma = mu.to(device), sigma.to(device)

    with torch.no_grad():
        train_pred_clean = head_from_cls(head_model, train_raw)
        val_pred_clean = head_from_cls(head_model, val_raw)

    input_dim = train_raw.shape[-1]
    hidden_dim = int(round(input_dim * float(sae_cfg["expansion"])))
    sae = TopKSparseAutoencoder(
        input_dim=input_dim, hidden_dim=hidden_dim, k=int(sae_cfg["k"]),
        aux_k=int(sae_cfg["aux_k"]), aux_coef=float(sae_cfg["aux_coef"]),
        dead_steps_threshold=int(sae_cfg["dead_steps_threshold"]),
        batch_topk=(sae_cfg.get("sae_mode", "batchtopk") == "batchtopk"),
        encoder_init_decoder=bool(sae_cfg.get("encoder_init_decoder", True)),
    ).to(device)

    print(f"Training functionally_trained SAE: hidden={hidden_dim} k={sae_cfg['k']} epochs={train_cfg['epochs']} batch_size={train_cfg['sae_batch_size']} lr={train_cfg['lr']}")
    history = train_functionally_preserving_dictionary(
        sae=sae, head_model=head_model, train_raw=train_raw, train_pred_clean=train_pred_clean,
        val_raw=val_raw, val_pred_clean=val_pred_clean, mu=mu, sigma=sigma,
        epochs=int(train_cfg["epochs"]), batch_size=int(train_cfg["sae_batch_size"]), lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)), device=device,
        adam_beta1=float(train_cfg.get("adam_beta1", 0.0)),
        early_stop_patience=int(train_cfg.get("early_stop_patience", 20)),
        log_interval=int(train_cfg.get("log_interval", 5)),
        grad_clip_norm=float(train_cfg.get("grad_clip_norm", 0.0)),
    )

    ckpt_path = out_dir / f"sae_layer{layer}_seed{seed}_exp{sae_cfg['expansion']:g}_k{sae_cfg['k']}_functionally_trained.pt"
    torch.save({
        "model_state_dict": sae.state_dict(),
        "layer": layer, "seed": seed, "expansion": float(sae_cfg["expansion"]),
        "hidden_dim": hidden_dim, "k": int(sae_cfg["k"]), "lr": float(train_cfg["lr"]),
        "mu": mu.cpu(), "sigma": sigma.cpu(),
        "row": {
            "aux_k": int(sae_cfg["aux_k"]), "aux_coef": float(sae_cfg["aux_coef"]),
            "dead_steps_threshold": int(sae_cfg["dead_steps_threshold"]), "sae_mode": sae_cfg.get("sae_mode", "batchtopk"),
            "encoder_init_decoder": bool(sae_cfg.get("encoder_init_decoder", True)),
            "objective": "functionally_trained_output_fidelity_1mcos", "beta_ds": 0.0,
        },
    }, ckpt_path)
    print(f"Saved functionally_trained SAE checkpoint: {ckpt_path}")

    (out_dir / "training_history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "sanity_checks.json").write_text(json.dumps({"identity_check": identity_check}, indent=2))
    (out_dir / "metadata.json").write_text(json.dumps({
        "cfg": cfg, "checkpoint": str(ckpt_path), "final_epoch": len(history["train_l_out"]) - 1,
        "best_val_l_out": history["best_val_l_out"][0], "final_dead_latents": history["dead_latents"][-1],
        "final_mean_l0": history["mean_l0"][-1],
    }, indent=2, default=str))
    print(json.dumps({"out_dir": str(out_dir), "checkpoint": str(ckpt_path), "best_val_l_out": history["best_val_l_out"][0]}, indent=2))


if __name__ == "__main__":
    main()
