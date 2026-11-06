"""SAE latent-removal interventions for causal validation of read-outs.

For each removed latent the hook pattern is:
  CLS residual → SAE encode → zero target latent → SAE decode → re-inject.

This follows the same residual-stream write used in fidelity.py but targets
a single latent rather than full SAE reconstruction fidelity.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from nu_foundation_model_sae.fidelity import angular_error_deg

from .cuts import mask_from_cuts


def select_control_latents(
    z: np.ndarray,
    target_latent_id: int,
    n: int,
    mode: str = "matched_firing_rate",
    exclude: Sequence[int] | None = None,
) -> list[int]:
    """Return `n` control latent ids to remove alongside the target.

    With mode='matched_firing_rate', latents are ranked by how closely their
    firing rate matches the target's, so the removal comparison is fair.
    ``exclude`` removes latents from the control pool (e.g. known confounded
    dense latents) without affecting whether the target itself may be one of
    them.
    """
    if mode != "matched_firing_rate":
        raise ValueError(f"Unsupported control latent mode: {mode!r}")
    firing_rates = (z > 0).mean(axis=0)  # (n_latents,)
    target_rate = float(firing_rates[target_latent_id])
    diffs = np.abs(firing_rates - target_rate).copy()
    diffs[target_latent_id] = np.inf  # exclude self
    for excluded_id in (exclude or []):
        diffs[int(excluded_id)] = np.inf
    order = np.argsort(diffs)
    return order[:n].tolist()


def _make_ablation_hook(
    sae: Any,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    latent_id: int,
    replacement: str,
    device: torch.device,
) -> Any:
    mu_d = mu.to(device)
    sigma_d = sigma.to(device)

    def hook(module: Any, inp: Any, out: torch.Tensor) -> torch.Tensor:
        cls = out[:, 0, :]
        z = sae.encode((cls - mu_d) / sigma_d)
        z = z.clone()
        if replacement == "zero":
            z[:, latent_id] = 0.0
        else:
            raise ValueError(f"Unsupported replacement: {replacement!r}")
        recon = sae.decoder(z) + sae.pre_bias
        new_cls = recon * sigma_d + mu_d
        patched = out.clone()
        patched[:, 0, :] = new_cls
        return patched

    return hook


@torch.no_grad()
def ablate_latent(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_base: torch.Tensor,
    fid_truths: torch.Tensor,
    latent_id: int,
    replacement: str,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Run removal of one latent; return per-event (delta_ang_err, prediction_shift).

    delta_ang_err[i] = angular_error(pred_ablated[i], truth[i])
                       - angular_error(pred_baseline[i], truth[i])
    prediction_shift[i] = angular_error(pred_ablated[i], pred_baseline[i])
    """
    block = backbone.transformer_blocks[layer - 1]
    hook_fn = _make_ablation_hook(sae, mu, sigma, latent_id, replacement, device)
    handle = block.register_forward_hook(hook_fn)

    delta_errors: list[np.ndarray] = []
    shifts: list[np.ndarray] = []
    try:
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start : start + batch_size].to(device)
            lb = fid_l[start : start + batch_size].to(device)
            base_b = fid_base[start : start + batch_size].to(device)
            truth_b = fid_truths[start : start + batch_size].to(device)
            pred_ablated = head_model((xb, lb))
            base_err = angular_error_deg(base_b, truth_b)
            abl_err = angular_error_deg(pred_ablated, truth_b)
            delta_errors.append((abl_err - base_err).cpu().numpy())
            shifts.append(angular_error_deg(pred_ablated, base_b).cpu().numpy())
    finally:
        handle.remove()

    return np.concatenate(delta_errors), np.concatenate(shifts)


def _make_patch_hook(
    sae: Any,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    ops: Sequence[tuple[int, str, float]],
    device: torch.device,
) -> Any:
    mu_d = mu.to(device)
    sigma_d = sigma.to(device)

    def hook(module: Any, inp: Any, out: torch.Tensor) -> torch.Tensor:
        cls = out[:, 0, :]
        z = sae.encode((cls - mu_d) / sigma_d)
        z = z.clone()
        for latent_id, mode, value in ops:
            if mode == "zero":
                z[:, latent_id] = 0.0
            elif mode == "set":
                z[:, latent_id] = float(value)
            elif mode == "scale":
                z[:, latent_id] = z[:, latent_id] * float(value)
            else:
                raise ValueError(f"Unsupported patch mode: {mode!r}")
        recon = sae.decoder(z) + sae.pre_bias
        new_cls = recon * sigma_d + mu_d
        patched = out.clone()
        patched[:, 0, :] = new_cls
        return patched

    return hook


@torch.no_grad()
def patch_latents(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_base: torch.Tensor,
    fid_truths: torch.Tensor,
    ops: Sequence[tuple[int, str, float]],
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalized single-pass intervention: zero/set/scale a list of latents
    simultaneously in one hook (encode -> modify z at each op's index ->
    decode -> write back), generalizing :func:`ablate_latent`/:func:`ablate_group`
    (which only zero). ``ops`` is a list of ``(latent_id, mode, value)``
    triples with ``mode`` in ``{"zero", "set", "scale"}`` (``value`` ignored
    for ``"zero"``); mixing modes in one call applies them all in the same
    encode/decode pass (e.g. writing a donor value into one latent while
    zeroing another, for a "full swap").

    Writing into ``z`` post-encoder bypasses the SAE's TopK competition --
    this tests the decoder+head pathway under an out-of-distribution
    activation pattern, not a re-run of sparse inference.

    Returns per-event ``(delta_ang_err, prediction_shift)`` like
    :func:`ablate_latent`.
    """
    block = backbone.transformer_blocks[layer - 1]
    hook_fn = _make_patch_hook(sae, mu, sigma, ops, device)
    handle = block.register_forward_hook(hook_fn)

    delta_errors: list[np.ndarray] = []
    shifts: list[np.ndarray] = []
    try:
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start : start + batch_size].to(device)
            lb = fid_l[start : start + batch_size].to(device)
            base_b = fid_base[start : start + batch_size].to(device)
            truth_b = fid_truths[start : start + batch_size].to(device)
            pred_patched = head_model((xb, lb))
            base_err = angular_error_deg(base_b, truth_b)
            patched_err = angular_error_deg(pred_patched, truth_b)
            delta_errors.append((patched_err - base_err).cpu().numpy())
            shifts.append(angular_error_deg(pred_patched, base_b).cpu().numpy())
    finally:
        handle.remove()

    return np.concatenate(delta_errors), np.concatenate(shifts)


@torch.no_grad()
def patch_latents_predictions(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    ops: Sequence[tuple[int, str, float]],
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    """Like :func:`patch_latents`, but returns the post-intervention direction predictions
    as unit vectors ``(N, 3)`` instead of the |angular error|.

    This exposes SIGNED components of the prediction (e.g. ``cos(theta_z) =
    pred[:, 2]`` after normalization) so a caller can measure the *direction* a
    latent pushes the head, not just the magnitude of the disturbance. ``ops`` is
    the same ``[(latent_id, mode, value)]`` list as :func:`patch_latents`
    (``mode`` in ``{"zero","set","scale"}``), applied in one encode->modify->decode
    pass. Pass ``ops=[]`` to read the unmodified baseline predictions through the
    identical code path.
    """
    block = backbone.transformer_blocks[layer - 1]
    handle = None
    if ops:
        handle = block.register_forward_hook(_make_patch_hook(sae, mu, sigma, ops, device))
    preds: list[torch.Tensor] = []
    try:
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start : start + batch_size].to(device)
            lb = fid_l[start : start + batch_size].to(device)
            preds.append(head_model((xb, lb)).detach().cpu())
    finally:
        if handle is not None:
            handle.remove()
    p = torch.cat(preds, dim=0).float()
    p = p / p.norm(dim=1, keepdim=True).clamp_min(1e-8)
    return p.numpy()


def _subset_rows(
    ablated_latent_id: int,
    ablation_type: str,
    delta_ang_err: np.ndarray,
    prediction_shift: np.ndarray,
    fid_base: torch.Tensor,
    fid_truths: torch.Tensor,
    fid_aux_metrics: dict[str, np.ndarray],
    subset_cfg: dict[str, Any],
    report_subsets: list[str],
    positive_name: str,
    negative_name: str,
    positive_cuts: dict[str, Any],
    negative_cuts: dict[str, Any],
) -> list[dict[str, Any]]:
    baseline_err = angular_error_deg(fid_base.to(fid_truths.device), fid_truths).cpu().numpy()

    subset_masks: dict[str, np.ndarray] = {
        "all_events": np.ones(len(delta_ang_err), dtype=bool),
        positive_name: mask_from_cuts(fid_aux_metrics, positive_cuts),
        negative_name: mask_from_cuts(fid_aux_metrics, negative_cuts),
    }

    rows: list[dict[str, Any]] = []
    for subset_key in report_subsets:
        mask = subset_masks.get(subset_key)
        if mask is None:
            continue
        n = int(mask.sum())
        if n == 0:
            rows.append({
                "ablated_latent": int(ablated_latent_id),
                "ablation_type": ablation_type,
                "subset": subset_key,
                "n_events": 0,
                "mean_baseline_ang_err": float("nan"),
                "mean_ablated_ang_err": float("nan"),
                "mean_delta_ang_err": float("nan"),
                "mean_prediction_shift": float("nan"),
            })
            continue
        rows.append({
            "ablated_latent": int(ablated_latent_id),
            "ablation_type": ablation_type,
            "subset": subset_key,
            "n_events": n,
            "mean_baseline_ang_err": float(np.mean(baseline_err[mask])),
            "mean_ablated_ang_err": float(np.mean(baseline_err[mask] + delta_ang_err[mask])),
            "mean_delta_ang_err": float(np.mean(delta_ang_err[mask])),
            "mean_prediction_shift": float(np.mean(prediction_shift[mask])),
        })
    return rows


# ---------------------------------------------------------------------------
# Family-level removal — remove a set of latents simultaneously
# ---------------------------------------------------------------------------

def _make_group_ablation_hook(
    sae: Any,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    latent_ids: list[int],
    replacement: str,
    device: torch.device,
) -> Any:
    """Hook that zeros a list of latents (empty list = pure SAE reconstruction)."""
    mu_d = mu.to(device)
    sigma_d = sigma.to(device)
    ids_t = torch.tensor(latent_ids, dtype=torch.long, device=device) if latent_ids else None

    def hook(module: Any, inp: Any, out: torch.Tensor) -> torch.Tensor:
        cls = out[:, 0, :]
        z = sae.encode((cls - mu_d) / sigma_d)
        if ids_t is not None:
            if replacement != "zero":
                raise ValueError(f"Unsupported replacement: {replacement!r}")
            z = z.clone()
            z[:, ids_t] = 0.0
        recon = sae.decoder(z) + sae.pre_bias
        new_cls = recon * sigma_d + mu_d
        patched = out.clone()
        patched[:, 0, :] = new_cls
        return patched

    return hook


@torch.no_grad()
def ablate_group(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_base: torch.Tensor,
    fid_truths: torch.Tensor,
    latent_ids: list[int],
    replacement: str,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Remove a group of latents (or empty = SAE baseline); return (delta_original, shift).

    delta_original[i] = angular_error(pred[i], truth[i]) - angular_error(fid_base[i], truth[i])
    shift[i]          = angular_error(pred[i], fid_base[i])
    """
    block = backbone.transformer_blocks[layer - 1]
    hook_fn = _make_group_ablation_hook(sae, mu, sigma, latent_ids, replacement, device)
    handle = block.register_forward_hook(hook_fn)
    delta_list: list[np.ndarray] = []
    shift_list: list[np.ndarray] = []
    try:
        for start in range(0, fid_x.shape[0], batch_size):
            xb = fid_x[start : start + batch_size].to(device)
            lb = fid_l[start : start + batch_size].to(device)
            base_b = fid_base[start : start + batch_size].to(device)
            truth_b = fid_truths[start : start + batch_size].to(device)
            pred = head_model((xb, lb))
            base_err = angular_error_deg(base_b, truth_b)
            abl_err = angular_error_deg(pred, truth_b)
            delta_list.append((abl_err - base_err).cpu().numpy())
            shift_list.append(angular_error_deg(pred, base_b).cpu().numpy())
    finally:
        handle.remove()
    return np.concatenate(delta_list), np.concatenate(shift_list)


def select_control_groups(
    z: np.ndarray,
    group_latents: list[int],
    n_groups: int,
    mode: str = "matched_firing_rate",
    exclude_latents: list[int] | None = None,
    rng_seed: int = 42,
) -> list[list[int]]:
    """Sample `n_groups` control groups of the same size as `group_latents`.

    mode='random': uniformly random groups, excluding target latents.
    mode='matched_firing_rate': sample candidates, keep the n_groups closest
        in mean firing rate to the target group.
    """
    if mode not in ("random", "matched_firing_rate"):
        raise ValueError(f"Unknown mode: {mode!r}")
    n_latents = z.shape[1]
    excluded = set(group_latents) | set(exclude_latents or [])
    candidates = [i for i in range(n_latents) if i not in excluded]
    group_size = len(group_latents)
    rng = np.random.default_rng(rng_seed)

    if mode == "random":
        groups = []
        for _ in range(n_groups):
            sample = rng.choice(candidates, size=group_size, replace=False)
            groups.append(sorted(sample.tolist()))
        return groups

    # matched_firing_rate: sample many candidates, rank by distance in mean FR
    firing_rates = (z > 0).mean(axis=0)
    target_fr = float(firing_rates[group_latents].mean()) if group_latents else 0.0
    n_pool = max(n_groups * 100, 2000)
    scored: list[tuple[float, list[int]]] = []
    for _ in range(n_pool):
        sample = rng.choice(candidates, size=group_size, replace=False)
        fr_diff = abs(float(firing_rates[sample].mean()) - target_fr)
        scored.append((fr_diff, sorted(sample.tolist())))
    scored.sort(key=lambda x: x[0])
    # Deduplicate while preserving order
    seen: set[tuple[int, ...]] = set()
    result: list[list[int]] = []
    for _, grp in scored:
        key = tuple(grp)
        if key not in seen:
            seen.add(key)
            result.append(grp)
        if len(result) == n_groups:
            break
    return result


def _bootstrap_ci(
    arr: np.ndarray,
    mask: np.ndarray,
    n_bootstrap: int,
    rng: np.random.Generator,
    ci: tuple[float, float] = (0.025, 0.975),
) -> tuple[float, float]:
    sub = arr[mask]
    if len(sub) == 0 or n_bootstrap <= 0:
        return float("nan"), float("nan")
    samples = rng.choice(sub, size=(n_bootstrap, len(sub)), replace=True)
    means = samples.mean(axis=1)
    return float(np.quantile(means, ci[0])), float(np.quantile(means, ci[1]))


def _group_subset_rows(
    group_name: str,
    ablation_type: str,
    group_latents: list[int],
    delta_original: np.ndarray,
    sae_delta: np.ndarray,
    shift: np.ndarray,
    baseline_err: np.ndarray,
    subset_masks: dict[str, np.ndarray],
    report_subsets: list[str],
    n_bootstrap: int,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Build per-subset rows for one removal run with bootstrap CIs."""
    rows: list[dict[str, Any]] = []
    for subset_key in report_subsets:
        mask = subset_masks.get(subset_key)
        if mask is None:
            continue
        n = int(mask.sum())
        if n == 0:
            rows.append({
                "group_name": group_name,
                "group_latents": ",".join(map(str, group_latents)),
                "group_size": len(group_latents),
                "ablation_type": ablation_type,
                "subset": subset_key,
                "n_events": 0,
                "mean_baseline_err": float("nan"),
                "mean_delta_original": float("nan"),
                "ci_low_delta_original": float("nan"),
                "ci_high_delta_original": float("nan"),
                "mean_delta_sae": float("nan"),
                "ci_low_delta_sae": float("nan"),
                "ci_high_delta_sae": float("nan"),
                "mean_shift": float("nan"),
            })
            continue
        # delta_sae = delta_original - sae_delta (isolates removal from SAE overhead)
        delta_sae = delta_original - sae_delta
        ci_lo_orig, ci_hi_orig = _bootstrap_ci(delta_original, mask, n_bootstrap, rng)
        ci_lo_sae, ci_hi_sae = _bootstrap_ci(delta_sae, mask, n_bootstrap, rng)
        rows.append({
            "group_name": group_name,
            "group_latents": ",".join(map(str, group_latents)),
            "group_size": len(group_latents),
            "ablation_type": ablation_type,
            "subset": subset_key,
            "n_events": n,
            "mean_baseline_err": float(np.mean(baseline_err[mask])),
            "mean_delta_original": float(np.mean(delta_original[mask])),
            "ci_low_delta_original": ci_lo_orig,
            "ci_high_delta_original": ci_hi_orig,
            "mean_delta_sae": float(np.mean(delta_sae[mask])),
            "ci_low_delta_sae": ci_lo_sae,
            "ci_high_delta_sae": ci_hi_sae,
            "mean_shift": float(np.mean(shift[mask])),
        })
    return rows


def run_group_ablations(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_truths: torch.Tensor,
    fid_base: torch.Tensor,
    z_full: np.ndarray,
    groups_cfg: list[dict[str, Any]],
    controls_cfg: dict[str, Any],
    bootstrap_cfg: dict[str, Any],
    fid_aux_metrics: dict[str, np.ndarray],
    concept_cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Run family-level removals (Appendix C.1) for all target groups plus random/matched controls.

    Returns a flat list of per-(group, subset) rows including:
      sae_baseline, target, random_control_mean, matched_control_mean, and summary rows.

    Summary rows carry a `status` key ('passed'/'failed') used by the report writer.
    """
    positive_name: str = concept_cfg["positive_class"]["name"]
    negative_name: str = concept_cfg["negative_class"]["name"]
    positive_cuts: dict[str, Any] = concept_cfg["positive_class"]["cuts"]
    negative_cuts: dict[str, Any] = concept_cfg["negative_class"]["cuts"]
    report_subsets: list[str] = concept_cfg.get(
        "report_subsets", [positive_name, negative_name, "all_events"]
    )
    replacement: str = concept_cfg.get("replacement", "zero")
    n_random: int = int(controls_cfg.get("n_random", 10))
    n_matched: int = int(controls_cfg.get("n_matched", 10))
    ctrl_seed: int = int(controls_cfg.get("random_seed", 42))
    n_bootstrap: int = int(bootstrap_cfg.get("n_bootstrap", 500))
    bs_seed: int = int(bootstrap_cfg.get("random_seed", 123))
    rng = np.random.default_rng(bs_seed)

    subset_masks: dict[str, np.ndarray] = {
        "all_events": np.ones(fid_x.shape[0], dtype=bool),
        positive_name: mask_from_cuts(fid_aux_metrics, positive_cuts),
        negative_name: mask_from_cuts(fid_aux_metrics, negative_cuts),
    }
    baseline_err = angular_error_deg(
        fid_base.to(fid_truths.device), fid_truths
    ).cpu().numpy()

    # --- SAE reconstruction baseline (no removal) ---
    print("  [family] computing SAE reconstruction baseline...")
    sae_delta, sae_shift = ablate_group(
        backbone, head_model, sae, layer, mu, sigma,
        fid_x, fid_l, fid_base, fid_truths,
        [], replacement, device, batch_size,
    )
    all_rows: list[dict[str, Any]] = list(_group_subset_rows(
        group_name="sae_baseline",
        ablation_type="sae_baseline",
        group_latents=[],
        delta_original=sae_delta,
        sae_delta=np.zeros_like(sae_delta),  # delta_sae = 0 by definition for baseline
        shift=sae_shift,
        baseline_err=baseline_err,
        subset_masks=subset_masks,
        report_subsets=report_subsets,
        n_bootstrap=n_bootstrap,
        rng=rng,
    ))

    for grp in groups_cfg:
        group_name: str = str(grp["name"])
        latent_ids: list[int] = [int(i) for i in grp["latents"]]
        print(f"  [family] ablating group '{group_name}' ({latent_ids})...")

        # Target group removal
        grp_delta, grp_shift = ablate_group(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x, fid_l, fid_base, fid_truths,
            latent_ids, replacement, device, batch_size,
        )
        all_rows.extend(_group_subset_rows(
            group_name=group_name,
            ablation_type="target",
            group_latents=latent_ids,
            delta_original=grp_delta,
            sae_delta=sae_delta,
            shift=grp_shift,
            baseline_err=baseline_err,
            subset_masks=subset_masks,
            report_subsets=report_subsets,
            n_bootstrap=n_bootstrap,
            rng=rng,
        ))

        # Random control groups
        print(f"  [family]   running {n_random} random control groups...")
        rand_groups = select_control_groups(z_full, latent_ids, n_random, mode="random", rng_seed=ctrl_seed)
        rand_deltas: dict[str, list[float]] = {s: [] for s in report_subsets}
        for ctrl_ids in rand_groups:
            d, _ = ablate_group(
                backbone, head_model, sae, layer, mu, sigma,
                fid_x, fid_l, fid_base, fid_truths,
                ctrl_ids, replacement, device, batch_size,
            )
            d_sae = d - sae_delta
            for s in report_subsets:
                mask = subset_masks.get(s)
                if mask is not None and mask.sum() > 0:
                    rand_deltas[s].append(float(np.mean(d_sae[mask])))
        all_rows.extend(_control_aggregation_rows(group_name, latent_ids, "random_control_mean",
                                                 rand_deltas, report_subsets, baseline_err, subset_masks, sae_delta))

        # Matched-firing-rate control groups
        print(f"  [family]   running {n_matched} matched-firing-rate control groups...")
        matched_groups = select_control_groups(z_full, latent_ids, n_matched, mode="matched_firing_rate", rng_seed=ctrl_seed)
        matched_deltas: dict[str, list[float]] = {s: [] for s in report_subsets}
        for ctrl_ids in matched_groups:
            d, _ = ablate_group(
                backbone, head_model, sae, layer, mu, sigma,
                fid_x, fid_l, fid_base, fid_truths,
                ctrl_ids, replacement, device, batch_size,
            )
            d_sae = d - sae_delta
            for s in report_subsets:
                mask = subset_masks.get(s)
                if mask is not None and mask.sum() > 0:
                    matched_deltas[s].append(float(np.mean(d_sae[mask])))
        all_rows.extend(_control_aggregation_rows(group_name, latent_ids, "matched_control_mean",
                                                 matched_deltas, report_subsets, baseline_err, subset_masks, sae_delta))

        # Summary row for this group
        all_rows.append(_group_summary_row(
            group_name, latent_ids, grp_delta, sae_delta,
            rand_deltas, matched_deltas,
            positive_name, negative_name, subset_masks, fid_x.shape[0],
        ))

    return all_rows


def _control_aggregation_rows(
    group_name: str,
    group_latents: list[int],
    ablation_type: str,
    ctrl_deltas_sae: dict[str, list[float]],
    report_subsets: list[str],
    baseline_err: np.ndarray,
    subset_masks: dict[str, np.ndarray],
    sae_delta: np.ndarray,
) -> list[dict[str, Any]]:
    """Summarise control group results as mean ± std across control group means."""
    rows = []
    for subset_key in report_subsets:
        mask = subset_masks.get(subset_key)
        vals = ctrl_deltas_sae.get(subset_key, [])
        n = int(mask.sum()) if mask is not None else 0
        if not vals or n == 0:
            rows.append({
                "group_name": group_name,
                "group_latents": ",".join(map(str, group_latents)),
                "group_size": len(group_latents),
                "ablation_type": ablation_type,
                "subset": subset_key,
                "n_events": n,
                "mean_baseline_err": float(np.mean(baseline_err[mask])) if n > 0 else float("nan"),
                "mean_delta_original": float("nan"),
                "ci_low_delta_original": float("nan"),
                "ci_high_delta_original": float("nan"),
                "mean_delta_sae": float("nan"),
                "ci_low_delta_sae": float("nan"),
                "ci_high_delta_sae": float("nan"),
                "mean_shift": float("nan"),
            })
            continue
        arr = np.array(vals)
        rows.append({
            "group_name": group_name,
            "group_latents": ",".join(map(str, group_latents)),
            "group_size": len(group_latents),
            "ablation_type": ablation_type,
            "subset": subset_key,
            "n_events": n,
            "mean_baseline_err": float(np.mean(baseline_err[mask])),
            "mean_delta_original": float("nan"),
            "ci_low_delta_original": float("nan"),
            "ci_high_delta_original": float("nan"),
            "mean_delta_sae": float(arr.mean()),
            "ci_low_delta_sae": float(arr.mean() - arr.std()),
            "ci_high_delta_sae": float(arr.mean() + arr.std()),
            "mean_shift": float("nan"),
        })
    return rows


def _group_summary_row(
    group_name: str,
    latent_ids: list[int],
    grp_delta: np.ndarray,
    sae_delta: np.ndarray,
    rand_deltas: dict[str, list[float]],
    matched_deltas: dict[str, list[float]],
    positive_name: str,
    negative_name: str,
    subset_masks: dict[str, np.ndarray],
    n_total: int,
) -> dict[str, Any]:
    """Determine pass/fail for this group and build summary row."""
    pos_mask = subset_masks.get(positive_name, np.zeros(len(grp_delta), dtype=bool))
    neg_mask = subset_masks.get(negative_name, np.zeros(len(grp_delta), dtype=bool))

    grp_delta_sae = grp_delta - sae_delta
    target_clean = float(np.mean(grp_delta_sae[pos_mask])) if pos_mask.sum() > 0 else float("nan")
    target_aux = float(np.mean(grp_delta_sae[neg_mask])) if neg_mask.sum() > 0 else float("nan")

    matched_clean_vals = matched_deltas.get(positive_name, [])
    mean_matched_clean = float(np.mean(matched_clean_vals)) if matched_clean_vals else float("nan")

    passed = (
        np.isfinite(target_clean)
        and np.isfinite(target_aux)
        and np.isfinite(mean_matched_clean)
        and target_clean > target_aux
        and target_clean > mean_matched_clean
    )
    status = "passed" if passed else "failed"
    message = (
        f"group={group_name} target_delta_sae_clean={target_clean:.4f}, "
        f"target_delta_sae_aux={target_aux:.4f}, "
        f"mean_matched_ctrl_sae_clean={mean_matched_clean:.4f}. "
        + (
            "Group removal selectively disrupts clean-readout events."
            if passed
            else "Group removal does not show selective disruption of clean-readout events."
        )
    )
    return {
        "group_name": group_name,
        "group_latents": ",".join(map(str, latent_ids)),
        "group_size": len(latent_ids),
        "ablation_type": "summary",
        "subset": "summary",
        "n_events": n_total,
        "mean_baseline_err": float("nan"),
        "mean_delta_original": float("nan"),
        "ci_low_delta_original": float("nan"),
        "ci_high_delta_original": float("nan"),
        "mean_delta_sae": target_clean,
        "ci_low_delta_sae": float("nan"),
        "ci_high_delta_sae": float("nan"),
        "mean_shift": float("nan"),
        "status": status,
        "message": message,
    }


def run_latent_ablation(
    backbone: torch.nn.Module,
    head_model: torch.nn.Module,
    sae: Any,
    layer: int,
    mu: torch.Tensor,
    sigma: torch.Tensor,
    fid_x: torch.Tensor,
    fid_l: torch.Tensor,
    fid_truths: torch.Tensor,
    fid_base: torch.Tensor,
    z_full: np.ndarray,
    latent_id: int,
    replacement: str,
    control_latents_cfg: dict[str, Any],
    fid_aux_metrics: dict[str, np.ndarray],
    cfg: dict[str, Any],
    device: torch.device,
    batch_size: int = 256,
) -> list[dict[str, Any]]:
    """Remove target latent and control latents; return per-(latent, subset) rows.

    The final element in the returned list is a summary row with a `status` key
    of 'passed' or 'failed' used by the interpretation-label logic in reports.py.
    """
    causal_cfg = cfg.get("causal_ablation", {})
    report_subsets: list[str] = causal_cfg.get(
        "report_subsets", ["all_events"]
    )
    positive_name: str = cfg["positive_class"]["name"]
    negative_name: str = cfg["negative_class"]["name"]
    positive_cuts: dict[str, Any] = cfg["positive_class"]["cuts"]
    negative_cuts: dict[str, Any] = cfg["negative_class"]["cuts"]

    n_controls: int = int(control_latents_cfg.get("n", 20))
    mode: str = str(control_latents_cfg.get("mode", "matched_firing_rate"))
    control_ids = select_control_latents(z_full, latent_id, n_controls, mode)

    all_rows: list[dict[str, Any]] = []

    # --- remove target latent ---
    delta_t, shift_t = ablate_latent(
        backbone, head_model, sae, layer, mu, sigma,
        fid_x, fid_l, fid_base, fid_truths,
        latent_id, replacement, device, batch_size,
    )
    all_rows.extend(
        _subset_rows(
            ablated_latent_id=latent_id,
            ablation_type="target",
            delta_ang_err=delta_t,
            prediction_shift=shift_t,
            fid_base=fid_base,
            fid_truths=fid_truths,
            fid_aux_metrics=fid_aux_metrics,
            subset_cfg={},
            report_subsets=report_subsets,
            positive_name=positive_name,
            negative_name=negative_name,
            positive_cuts=positive_cuts,
            negative_cuts=negative_cuts,
        )
    )

    # --- remove control latents ---
    control_deltas_clean: list[float] = []
    for ctrl_id in control_ids:
        delta_c, shift_c = ablate_latent(
            backbone, head_model, sae, layer, mu, sigma,
            fid_x, fid_l, fid_base, fid_truths,
            ctrl_id, replacement, device, batch_size,
        )
        ctrl_rows = _subset_rows(
            ablated_latent_id=ctrl_id,
            ablation_type="control",
            delta_ang_err=delta_c,
            prediction_shift=shift_c,
            fid_base=fid_base,
            fid_truths=fid_truths,
            fid_aux_metrics=fid_aux_metrics,
            subset_cfg={},
            report_subsets=report_subsets,
            positive_name=positive_name,
            negative_name=negative_name,
            positive_cuts=positive_cuts,
            negative_cuts=negative_cuts,
        )
        all_rows.extend(ctrl_rows)
        clean_row = next(
            (r for r in ctrl_rows if r["subset"] == positive_name), None
        )
        if clean_row is not None:
            v = clean_row["mean_delta_ang_err"]
            if np.isfinite(v):
                control_deltas_clean.append(v)

    # --- summary row ---
    target_clean_row = next(
        (r for r in all_rows if r["ablated_latent"] == latent_id and r["subset"] == positive_name),
        None,
    )
    target_aux_row = next(
        (r for r in all_rows if r["ablated_latent"] == latent_id and r["subset"] == negative_name),
        None,
    )
    target_delta_clean = float(target_clean_row["mean_delta_ang_err"]) if target_clean_row else float("nan")
    target_delta_aux = float(target_aux_row["mean_delta_ang_err"]) if target_aux_row else float("nan")
    mean_ctrl_delta_clean = float(np.mean(control_deltas_clean)) if control_deltas_clean else float("nan")

    # Passes if: removing latent_id disrupts clean events more than controls do,
    # AND disrupts clean events more than auxiliary-dominated events.
    passed = (
        np.isfinite(target_delta_clean)
        and np.isfinite(mean_ctrl_delta_clean)
        and np.isfinite(target_delta_aux)
        and target_delta_clean > mean_ctrl_delta_clean
        and target_delta_clean > target_delta_aux
    )
    status = "passed" if passed else "failed"
    message = (
        f"target_delta_clean={target_delta_clean:.4f}, "
        f"mean_ctrl_delta_clean={mean_ctrl_delta_clean:.4f}, "
        f"target_delta_aux={target_delta_aux:.4f}. "
        + (
            "Latent removal selectively disrupts clean/readout events over controls and auxiliary-dominated events."
            if passed
            else "Latent removal does not show selective disruption of clean/readout events."
        )
    )
    all_rows.append({
        "ablated_latent": int(latent_id),
        "ablation_type": "summary",
        "subset": "summary",
        "n_events": int(fid_x.shape[0]),
        "mean_baseline_ang_err": float("nan"),
        "mean_ablated_ang_err": float("nan"),
        "mean_delta_ang_err": target_delta_clean,
        "mean_prediction_shift": float("nan"),
        "status": status,
        "message": message,
    })
    return all_rows
