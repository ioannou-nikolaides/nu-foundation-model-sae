"""Reusable candidate read-out validation pipeline (matched-control validation).

The library is latent-agnostic: latent ids, concept cuts, controls, and output
paths come from experiment configs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .artifact_checks import binned_rows, prespecified_value_rows, top_event_rows, variable_relationship_rows
from .cuts import mask_from_cuts
from .interventions import run_latent_ablation
from .matching import matched_control_rows, matching_schemes
from .metrics import association_metrics, bootstrap_confidence_intervals
from .plots import scatter_artifact_plots, top_event_histograms
from .reports import write_csv, write_json, write_summary


def class_masks(metrics: dict[str, np.ndarray], cfg: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    positive = mask_from_cuts(metrics, cfg["positive_class"]["cuts"])
    negative = mask_from_cuts(metrics, cfg["negative_class"]["cuts"])
    return positive, negative


def causal_ablation_not_requested(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    causal_cfg = cfg.get("causal_ablation", {})
    if not causal_cfg.get("enabled", False):
        return [{"status": "not_requested", "message": "causal_ablation.enabled is false"}]
    return [{
        "status": "not_requested",
        "message": (
            "Model-forward SAE latent intervention requires a fine-tuned checkpoint with a "
            "directional head. Load the runner with a fine-tuned checkpoint to enable causal "
            "removal. Expected interface: run_latent_ablation(backbone, head_model, sae, layer, "
            "mu, sigma, fid_x, fid_l, fid_truths, fid_base, z_full, latent_id, replacement, "
            "control_latents_cfg, fid_aux_metrics, cfg, device) returning angular-error and "
            "prediction-shift tables for clean, auxiliary-dominated, and all-event subsets."
        ),
        "latent_id": int(causal_cfg.get("latent_id", cfg["latent_id"])),
        "replacement": causal_cfg.get("replacement", "zero"),
    }]


def _run_causal_step(
    cfg: dict[str, Any],
    model_components: dict[str, Any] | None,
    z: np.ndarray,
) -> list[dict[str, Any]]:
    """Dispatch to the actual latent removal or return an informative not_requested stub."""
    causal_cfg = cfg.get("causal_ablation", {})
    if not causal_cfg.get("enabled", False):
        return [{"status": "not_requested", "message": "causal_ablation.enabled is false"}]
    if model_components is None or model_components.get("head_model") is None:
        return causal_ablation_not_requested(cfg)

    import torch
    return run_latent_ablation(
        backbone=model_components["backbone"],
        head_model=model_components["head_model"],
        sae=model_components["sae"],
        layer=int(model_components["layer"]),
        mu=model_components["mu"],
        sigma=model_components["sigma"],
        fid_x=model_components["fid_x"],
        fid_l=model_components["fid_l"],
        fid_truths=model_components["fid_truths"],
        fid_base=model_components["fid_base"],
        z_full=model_components.get("z_full", z),
        latent_id=int(cfg["latent_id"]),
        replacement=causal_cfg.get("replacement", "zero"),
        control_latents_cfg=causal_cfg.get("control_latents", {}),
        fid_aux_metrics=model_components["fid_aux_metrics"],
        cfg=cfg,
        device=model_components["device"],
        batch_size=int(model_components.get("batch_size", 256)),
    )


def validate_feature_arrays(
    z: np.ndarray,
    metrics: dict[str, np.ndarray],
    cfg: dict[str, Any],
    out_dir: Path,
    model_components: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run association, artifact, matching, top-event, and bootstrap checks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    latent_id = int(cfg["latent_id"])
    if latent_id < 0 or latent_id >= z.shape[1]:
        raise ValueError(f"latent_id={latent_id} out of range for z shape {z.shape}")

    scores = z[:, latent_id]
    positive, negative = class_masks(metrics, cfg)
    quantiles = [0.01, 0.05, 0.10]

    association = association_metrics(scores, positive, negative, quantiles)
    association_row = {
        "latent_id": latent_id,
        "concept_name": cfg["concept_name"],
        "positive_class": cfg["positive_class"]["name"],
        "negative_class": cfg["negative_class"]["name"],
        **{k: v for k, v in association.items() if not isinstance(v, dict)},
    }
    write_csv(out_dir / "association.csv", [association_row])

    artifact_cfg = cfg.get("artifact_checks", {})
    variables = list(artifact_cfg.get("variables", []))
    artifact_rows = variable_relationship_rows(scores, metrics, variables)
    write_csv(out_dir / "artifact_variable_checks.csv", artifact_rows)

    prespecified_rows = []
    if "n_pulses" in metrics:
        prespecified_rows = prespecified_value_rows(
            scores=scores,
            positive=positive,
            negative=negative,
            metric_values=metrics["n_pulses"],
            prespecified_values=list(artifact_cfg.get("prespecified_length_checks", [])),
            metric_name="n_pulses",
        )
    write_csv(out_dir / "prespecified_length_checks.csv", prespecified_rows)

    pulse_bin_rows = []
    if "n_pulses" in metrics:
        pulse_bin_rows = binned_rows(
            scores=scores,
            positive=positive,
            negative=negative,
            metric_values=metrics["n_pulses"],
            bins=list(artifact_cfg.get("n_pulses_bins", [])),
            metric_name="n_pulses",
        )
    write_csv(out_dir / "n_pulses_bin_checks.csv", pulse_bin_rows)

    controls_cfg = cfg.get("controls", {})
    schemes = matching_schemes(
        required=controls_cfg.get("match_on", []),
        optional=controls_cfg.get("optional_match_on", []),
    )
    matched_rows = matched_control_rows(
        scores=scores,
        positive=positive,
        negative=negative,
        metrics=metrics,
        schemes=schemes,
        bins=int(controls_cfg.get("quantile_bins", 8)),
        min_per_class=int(controls_cfg.get("min_per_class_per_bin", 5)),
        random_seed=int(controls_cfg.get("random_seed", 123)),
        min_auroc=float(cfg.get("thresholds", {}).get("min_survival_auroc", 0.75)),
        quantiles=quantiles,
    )
    write_csv(out_dir / "matched_controls.csv", matched_rows)

    top_variables = [
        "f_aux",
        "q_aux",
        "n_pulses",
        "total_charge",
        "zenith",
        "azimuth",
        "angular_error",
        "n_aux",
        "n_non_aux",
    ]
    for top_k in cfg.get("top_event_inspection", {}).get("top_k", [50, 100]):
        rows = top_event_rows(scores, metrics, latent_id, int(top_k), top_variables)
        write_csv(out_dir / f"top_events_top{int(top_k)}.csv", rows)

    bootstrap_cfg = cfg.get("bootstrap", {})
    if bootstrap_cfg.get("enabled", False):
        bootstrap_rows = bootstrap_confidence_intervals(
            scores=scores,
            positive=positive,
            negative=negative,
            n_bootstrap=int(bootstrap_cfg.get("n_bootstrap", 1000)),
            random_seed=int(bootstrap_cfg.get("random_seed", 123)),
            quantiles=quantiles,
        )
    else:
        bootstrap_rows = []
    write_csv(out_dir / "bootstrap_confidence_intervals.csv", bootstrap_rows)

    causal_rows = _run_causal_step(cfg, model_components, z)
    write_csv(out_dir / "causal_ablation.csv", causal_rows)

    if cfg.get("plots", {}).get("enabled", True):
        plot_dir = out_dir / "plots"
        scatter_artifact_plots(plot_dir, scores, metrics, variables, latent_id)
        for top_k in cfg.get("top_event_inspection", {}).get("top_k", [50, 100]):
            top_event_histograms(
                plot_dir,
                scores,
                metrics,
                ["f_aux", "q_aux", "n_pulses", "total_charge"],
                latent_id,
                int(top_k),
            )

    label = write_summary(
        out_dir=out_dir,
        cfg=cfg,
        association=association,
        matched_rows=matched_rows,
        artifact_rows=artifact_rows,
        prespecified_rows=prespecified_rows,
        binned_rows=pulse_bin_rows,
        bootstrap_rows=bootstrap_rows,
        causal_rows=causal_rows,
    )
    result = {
        "latent_id": latent_id,
        "interpretation_label": label,
        "association": association,
        "matched_controls": matched_rows,
        "prespecified_length_checks": prespecified_rows,
        "n_pulses_bin_checks": pulse_bin_rows,
        "causal_ablation": causal_rows,
    }
    write_json(out_dir / "validation_results.json", result)
    return result
