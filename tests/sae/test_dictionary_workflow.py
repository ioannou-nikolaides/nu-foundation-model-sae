"""Synthetic end-to-end smoke test that does NOT need the PolarBERT model or
the IceCube data. Catches integration breakage across the package boundary."""

import json
from pathlib import Path

import pytest

from nu_foundation_model_sae.experiments import run_grid


@pytest.fixture()
def tmp_outdir(tmp_path: Path) -> Path:
    return tmp_path / "smoke"


def test_run_grid_smoke(tmp_outdir: Path) -> None:
    cfg = {
        "device": "cpu",
        "paths": {"output_dir": str(tmp_outdir), "timestamp_subdir": False},
        "activations": {"n_batches": 1, "data_batch_size": 8, "val_frac": 0.2},
        "sae": {
            "layers": [1], "k_values": [4], "expansion_values": [2.0],
            "lr_values": [3.0e-4], "seeds": [0],
            "sae_mode": "batchtopk",
            "aux_k": 16, "aux_coef": 0.03125, "dead_steps_threshold": 4,
            "encoder_init_decoder": True,
        },
        "training": {
            "epochs": 4, "sae_batch_size": 64, "weight_decay": 0.0, "adam_beta1": 0.0,
            "log_interval": 0,
        },
        "fidelity": {"enabled": False},
        "physics_targets": ["direction_xyz"],
        "objective": {
            "min_r2_raw": -10, "min_r2_norm": -10,
            "min_alive_gt_1pct": 0, "min_alive_frac": 0.0,
            "min_effective_alive_latents": 0.0, "min_topk_saturated_frac": 0.0,
        },
        "smoke": {"enabled": True, "samples": 128, "dim": 32, "activation_seed": 123},
    }
    out = run_grid(cfg)
    assert (out / "best_run.json").exists()
    assert (out / "results.csv").exists()
    best = json.loads((out / "best_run.json").read_text())
    assert "val_r2_raw" in best
