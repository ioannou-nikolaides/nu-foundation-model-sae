# PolarBERT sparse-dictionary companion

Code and reproducibility inputs for [Finding and using interpretable latents in a neutrino foundation model with sparse autoencoders](https://arxiv.org/abs/2608.26090).

## Install and data

```bash
python -m pip install -e '.[dev,model]'
export NFM_ARTIFACT_ROOT=/path/to/nfm-sae-artifacts
export POLARBERT_CHECKPOINT="$NFM_ARTIFACT_ROOT/polarbert/finetuned.ckpt"
export POLARBERT_PRETRAINED_CHECKPOINT="$NFM_ARTIFACT_ROOT/polarbert/pretrained.ckpt"
export POLARBERT_DATA_DIR=/path/to/icecube-data
export ICECUBE_SENSOR_GEOMETRY=/path/to/sensor_geometry.csv
```

Download the public IceCube data separately. The trained artefacts (checkpoints, dictionaries, uncertainty head, cached inputs) are archived on Zenodo: [10.5281/zenodo.23986789](https://doi.org/10.5281/zenodo.23986789). Unzip the archive, then `export NFM_ARTIFACT_ROOT=<unzipped folder>`. PolarBERT is pinned to commit [`4969a6fb65cfcd70d46fb0335fbe95f6cc52f9ff`](https://github.com/timinar/PolarBERT/commit/4969a6fb65cfcd70d46fb0335fbe95f6cc52f9ff). All generated outputs are written under `$NFM_ARTIFACT_ROOT/reproduced`.

### Archive layout

```
polarbert/{pretrained,finetuned}.ckpt            PolarBERT checkpoints
sae/layer8_seed{1,2,3,4}.pt                      layer-8 dictionaries (seed 1 = reference dictionary)
sae/layer2.pt, sae/layer3.pt                     dictionaries for layers 2 and 3
functional_sae/layer8_output_preserving.pt       output-preserving (functionally trained) dictionary
uncertainty_head/mlp.pt                          trained uncertainty head
uncertainty_head/inputs_{concept_dev,concept_test,causal_test}.npz   uncertainty-head inputs
activations/layer8_{concept_dev,concept_test}.pt cached layer-8 activations
```

## Ordered reproduction commands

Run commands from the repository root. Costs are approximate and exclude supplied activation caches and checkpoints.

```bash
# Tables 1--2: splits, SAE training, intrinsic selection (1 GPU, 8--20 h)
python -m experiments.sae.prepare_splits --config experiments/sae/configs/dictionary_selection.yaml
python -m experiments.sae.train_dictionary --config experiments/sae/configs/reference_dictionary.yaml
python -m experiments.sae.select_auxk_hyperparameters --config experiments/sae/configs/auxk_selection.yaml

# Section 3 atlas, PC10, probes, depth, and dictionary robustness (1 GPU, 6--12 h)
python -m experiments.atlas.validate_readouts --config experiments/atlas/configs/concepts/clean_vs_auxiliary_dominated.yaml
python -m experiments.atlas.validate_readouts --config experiments/atlas/configs/concepts/auxiliary_dominated_vs_clean.yaml
python -m experiments.atlas.compute_response_profiles --config experiments/atlas/configs/profiles/response_profiles.yaml
for s in 2 3 4; do  # per-seed response profiles, read by the brightness-support replication configs
  python -m experiments.atlas.compute_response_profiles --config experiments/atlas/configs/profiles/response_profiles.yaml \
    --sae-checkpoint "$NFM_ARTIFACT_ROOT/sae/layer8_seed$s.pt" \
    --output-dir "$NFM_ARTIFACT_ROOT/reproduced/atlas/response_profiles/dictionary_seed_$s"
done
python -m experiments.atlas.compare_pca_and_sparse_readouts --config experiments/atlas/configs/pca_comparison.yaml
python -m experiments.atlas.morphology_probes --config experiments/atlas/configs/profiles/morphology_probe.yaml
python -m experiments.atlas.validate_depth_readout --config experiments/atlas/configs/concepts/depth_layer_2.yaml

# Section 4 direction-head and functional-dictionary analyses (1 GPU, 4--12 h)
python -m experiments.direction_head.removal_writing_dose --config experiments/direction_head/configs/removal_writing.yaml
python -m experiments.direction_head.compute_head_aligned_sensitivity --config experiments/direction_head/configs/head_aligned_sensitivity.yaml
python -m experiments.functionally_trained_dictionaries.train_dictionary --config experiments/functionally_trained_dictionaries/configs/functionally_preserving_dictionary.yaml

# Uncertainty head, Table 16, and event-selection numbers (1 GPU, 4--10 h)
python -m experiments.uncertainty_head.train_and_intervene_uncertainty_head --config experiments/uncertainty_head/configs/uncertainty_head.yaml --output-dir "$NFM_ARTIFACT_ROOT/reproduced/uncertainty_head"
python -m experiments.uncertainty_head.replicate_interventions --help
python -m experiments.uncertainty_head.replicate_dose_response --help
python -m experiments.event_selection.evaluate_selection --config experiments/event_selection/config.yaml

# Light checks (CPU, under one minute)
pytest -q
```

The supplied artifacts permit analysis reproduction without recomputing the expensive backbone activations. Training commands are included for method reproduction; use the matching cached inputs when available.
