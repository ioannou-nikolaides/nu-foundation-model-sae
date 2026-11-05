"""Mechanistic interpretability for PolarBERT via Sparse Autoencoders.

Top-level names are loaded lazily so NumPy-only utility modules can be imported
without importing the full PolarBERT/fidelity stack.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("nu-foundation-model-sae")
except PackageNotFoundError:  # editable install before pyproject is built
    __version__ = "0.1.0+dev"

_LAZY_EXPORTS = {
    "TopKSparseAutoencoder": ("sae", "TopKSparseAutoencoder"),
    "train_topk_sae": ("train", "train_topk_sae"),
    "EvalMetrics": ("eval", "EvalMetrics"),
    "evaluate_topk_sae": ("eval", "evaluate_topk_sae"),
    "ActivationCache": ("data", "ActivationCache"),
    "collect_cls_activations": ("data", "collect_cls_activations"),
    "normalize_from_train": ("data", "normalize_from_train"),
    "split_train_val": ("data", "split_train_val"),
    "synthetic_activations": ("data", "synthetic_activations"),
    "angular_error_deg": ("fidelity", "angular_error_deg"),
    "build_directional_head": ("fidelity", "build_directional_head"),
    "collect_fidelity_set": ("fidelity", "collect_fidelity_set"),
    "fidelity_metrics": ("fidelity", "fidelity_metrics"),
    "build_physics_target_matrix": ("physics", "build_physics_target_matrix"),
    "physics_correlation_summary": ("physics", "physics_correlation_summary"),
    "residual_layer_label": ("physics", "residual_layer_label"),
    "DEFAULT_OBJECTIVE": ("objective", "DEFAULT_OBJECTIVE"),
    "annotate_objective_fields": ("objective", "annotate_objective_fields"),
    "choose_best_row": ("objective", "choose_best_row"),
    "objective_constraints": ("objective", "objective_constraints"),
    "write_rows_csv": ("objective", "write_rows_csv"),
    "load_checkpoint_state": ("io", "load_checkpoint_state"),
    "load_config": ("io", "load_config"),
    "load_polarbert_model": ("io", "load_polarbert_model"),
    "set_seed": ("io", "set_seed"),
}


def __getattr__(name: str):
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    module = __import__(f"{__name__}.{module_name}", fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value


__all__ = [
    "TopKSparseAutoencoder",
    "train_topk_sae",
    "EvalMetrics", "evaluate_topk_sae",
    "ActivationCache", "collect_cls_activations", "normalize_from_train",
    "split_train_val", "synthetic_activations",
    "angular_error_deg", "build_directional_head", "collect_fidelity_set", "fidelity_metrics",
    "build_physics_target_matrix", "physics_correlation_summary", "residual_layer_label",
    "DEFAULT_OBJECTIVE", "annotate_objective_fields", "choose_best_row",
    "objective_constraints", "write_rows_csv",
    "load_checkpoint_state", "load_config", "load_polarbert_model", "set_seed",
]
