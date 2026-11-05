"""Canonical paper-grade event splits over the IceCube dataset.

SAE training and concept evaluation must use *disjoint* events. The memmapped
``IceCubeDataset`` confines every drawn event to ``[start, end)`` (its
``__iter__`` asserts ``idx >= start`` and ``idx + batch_size <= end`` and only
shuffles order *within* that window), so a partition of the event index range
into disjoint windows yields guaranteed-disjoint splits with no per-event
bookkeeping.

This module is the single source of truth for those windows. Every config
references a split *by name*; code resolves the name to a ``(start, end)``
event-index window here. ``validate_splits`` runs at import so a bad edit fails
fast.

Splits (over the 1,000,000-event ``finetuning_1M_601_605`` dataset):

    sae_train               [0,        750_000)   750k  -> SAE weights only
    sae_reconstruction_val  [750_000,  850_000)   100k  -> recon/sparsity/fidelity monitoring
    concept_dev             [850_000,  920_000)    70k  -> discover/rank candidate latents
    concept_test            [920_000,  980_000)    60k  -> final reported AUROC/enrichment
    causal_test             [980_000, 1_000_000)   20k  -> causal ablation / intervention
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Tuple

TOTAL_EVENTS = 1_000_000

# name -> (start, end) event-index window, half-open [start, end).
SPLITS: Dict[str, Tuple[int, int]] = {
    "sae_train": (0, 750_000),
    "sae_reconstruction_val": (750_000, 850_000),
    "concept_dev": (850_000, 920_000),
    "concept_test": (920_000, 980_000),
    "causal_test": (980_000, 1_000_000),
}


def resolve_split(name: str) -> Tuple[int, int]:
    """Map a split name to its ``(start, end)`` event-index window."""
    try:
        return SPLITS[name]
    except KeyError:
        raise KeyError(
            f"Unknown split {name!r}. Valid splits: {sorted(SPLITS)}"
        ) from None


def validate_splits(splits: Dict[str, Tuple[int, int]] = SPLITS,
                    total: int = TOTAL_EVENTS) -> None:
    """Assert every window is in-bounds and that no two windows overlap."""
    for name, (start, end) in splits.items():
        if not (0 <= start < end <= total):
            raise ValueError(
                f"Split {name!r} window ({start}, {end}) out of bounds "
                f"for total={total}"
            )
    ordered = sorted(splits.items(), key=lambda kv: kv[1][0])
    for (a_name, (_a_s, a_e)), (b_name, (b_s, _b_e)) in zip(ordered, ordered[1:]):
        if a_e > b_s:
            raise ValueError(
                f"Splits {a_name!r} and {b_name!r} overlap: "
                f"{a_e} > {b_s}"
            )


def effective_window_size(start: int, end: int, batch_size: int) -> int:
    """Conservative event count actually retrievable from a window.

    ``IceCubeDataset`` applies a random within-batch offset and drops the tail
    remainder, so a single pass yields ``((end - start) // batch_size - 1)``
    full batches (matches ``IceCubeDataset.__len__``). Use this for logging and
    to cap ``n_events`` requests so a finite window never loops forever.
    """
    n_batches = (end - start) // batch_size - 1
    return max(0, n_batches) * batch_size


def split_data_hash(data_dir: Path | str) -> str:
    """Short stable hash of the resolved data directory, for cache keys."""
    digest = hashlib.sha1(str(Path(data_dir)).encode("utf-8")).hexdigest()
    return digest[:12]


# Fail fast on a malformed edit to SPLITS.
validate_splits()
