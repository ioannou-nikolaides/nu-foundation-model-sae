import math

import numpy as np

from nu_foundation_model_sae.concept_validation.metrics import (
    auroc_from_scores,
    enrichment_at_top,
    top_mask,
)


def test_auroc_from_scores_handles_perfect_and_reversed_rankings() -> None:
    labels = np.array([False, False, True, True])

    assert auroc_from_scores(labels, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert auroc_from_scores(labels, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_auroc_from_scores_returns_nan_for_single_class() -> None:
    value = auroc_from_scores(np.array([True, True]), np.array([0.1, 0.2]))

    assert math.isnan(value)


def test_top_mask_and_enrichment_at_top() -> None:
    scores = np.array([0.1, 0.2, 0.3, 0.9])
    positive = np.array([False, False, True, True])

    assert top_mask(scores, 0.25).tolist() == [False, False, False, True]
    rate, enrichment = enrichment_at_top(scores, positive, 0.25)

    assert rate == 1.0
    assert enrichment == 2.0
