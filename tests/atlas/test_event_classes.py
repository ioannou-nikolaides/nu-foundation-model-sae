import numpy as np

from nu_foundation_model_sae.concept_validation.cuts import concept_masks, mask_from_cuts


def test_mask_from_cuts_combines_min_and_max() -> None:
    metrics = {
        "f_aux": np.array([0.0, 0.1, 0.6, 0.9]),
        "q_aux": np.array([0.0, 0.2, 0.7, 0.95]),
    }
    mask = mask_from_cuts(metrics, {"f_aux_min": 0.5, "q_aux_min": 0.8})
    assert mask.tolist() == [False, False, False, True]


def test_concept_masks_returns_named_positive_negative_masks() -> None:
    metrics = {
        "f_aux": np.array([0.0, 0.02, 0.81, 0.9]),
        "q_aux": np.array([0.0, 0.04, 0.7, 0.95]),
    }
    pos_name, neg_name, pos, neg = concept_masks(
        metrics,
        {
            "positive": {"name": "clean", "f_aux_max": 0.05, "q_aux_max": 0.05},
            "negative": {"name": "auxiliary_dominated", "f_aux_min": 0.8},
        },
    )
    assert pos_name == "clean"
    assert neg_name == "auxiliary_dominated"
    assert pos.tolist() == [True, True, False, False]
    assert neg.tolist() == [False, False, True, True]

