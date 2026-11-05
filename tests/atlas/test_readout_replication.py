import numpy as np

from experiments.atlas.replicate_readouts_across_dictionaries import cosine_best


def test_cosine_best_finds_matching_decoder_column():
    seed1 = np.eye(4, 3)
    other = np.array(
        [
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=float,
    )

    idx, cos = cosine_best(other, seed1, seed1_latent=0)

    assert idx == 2
    assert cos == 1.0
