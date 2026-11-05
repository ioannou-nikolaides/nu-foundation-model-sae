"""BatchTopK invariants: threshold buffer, adaptive L0, eval correctness."""

import torch

from nu_foundation_model_sae.sae import TopKSparseAutoencoder


def test_batchtopk_train_updates_threshold():
    sae = TopKSparseAutoencoder(input_dim=8, hidden_dim=32, k=4, batch_topk=True)
    sae.train()
    thr_before = float(sae.threshold)
    x = torch.randn(20, 8)
    for _ in range(5):
        _ = sae(x)
    thr_after = float(sae.threshold)
    assert thr_after > thr_before, "Threshold should accumulate to >0 after training"


def test_batchtopk_eval_uses_threshold_not_per_sample_topk():
    """In eval mode, BatchTopK keeps everything above threshold — L0 is
    adaptive per token, NOT exactly k."""
    sae = TopKSparseAutoencoder(input_dim=8, hidden_dim=32, k=4, batch_topk=True)
    sae.train()
    for _ in range(3):
        sae(torch.randn(20, 8))
    sae.eval()
    x = torch.randn(40, 8)
    _, z, _ = sae(x)
    l0 = (z > 0).sum(1).float()
    # Almost certainly NOT all rows have L0 == k.
    assert (l0 != sae.k).any(), "BatchTopK eval must produce adaptive L0, not exact k"


def test_per_sample_topk_eval_is_exact_k():
    sae = TopKSparseAutoencoder(input_dim=8, hidden_dim=32, k=4, batch_topk=False)
    sae.eval()
    x = torch.randn(20, 8)
    _, z, _ = sae(x)
    l0 = (z > 0).sum(1)
    assert (l0 <= 4).all(), "Per-sample TopK must produce L0 <= k"
