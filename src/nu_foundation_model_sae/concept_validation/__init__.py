"""Utilities for post-training SAE concept validation.

The concept-validation workflow has two steps:

1. association step / candidate ranking: rank latents for a cut-defined concept;
2. matched-control validation: test selected candidate latents for robustness and
   causal relevance (removal and intervention tests).
"""

