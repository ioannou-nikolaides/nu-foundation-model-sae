"""Utilities for post-training SAE concept validation.

The concept-validation workflow has two steps:

1. concept isolation: rank latents for a cut-defined concept;
2. feature validation: test selected candidate latents for robustness and
   causal relevance.
"""

