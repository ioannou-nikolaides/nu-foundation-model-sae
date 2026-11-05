import csv

import numpy as np

from experiments.atlas.replicate_brightness_readout import (
    PRESPECIFIED_CRITERIA,
    SUMMARY_HEADER,
    readout_criterion_passes,
    top1_enrichment,
    write_summary_csv,
)


def test_readout_criterion_passes_only_when_all_frozen_criterions_pass():
    assert readout_criterion_passes(0.80, 0.70, 4.0, PRESPECIFIED_CRITERIA) is True

    assert readout_criterion_passes(0.74, 0.70, 4.0, PRESPECIFIED_CRITERIA) is False
    assert readout_criterion_passes(0.80, 0.64, 4.0, PRESPECIFIED_CRITERIA) is False
    assert readout_criterion_passes(0.80, 0.70, 2.99, PRESPECIFIED_CRITERIA) is False


def test_top1_enrichment_on_synthetic_ranking():
    scores = np.arange(100, dtype=np.float64)
    positive = np.zeros(100, dtype=bool)
    positive[[0, 1, 2, 3, 99]] = True

    # Base positive rate is 5/100. The top 1% contains only index 99, so the
    # top-bin positive rate is 1.0 and enrichment is 1.0 / 0.05 = 20x.
    assert top1_enrichment(scores, positive) == 20.0


def test_summary_csv_header_matches_driver(tmp_path):
    path = tmp_path / "summary.csv"
    write_summary_csv(path, [])

    with path.open(newline="") as f:
        reader = csv.reader(f)
        header = next(reader)

    assert header == SUMMARY_HEADER
