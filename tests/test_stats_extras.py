from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from stats import paired_bootstrap_macro_f1, pairwise_comparisons


def test_paired_bootstrap_reports_iid_and_stratified():
    rng = np.random.default_rng(0)
    n, c = 240, 4
    y = rng.integers(0, c, n)
    probs_a = np.eye(c)[y]                                  # perfect
    probs_b = np.eye(c)[rng.integers(0, c, n)]             # noisy
    out = paired_bootstrap_macro_f1(y, probs_a, probs_b, n_bootstrap=300)
    assert out["difference"] > 0
    for key in ("ci_low", "ci_high", "probability_a_better",
                "ci_low_stratified", "ci_high_stratified", "probability_a_better_stratified"):
        assert key in out
    assert out["ci_low"] <= out["difference"] <= out["ci_high"]


def test_reference_model_required_when_multiple_searched(tmp_path):
    evaluations = pd.DataFrame([
        {"model_id": "m1", "role": "searched", "predictions": "a.npz"},
        {"model_id": "m2", "role": "searched", "predictions": "b.npz"},
    ])
    with pytest.raises(ValueError):
        pairwise_comparisons(evaluations, tmp_path / "out.csv", reference_model=None)
