import numpy as np

from evaluate_final import bootstrap_metric_cis


def test_bootstrap_reports_primary_iid_and_secondary_stratified():
    rng = np.random.default_rng(0)
    n, c = 300, 4
    y = rng.integers(0, c, n)
    logits = np.eye(c)[y] * 4.0                     # confident, mostly-correct
    flip = rng.random(n) < 0.1
    logits[flip] = rng.normal(size=(flip.sum(), c))
    cis = bootstrap_metric_cis(y, logits, [str(i) for i in range(c)], n_bootstrap=200)
    for metric in ("accuracy", "macro_f1", "balanced_accuracy", "ece"):
        entry = cis[metric]
        for key in ("lower", "upper", "lower_stratified", "upper_stratified", "method"):
            assert key in entry
        assert not any(key.startswith("bca") for key in entry)
        assert entry["lower"] <= entry["upper"]
        assert entry["method"].startswith("iid_")

