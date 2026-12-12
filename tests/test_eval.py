import numpy as np
import pytest

from agentrisk.eval.bootstrap import paired_bootstrap
from agentrisk.eval.metrics import (
    apply_thresholds,
    dist_median,
    expected_value,
    fit_thresholds,
    mae,
    report,
)


def test_mae_and_report():
    y, p = [1, 2, 3, 4, 5], [1, 3, 3, 2, 5]
    assert mae(y, p) == pytest.approx(0.6)
    r = report(y, p)
    assert r["accuracy"] == pytest.approx(0.6)
    assert r["severe_error_rate"] == pytest.approx(0.2)
    assert r["per_level"][4]["mae"] == 2.0
    assert len(r["confusion"]) == 5


def test_dist_median_is_mae_optimal():
    d = [0.0, 0.45, 0.1, 0.45, 0.0]  # argmax ambiguous, median is 3
    assert dist_median(d) == 3
    assert expected_value(d) == pytest.approx(3.0)
    rng = np.random.default_rng(0)
    for _ in range(50):
        d = rng.dirichlet(np.ones(5))
        exp_abs = [np.sum(d * np.abs(np.arange(1, 6) - k)) for k in range(1, 6)]
        assert dist_median(d) == int(np.argmin(exp_abs)) + 1


def test_thresholds_roundtrip_and_fit():
    assert apply_thresholds([1.0, 1.6, 2.5, 4.4, 4.6], [1.5, 2.5, 3.5, 4.5]).tolist() == [
        1,
        2,
        3,
        4,
        5,
    ]
    rng = np.random.default_rng(1)
    y = rng.integers(1, 6, 400)
    scores = y + 0.4 + rng.normal(0, 0.2, 400)  # systematic +0.4 bias
    th = fit_thresholds(scores, y)
    assert mae(y, apply_thresholds(scores, th)) < mae(y, np.clip(np.rint(scores), 1, 5))
    assert th == sorted(th)


def test_paired_bootstrap_direction_and_groups():
    rng = np.random.default_rng(2)
    y = rng.integers(1, 6, 300)
    good = y.copy()
    bad = np.clip(y + rng.choice([-1, 0, 1], 300, p=[0.3, 0.4, 0.3]), 1, 5)
    r = paired_bootstrap(y, bad, good, n_boot=1000)
    assert r["delta_mae"] < 0 and r["significant"]
    groups = [f"g{i // 3}" for i in range(300)]
    rg = paired_bootstrap(y, bad, good, groups=groups, n_boot=1000)
    assert rg["delta_mae"] == pytest.approx(r["delta_mae"])
