import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from dstk.metrics import (
    METRICS,
    expected_max_z,
    hurdle_z,
    luck_hurdle,
    metrics_for,
    p_beats_luck,
    primary_metric,
    score,
    skill_vs_null,
)
from dstk.problem import ProblemType

REG = ProblemType.REGRESSION
rng = np.random.default_rng(0)
Y = rng.normal(size=400)
P = Y + rng.normal(scale=0.5, size=400)


def test_regression_metrics_match_scikit_learn():
    assert METRICS["rmse"].fn(Y, P) == pytest.approx(np.sqrt(mean_squared_error(Y, P)))
    assert METRICS["mae"].fn(Y, P) == pytest.approx(mean_absolute_error(Y, P))
    assert METRICS["r2"].fn(Y, P) == pytest.approx(r2_score(Y, P))
    assert METRICS["spearman"].fn(Y, -Y) == pytest.approx(-1)
    assert np.isnan(METRICS["spearman"].fn(Y, np.zeros_like(Y)))


def test_every_metric_has_a_definition():
    for m in METRICS.values():
        assert len(m.definition) > 20 and m.definition.endswith(".")


def test_primary_metric():
    assert primary_metric(REG).name == "rmse"
    assert primary_metric(REG, "r2").name == "r2"
    with pytest.raises(ValueError):
        primary_metric(REG, "auc")


def test_bootstrap_interval_contains_the_estimate():
    s = score(Y, P, metrics_for(REG), samples=300)
    for v in s.values():
        assert v.low <= v.value <= v.high


def test_cluster_bootstrap_is_wider_when_rows_share_a_shock():
    """Rows on the same date share an error: resampling rows understates uncertainty."""
    dates = np.repeat(np.arange(40), 10)
    shock = rng.normal(size=40)[dates]
    y = rng.normal(size=400)
    p = y + shock + rng.normal(scale=0.2, size=400)
    m = [METRICS["rmse"]]
    rows = score(y, p, m, samples=400)["rmse"]
    clustered = score(y, p, m, clusters=dates, samples=400)["rmse"]
    assert clustered.high - clustered.low > 1.5 * (rows.high - rows.low)


def test_skill_vs_null():
    null = np.full_like(Y, Y.mean())
    good = skill_vs_null(Y, P, null, METRICS["rmse"], samples=300)
    assert good.improvement > 0 and good.z > 5
    same = skill_vs_null(Y, null, null, METRICS["rmse"], samples=50)
    assert same.improvement == 0 and np.isnan(same.z)
    r2 = skill_vs_null(Y, P, null, METRICS["r2"], samples=100)
    assert r2.improvement > 0  # greater-is-better metrics have the same sign convention


def test_luck_hurdle_grows_with_trials():
    assert expected_max_z(1) == 0
    assert expected_max_z(10) == pytest.approx(1.57, abs=0.02)
    assert expected_max_z(100) > expected_max_z(10)
    assert hurdle_z(1) == pytest.approx(1.645, abs=1e-3)
    assert p_beats_luck(0.0, 1) == pytest.approx(0.5)
    assert np.isnan(p_beats_luck(float("nan"), 5))


def test_luck_hurdle_in_metric_units():
    null = np.full_like(Y, Y.mean())
    sk = skill_vs_null(Y, P, null, METRICS["rmse"], samples=200)
    h1, h50 = luck_hurdle(sk, METRICS["rmse"], 1), luck_hurdle(sk, METRICS["rmse"], 50)
    assert h50 < h1 < sk.null_value  # lower is better: the hurdle moves down with trials
