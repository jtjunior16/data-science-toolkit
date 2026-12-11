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


# --- classification ----------------------------------------------------------------------
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from dstk.metrics import reliability  # noqa: E402

YB = (rng.random(500) < 0.3).astype(int)
PB = np.clip(0.3 + 0.4 * (YB - 0.3) + rng.normal(scale=0.15, size=500), 0.01, 0.99)
YM = rng.integers(0, 3, 300)
_raw = rng.random((300, 3)) + 1.5 * np.eye(3)[YM]
PM = _raw / _raw.sum(axis=1, keepdims=True)


def test_binary_metrics_match_scikit_learn():
    assert METRICS["roc_auc"].fn(YB, PB) == pytest.approx(roc_auc_score(YB, PB))
    assert METRICS["pr_auc"].fn(YB, PB) == pytest.approx(average_precision_score(YB, PB))
    assert METRICS["log_loss"].fn(YB, PB) == pytest.approx(log_loss(YB, PB))
    assert METRICS["brier"].fn(YB, PB) == pytest.approx(brier_score_loss(YB, PB))
    assert METRICS["f1"].fn(YB, PB) == pytest.approx(f1_score(YB, PB >= 0.5))
    assert np.isnan(METRICS["roc_auc"].fn(np.zeros(5), np.linspace(0, 1, 5)))


def test_multiclass_metrics_match_scikit_learn():
    assert METRICS["log_loss_mc"].fn(YM, PM) == pytest.approx(log_loss(YM, PM))
    assert METRICS["accuracy"].fn(YM, PM) == pytest.approx(accuracy_score(YM, PM.argmax(1)))
    assert METRICS["f1_macro"].fn(YM, PM) == pytest.approx(
        f1_score(YM, PM.argmax(1), average="macro")
    )
    assert METRICS["roc_auc_ovr"].fn(YM, PM) == pytest.approx(
        roc_auc_score(YM, PM, multi_class="ovr", average="macro")
    )
    brier = np.mean(np.sum((PM - np.eye(3)[YM]) ** 2, axis=1))
    assert METRICS["brier_mc"].fn(YM, PM) == pytest.approx(brier)


def test_calibration_error_and_reliability_table():
    p = rng.random(20_000)
    y = (rng.random(20_000) < p).astype(int)  # perfectly calibrated by construction
    assert METRICS["ece"].fn(y, p) < 0.02
    assert METRICS["ece"].fn(y, np.clip(p * 0.5, 0, 1)) > 0.2  # under-confident by half
    table = reliability(y, p)
    assert len(table) == 10 and sum(r["count"] for r in table) == 20_000
    assert all(abs(r["predicted"] - r["observed"]) < 0.05 for r in table)
    assert reliability(YM, PM)[0].keys() == {"bin", "predicted", "observed", "count"}


def test_classification_primary_metrics_and_skill():
    assert primary_metric(ProblemType.BINARY).name == "log_loss"
    assert primary_metric(ProblemType.MULTICLASS).name == "log_loss_mc"
    null = np.full_like(PB, YB.mean())
    assert skill_vs_null(YB, PB, null, METRICS["log_loss"], samples=200).z > 3
    null_m = np.tile(np.bincount(YM) / len(YM), (len(YM), 1))
    sk = skill_vs_null(YM, PM, null_m, METRICS["log_loss_mc"], samples=200)
    assert sk.improvement > 0
    s = score(YM, PM, metrics_for(ProblemType.MULTICLASS), samples=50)
    assert set(s) == {"log_loss_mc", "accuracy", "f1_macro", "roc_auc_ovr", "brier_mc", "ece_mc"}
