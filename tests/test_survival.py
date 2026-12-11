"""Survival (time-to-event): metrics, models, config, and a run end to end."""

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from dstk.config import load_config
from dstk.demo import demo_config, make_tabular
from dstk.metrics import METRICS, brier_by_time, metrics_for, primary_metric
from dstk.models import NULL_MODEL, default_models, make_estimator, models_for
from dstk.models.survival import breslow, km_curve, survival_column
from dstk.problem import ProblemType
from dstk.run import prepare, reproduce, run_models
from dstk.scoring import score_new, score_test
from tests.conftest import make_cfg

S = ProblemType.SURVIVAL
TIMES = (1.0, 2.0, 3.0)


def _m(name, times=TIMES):
    return METRICS[name].bind(times)


# --- building blocks -----------------------------------------------------------------------
def test_kaplan_meier_by_hand():
    t = np.array([1.0, 2.0, 2.0, 3.0, 4.0])
    e = np.array([1, 1, 0, 1, 0], dtype=bool)
    # at 1: 4/5; at 2: one death of 4 at risk -> 0.8 * 3/4 = 0.6; at 3: 0.6 * 1/2 = 0.3
    assert np.allclose(km_curve(t, e, np.array([0.5, 1, 2, 3, 10])), [1, 0.8, 0.6, 0.3, 0.3])


def test_breslow_without_covariates_is_nelson_aalen():
    t = np.array([1.0, 2.0, 3.0])
    e = np.array([1, 1, 1], dtype=bool)
    assert np.allclose(
        breslow(t, e, np.zeros(3), np.array([1, 2, 3])), [1 / 3, 1 / 3 + 1 / 2, 1 / 3 + 1 / 2 + 1]
    )


def test_survival_columns():
    assert [survival_column(t) for t in (1.0, 2.5, 10.26)] == ["s_1", "s_2.5", "s_10.26"]


# --- metrics -------------------------------------------------------------------------------
def test_brier_without_censoring_is_the_plain_brier():
    y = np.c_[[0.5, 1.5, 2.5, 3.5], [1, 1, 1, 1]]
    p = np.full((4, 3), 0.5)
    # no censoring: weights are 1, and every (S - 1{alive})^2 is 0.25
    assert np.allclose(brier_by_time(y, p, TIMES), 0.25)
    assert _m("ibs")(y, p) == pytest.approx(0.25)


def test_c_index():
    y = np.c_[[1.0, 2.0, 3.0, 4.0], [1, 1, 1, 0]]
    good = np.array([[0.1] * 3, [0.4] * 3, [0.7] * 3, [0.9] * 3])  # earliest = least survival
    assert _m("c_index")(y, good) == 1
    assert _m("c_index")(y, good[::-1]) == 0
    assert _m("c_index")(y, np.full((4, 3), 0.5)) == 0.5


def test_survival_metric_set():
    assert [m.name for m in metrics_for(S, TIMES)] == ["ibs", "c_index", "brier_mid", "km_gap"]
    assert primary_metric(S, levels=TIMES).name == "ibs"


# --- models --------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def surv_data():
    df = make_tabular("survival", n=600, seed=3)
    X = df[["x1", "x2", "x4"]].to_numpy()
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, np.c_[df["target"], df["event"]]


def test_every_survival_model_predicts_curves(surv_data):
    X, y = surv_data
    times = (2.0, 5.0, 10.0)
    for name in models_for(S):
        if name == "ensemble":
            continue
        try:
            m = make_estimator(name, S, times=times).fit(X[:450], y[:450])
        except ImportError:
            continue  # optional library not installed
        s = m.predict(X[450:])
        assert s.shape == (150, 3), name
        assert ((s >= 0) & (s <= 1)).all() and (np.diff(s, axis=1) <= 1e-12).all(), name
        if name != "kaplan_meier":
            assert _m("c_index", times)(y[450:], s) > 0.65, name


def test_cox_recovers_the_effect_directions(surv_data):
    X, y = surv_data
    cox = make_estimator("cox", S, times=(5.0,)).fit(X, y)
    # the demo's hazard rises with x1 and falls with x2
    assert cox.coef_[0] > 0.3 and cox.coef_[1] < -0.2
    aft = make_estimator("weibull", S, times=(5.0,)).fit(X, y)
    assert aft.coef_[0] < 0 and aft.coef_[1] > 0  # longer times where the hazard is lower


def test_registry_for_survival():
    assert NULL_MODEL[S] == "kaplan_meier" and default_models(S)[0] == "kaplan_meier"
    assert "ridge" not in models_for(S)


# --- config --------------------------------------------------------------------------------
def test_survival_needs_an_event_column_and_positive_times():
    with pytest.raises(ValidationError, match="dataset.event"):
        make_cfg("survival", dataset={"event": None})
    with pytest.raises(ValidationError, match="positive durations"):
        make_cfg("survival", survival={"times": [0, 5]})
    assert make_cfg("survival", survival={"times": [5, 1, 5]}).survival.times == [1.0, 5.0]


# --- run -----------------------------------------------------------------------------------
def test_survival_run_end_to_end(tmp_path):
    df = make_tabular("survival", n=500, seed=4)
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = demo_config("survival", "data.parquet") | {
        "run": {"bootstrap": 50},
        "explain": {"repeats": 1, "shap_rows": 10, "background_rows": 10},
        "models": ["kaplan_meier", "cox"],
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    cfg = load_config(tmp_path / "config.yaml")
    prep = prepare(cfg)
    assert len(prep.times) == 9 and list(prep.times) == sorted(prep.times)
    km, cox = run_models(cfg)
    cols = [survival_column(t) for t in prep.times]
    assert {"y", "event", *cols} <= set(cox.oof.columns)
    assert cox.metrics["primary"] == "ibs" and cox.metrics["skill"]["z"] > 3
    assert cox.metrics["scores"]["c_index"]["value"] > 0.65
    # the null predicts one curve per fold: no ordering within a fold (pooling folds whose
    # curves differ can move the pooled value off 0.5)
    assert all(v["c_index"] == pytest.approx(0.5) for v in km.metrics["by_fold"].values())
    assert len(cox.metrics["survival"]["calibration"]) == len(prep.times)
    assert cox.meta["explain"]["shap"]["units"].startswith("risk")
    assert reproduce(cfg, cox.run_id)["matches"]
    new = score_new(cfg, cox.run_id, df.head(5), check=False).predictions
    assert set(cols) <= set(new.columns)
    assert score_test(cfg, cox.run_id)["primary"] == "ibs"
