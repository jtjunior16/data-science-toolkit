"""Quantile regression: metrics, models, config, and runs end to end."""

import pickle

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from dstk.config import ModelEntry, load_config
from dstk.demo import make_diabetes, make_tabular, quantile_config
from dstk.metrics import METRICS, metrics_for, primary_metric
from dstk.models import NULL_MODEL, default_models, make_estimator, models_for
from dstk.models.quantile import (
    MarginalQuantiles,
    PerLevel,
    QuantileForest,
    ResidualQuantiles,
    level_column,
    middle_level,
    weighted_quantiles,
)
from dstk.problem import ProblemType
from dstk.run import prepare, reproduce, run_models
from dstk.scoring import score_new, score_test
from dstk.store import RunStore
from tests.conftest import make_cfg

Q = ProblemType.QUANTILE
LEVELS = (0.1, 0.5, 0.9)


def _m(name, levels=LEVELS):
    return METRICS[name].bind(levels)


# --- metrics ---------------------------------------------------------------------------------
def test_pinball_by_hand():
    y = np.array([1.0, 2.0])
    p = np.array([[0.0, 1.0, 2.0], [0.0, 1.0, 2.0]])
    # row 1: level 0.1 under by 1 -> 0.1; 0.5 exact -> 0; 0.9 over by 1 -> 0.1
    # row 2: under by 2 -> 0.2; under by 1 -> 0.5; exact -> 0
    assert _m("pinball")(y, p) == pytest.approx((0.1 + 0 + 0.1 + 0.2 + 0.5 + 0) / 6)


def test_coverage_width_and_interval_score_by_hand():
    y = np.array([0.0, 5.0, 12.0])
    p = np.array([[1.0, 5.0, 10.0]] * 3)
    assert _m("coverage")(y, p) == pytest.approx(1 / 3)
    assert _m("coverage_error")(y, p) == pytest.approx(abs(1 / 3 - 0.8))
    assert _m("width")(y, p) == pytest.approx(9)
    # width 9, plus misses scaled by 1 / 0.1: row 1 below by 1 (+10), row 3 above by 2 (+20)
    assert _m("interval_score")(y, p) == pytest.approx(9 + (10 + 0 + 20) / 3)


def test_quantile_calibration_error():
    rng = np.random.default_rng(0)
    y = rng.normal(size=20_000)
    true = np.tile([-1.2816, 0.0, 1.2816], (len(y), 1))  # the normal's 10/50/90% points
    assert _m("qce")(y, true) < 0.01
    assert _m("qce")(y, true + 1) > 0.2


def test_quantile_metrics_need_their_levels():
    with pytest.raises(ValueError, match="needs the quantile levels"):
        METRICS["pinball"](np.zeros(2), np.zeros((2, 3)))
    names = [m.name for m in metrics_for(Q, LEVELS)]
    assert names == ["pinball", "interval_score", "coverage_error", "width", "qce"]
    assert primary_metric(Q, levels=LEVELS).levels == LEVELS
    assert METRICS["rmse"].bind(LEVELS) is METRICS["rmse"]  # other metrics unchanged


def test_level_columns():
    assert [level_column(q) for q in (0.1, 0.5, 0.9, 0.025)] == ["q10", "q50", "q90", "q2.5"]
    assert middle_level((0.05, 0.25, 0.5, 0.75, 0.95)) == 2
    assert middle_level((0.1, 0.9)) == 0


# --- models ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def hetero():
    """y = x0 + noise whose spread grows with x1 (0.2 to 2.2)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.uniform(0, 1, size=(1500, 3)), columns=["x0", "x1", "x2"])
    y = X["x0"].to_numpy() + rng.normal(size=1500) * (0.2 + 2 * X["x1"].to_numpy())
    return X, y


def test_weighted_quantiles():
    v = np.array([3.0, 1.0, 2.0, 4.0])
    w = np.array([[1, 1, 1, 1], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=float)
    out = weighted_quantiles(v, w, [0.25, 0.5, 1.0])
    assert out[0].tolist() == [1.0, 2.0, 4.0]
    assert out[1].tolist() == [4.0, 4.0, 4.0]
    assert out[2].tolist() == [3.0, 3.0, 3.0]


def test_marginal_quantiles_are_the_training_quantiles(hetero):
    X, y = hetero
    pred = MarginalQuantiles(LEVELS).fit(X, y).predict(X.head(3))
    assert np.allclose(pred, np.quantile(y, LEVELS))


def test_quantile_forest_widens_with_the_noise(hetero):
    X, y = hetero
    qrf = QuantileForest(LEVELS, n_estimators=100, min_samples_leaf=20, random_state=0)
    pred = qrf.fit(X, y).predict(X)
    assert (np.diff(pred, axis=1) >= 0).all()
    width = pred[:, 2] - pred[:, 0]
    assert np.corrcoef(width, X["x1"])[0, 1] > 0.8
    inside = ((y >= pred[:, 0]) & (y <= pred[:, 2])).mean()
    assert 0.75 < inside < 0.98  # in-sample, so a little generous
    assert np.allclose(pickle.loads(pickle.dumps(qrf)).predict(X.head(5)), pred[:5])


def test_residual_quantiles_cover_out_of_sample(hetero):
    X, y = hetero
    model = make_estimator("ridge", Q, levels=LEVELS)
    assert isinstance(model, ResidualQuantiles)
    model.fit(X.iloc[:1000], y[:1000])
    pred = model.predict(X.iloc[1000:])
    width = pred[:, 2] - pred[:, 0]
    assert np.allclose(width, width[0])  # constant width
    inside = ((y[1000:] >= pred[:, 0]) & (y[1000:] <= pred[:, 2])).mean()
    assert 0.74 < inside < 0.86


def test_per_level_models_never_cross(hetero):
    X, y = hetero
    model = make_estimator("hist_gb", Q, {"max_iter": 30}, levels=LEVELS)
    assert isinstance(model, PerLevel) and len(model.fit(X, y).models_) == 3
    assert (np.diff(model.predict(X), axis=1) >= 0).all()


def test_every_quantile_model_predicts_one_column_per_level(hetero):
    X, y = hetero
    X, y = X.iloc[:150], y[:150] - y[:150].min() + 0.1  # positive: poisson needs it
    levels = (0.05, 0.5, 0.95)
    small = {"random_forest": {"n_estimators": 10}, "extra_trees": {"n_estimators": 10}}
    for name in models_for(Q):
        if name == "ensemble":
            continue
        m = make_estimator(name, Q, small.get(name, {}), levels=levels)
        try:
            pred = m.fit(X, y).predict(X)
        except ImportError:
            continue  # optional library not installed
        assert pred.shape == (150, 3), name
        assert (np.diff(pred, axis=1) >= -1e-9).all(), name


def test_registry_defaults_for_quantile():
    assert NULL_MODEL[Q] == "marginal"
    assert default_models(Q)[0] == "marginal"
    assert "linear_quantile" in models_for(Q) and "linear_quantile" not in models_for(
        ProblemType.REGRESSION
    )


# --- config ----------------------------------------------------------------------------------
def test_levels_are_validated_and_sorted():
    cfg = make_cfg("quantile", quantile={"levels": [0.9, 0.1]})
    assert cfg.levels() == (0.1, 0.9)
    assert make_cfg("regression").levels() is None
    bad_levels = (([0.5], "at least two"), ([0.1, 1.0], "between 0 and 1"), ([0.2, 0.2], "repeat"))
    for bad, msg in bad_levels:
        with pytest.raises(ValidationError, match=msg):
            make_cfg("quantile", quantile={"levels": bad})


# --- runs ------------------------------------------------------------------------------------
def _project(tmp_path, raw, df):
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = {**raw, "data": {"path": "data.parquet"}, "run": {"bootstrap": 100}}
    raw.setdefault("explain", {"repeats": 1, "shap_rows": 20, "background_rows": 10})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    return load_config(tmp_path / "config.yaml")


@pytest.fixture
def diabetes_q(tmp_path):
    raw = quantile_config("data.parquet")
    raw["models"] = [
        "marginal",
        "ridge",
        {"model": "random_forest", "params": {"n_estimators": 30}},
    ]
    return _project(tmp_path, raw, make_diabetes())


def test_quantile_run_end_to_end(diabetes_q):
    marginal, ridge, forest = run_models(diabetes_q)
    for r in (marginal, ridge, forest):
        assert {"q10", "q50", "q90"} <= set(r.oof.columns) and "pred" not in r.oof.columns
        assert r.metrics["primary"] == "pinball"
        q = r.metrics["quantile"]
        assert q["nominal"] == pytest.approx(0.8) and q["columns"] == ["q10", "q50", "q90"]
        assert 0.7 < q["coverage"]["value"] < 0.9
        assert q["coverage"]["low"] <= q["coverage"]["value"] <= q["coverage"]["high"]
        assert len(q["calibration"]) == 3 and len(q["pinball_by_level"]) == 3
    assert ridge.metrics["skill"]["z"] > 3 and forest.metrics["skill"]["z"] > 3
    assert (
        ridge.metrics["scores"]["pinball"]["value"] < marginal.metrics["scores"]["pinball"]["value"]
    )
    # SHAP: the median of ridge-plus-residuals is explained exactly; the forest runs the
    # generic method only within the time budget (see test_shap_budget_skips_slow_models)
    assert ridge.meta["explain"]["shap"]["units"] == "target units (q50 prediction)"
    ex = forest.meta["explain"]
    assert ex["shap"] is not None or "explain.shap_budget" in ex["shap_skipped"]
    store = RunStore.for_config(diabetes_q)
    values = store.explanation(ridge.run_id, "shap_values")
    base = ridge.meta["explain"]["shap"]["base"]["prediction"]
    rows = make_diabetes().set_index("id").loc[values["row_id"]]
    bundle = store.load_model(ridge.run_id)
    q50 = bundle["pipeline"].predict(rows[bundle["features"]])[:, 1]
    feats = [c for c in values.columns if c != "row_id"]
    assert np.allclose(values[feats].sum(axis=1) + base, q50, atol=1e-6)


def test_quantile_reproduce_score_and_sealed_test(diabetes_q):
    _, ridge, _ = run_models(diabetes_q)
    assert reproduce(diabetes_q, ridge.run_id)["matches"]
    new = score_new(diabetes_q, ridge.run_id, make_diabetes().head(5), check=False)
    pred = new.predictions
    assert list(pred.columns) == ["id", "q10", "q50", "q90"]
    assert (pred["q10"] <= pred["q50"]).all() and (pred["q50"] <= pred["q90"]).all()
    result = score_test(diabetes_q, ridge.run_id)
    assert result["primary"] == "pinball" and "coverage" in result["quantile"]


def test_quantile_ensembles_and_tuning(tmp_path):
    raw = {
        "project": {"name": "q"},
        "task": "quantile",
        "dataset": {"row_id": "id", "time": "date", "target": "target", "split": "split"},
        "explain": {"shap": "off", "permutation": False},
        "models": [
            "ridge",
            "linear_quantile",
            {"model": "ensemble", "name": "avg", "members": ["ridge", "linear_quantile"]},
            {
                "model": "ensemble",
                "name": "stack",
                "members": ["ridge", "linear_quantile"],
                "method": "stack",
            },
            {"model": "linear_quantile", "name": "tuned", "tune": True},
        ],
    }
    cfg = _project(tmp_path, raw, make_tabular("quantile", n=300))
    results = {r.label: r for r in run_models(cfg)}
    for name in ("avg", "stack"):
        w = results[name].meta["chosen_final"]["weights"]
        assert sum(w.values()) == pytest.approx(1)
        assert 0.7 < results[name].metrics["quantile"]["coverage"]["value"] < 0.9
    assert results["tuned"].meta["chosen_final"]["params"]["alpha"] in (0.001, 0.01, 0.1)


def test_quantile_task_needs_the_entry_names(tmp_path):
    cfg = _project(tmp_path, quantile_config("data.parquet"), make_diabetes())
    prep = prepare(cfg)
    assert prep.levels == (0.1, 0.5, 0.9)
    with pytest.raises(ValueError, match="doesn't support quantile"):
        run_models(cfg, ["logistic"])
    assert ModelEntry(model="marginal").label == "marginal"


def test_shap_budget_skips_slow_models():
    from dstk.explain import ShapSkipped, _check_budget

    background = pd.DataFrame(np.zeros((10, 3)))

    def slow(arr):
        import time

        time.sleep(0.01)
        return np.zeros(len(arr))

    with pytest.raises(ShapSkipped, match="about .* minutes .*explain.shap: on"):
        _check_budget(slow, background, predictions=10_000_000, budget=30)
    _check_budget(slow, background, predictions=1_000, budget=30)  # within budget: no error
