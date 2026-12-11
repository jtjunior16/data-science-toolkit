"""Explanations: permutation importance finds real signal; SHAP values add up to predictions."""

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from dstk.demo import make_breast_cancer, make_diabetes, make_tabular, make_wine
from dstk.explain import (
    feature_origin,
    permutation_drop,
    shap_importance,
    shap_values,
    summarise_permutation,
)
from dstk.models import make_estimator
from dstk.models.selection import TopKSelector, univariate_strength
from dstk.preprocess import build_preprocessor
from dstk.problem import ProblemType
from tests.conftest import make_cfg

shap = pytest.importorskip("shap")
NO_ROLES = {"time": None, "group": None, "split": None}


def _fit(task, df, model, params=None, **cfg_over):
    cfg = make_cfg(task, dataset=NO_ROLES, **cfg_over)
    features = [c for c in df.columns if c not in ("id", "target", "date", "group", "split")]
    y = df["target"]
    classes = None
    if task != "regression":
        classes = sorted(y.unique())
        y = y.map({c: i for i, c in enumerate(classes)})
    pipe = Pipeline(
        [
            ("preprocess", build_preprocessor(cfg, df, features)),
            ("model", make_estimator(model, ProblemType(task), params or {}, seed=0)),
        ]
    ).fit(df[features], y)
    return pipe, features, classes


def _explain(pipe, df, features, classes, n=15):
    X = df[features].iloc[:n]
    return shap_values(
        pipe, X, df["id"].iloc[:n].to_numpy(), df[features].iloc[50:70], features, classes
    )


def test_feature_origin_maps_derived_columns_back():
    df = make_tabular("regression")
    cfg = make_cfg()
    features = ["plan", "x1", "x3"]
    ct = build_preprocessor(cfg, df, features).fit(df[features], df["target"])
    origin = feature_origin(ct, features)
    assert origin["plan_basic"] == "plan" and origin["plan_pro"] == "plan"
    assert origin["x3_missing"] == "x3" and origin["x1"] == "x1"


@pytest.mark.parametrize("model", ["ridge", "random_forest"])
def test_regression_shap_adds_up_to_the_prediction(model):
    df = make_diabetes()
    pipe, feats, _ = _fit("regression", df, model, {"n_estimators": 40} if model != "ridge" else {})
    res = _explain(pipe, df, feats, None)
    assert res.method == ("tree" if model == "random_forest" else "permutation")
    pred = pipe.predict(df[feats].iloc[:15])
    total = res.values[feats].sum(axis=1).to_numpy() + res.base["prediction"]
    np.testing.assert_allclose(total, pred, rtol=1e-4, atol=1e-3)
    assert list(res.values.columns) == ["row_id", *feats]


@pytest.mark.parametrize("model", ["logistic", "random_forest"])
def test_binary_shap_is_in_probability_units(model):
    df = make_breast_cancer()
    params = {"n_estimators": 40} if model == "random_forest" else {}
    pipe, feats, classes = _fit(
        "binary", df, model, params, classification={"positive_class": "malignant"}
    )
    res = _explain(pipe, df, feats, classes)
    assert res.units == f"probability of {classes[1]}"
    proba = pipe.predict_proba(df[feats].iloc[:15])[:, 1]
    total = res.values[feats].sum(axis=1).to_numpy() + next(iter(res.base.values()))
    np.testing.assert_allclose(total, proba, atol=0.011)


def test_multiclass_shap_has_one_set_per_class():
    df = make_wine()
    pipe, feats, classes = _fit("multiclass", df, "random_forest", {"n_estimators": 40})
    res = _explain(pipe, df, feats, classes, n=10)
    assert sorted(res.values["class"].unique()) == classes
    assert len(res.values) == 10 * len(classes)
    proba = pipe.predict_proba(df[feats].iloc[:10])
    for k, c in enumerate(classes):
        rows = res.values[res.values["class"] == c]
        np.testing.assert_allclose(rows[feats].sum(axis=1) + res.base[c], proba[:, k], atol=0.011)
    imp = shap_importance(res.values)
    assert imp["mean_abs_shap"].is_monotonic_decreasing


def test_permutation_drop_finds_the_signal():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": rng.normal(size=300), "noise": rng.normal(size=300)})
    y = 2 * X["signal"].to_numpy()

    def loss(frame):
        return float(np.mean((2 * frame["signal"].to_numpy() - y) ** 2))

    drops = permutation_drop(loss, X, ["signal", "noise"], repeats=3, rng=rng)
    assert drops["signal"] > 1 and drops["noise"] == 0
    by_fold = pd.DataFrame(
        {
            "fold": ["1", "2", "1", "2"],
            "feature": ["a", "a", "b", "b"],
            "importance": [1.0, 3.0, -0.1, 0.1],
        }
    )
    summary = summarise_permutation(by_fold)
    assert summary["feature"].tolist() == ["a", "b"]
    assert summary.loc[0, "importance"] == 2.0 and summary.loc[1, "folds_positive"] == 0.5


def test_top_k_selector_keeps_the_strongest_columns():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({f"n{i}": rng.normal(size=200) for i in range(5)})
    X["s"] = rng.normal(size=200)
    y = X["s"] * 3 + rng.normal(scale=0.1, size=200)
    sel = TopKSelector(k=2).fit(X, y)
    assert "s" in sel.selected_ and len(sel.selected_) == 2
    assert list(sel.transform(X).columns) == sel.selected_
    yc = (X["s"] > 0).astype(int).to_numpy()
    assert univariate_strength(X, yc, classification=True).idxmax() == "s"
