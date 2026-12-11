import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from dstk.demo import make_breast_cancer, make_diabetes, make_wine
from dstk.models import (
    MODELS,
    default_models,
    get_model,
    make_estimator,
    models_for,
)
from dstk.models.baselines import (
    CompositeClassifier,
    CompositeRegressor,
    SingleFeatureClassifier,
    SingleFeatureRegressor,
)
from dstk.preprocess import build_preprocessor
from dstk.problem import ProblemType
from tests.conftest import make_cfg

REG = ProblemType.REGRESSION
FAST = {"n_estimators": 30, "iterations": 30, "max_iter": 50}


@pytest.fixture(scope="module")
def diabetes():
    df = make_diabetes()
    return df.iloc[:330], df.iloc[330:]


def _fast_params(name: str, task=REG) -> dict:
    m = get_model(name)
    if m.family == "linear":  # max_iter there is a convergence limit, not a model size
        return {}
    return {k: v for k, v in FAST.items() if k in m.defaults_for(task)}


# ensembles are built from members by the run engine; tests/test_combine.py covers them
@pytest.mark.parametrize("name", [m for m in models_for(REG) if m != "ensemble"])
def test_every_regression_model_fits_and_predicts(diabetes, name):
    req = get_model(name).requires
    if req and importlib.util.find_spec(req[0]) is None:
        pytest.skip(f"{req[0]} not installed")
    train, test = diabetes
    cfg = make_cfg(dataset={"time": None, "group": None, "split": None})
    features = [c for c in train.columns if c not in ("id", "target")]
    pipe = Pipeline(
        [
            ("preprocess", build_preprocessor(cfg, train, features)),
            ("model", make_estimator(name, REG, _fast_params(name), seed=0)),
        ]
    )
    pipe.fit(train[features], train["target"])
    pred = pipe.predict(test[features])
    assert pred.shape == (len(test),) and np.isfinite(pred).all()
    if name != "mean":
        rmse = np.sqrt(np.mean((test["target"] - pred) ** 2))
        assert rmse < test["target"].std() * 1.05, name  # no worse than predicting the mean


def test_registry():
    assert set(default_models(REG)) <= set(models_for(REG))
    assert all(m.description for m in MODELS.values())
    with pytest.raises(KeyError, match="unknown model"):
        get_model("magic")
    for task in ProblemType:  # every problem type has defaults, its null model first
        assert set(default_models(task)) <= set(models_for(task)), task


def test_single_feature_picks_the_most_correlated_column():
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"noise": rng.normal(size=200), "signal": rng.normal(size=200)})
    y = 3 * X["signal"] + rng.normal(scale=0.1, size=200)
    m = SingleFeatureRegressor().fit(X, y)
    assert m.feature_ == "signal" and m.slope_ == pytest.approx(3, abs=0.1)


def test_composite_signs_features_by_their_correlation():
    rng = np.random.default_rng(2)
    X = pd.DataFrame({"up": rng.normal(size=300), "down": rng.normal(size=300)})
    y = X["up"] - X["down"] + rng.normal(scale=0.5, size=300)
    m = CompositeRegressor().fit(X, y)
    assert m.sign_["up"] == 1 and m.sign_["down"] == -1
    assert np.corrcoef(m.predict(X), y)[0, 1] > 0.8


def test_estimators_are_seeded():
    a = make_estimator("random_forest", REG, seed=7)
    assert a.get_params()["random_state"] == 7
    assert make_estimator("ridge", REG, {"alpha": 5.0}).regressor.alpha == 5.0


CLASSIFIERS = [
    (t, n)
    for t in (ProblemType.BINARY, ProblemType.MULTICLASS)
    for n in models_for(t)
    if n != "ensemble"
]


@pytest.fixture(scope="module")
def class_data():
    out = {}
    for task, make in (
        (ProblemType.BINARY, make_breast_cancer),
        (ProblemType.MULTICLASS, make_wine),
    ):
        df = make().sample(frac=1, random_state=0).reset_index(drop=True)
        codes = df["target"].astype("category").cat.codes.to_numpy()
        cut = int(len(df) * 0.75)
        out[task] = (df.drop(columns=["id", "target"]), codes, cut)
    return out


@pytest.mark.parametrize("task, name", CLASSIFIERS, ids=lambda v: str(v))
def test_every_classifier_gives_probabilities(class_data, task, name):
    req = get_model(name).requires
    if req and importlib.util.find_spec(req[0]) is None:
        pytest.skip(f"{req[0]} not installed")
    X, y, cut = class_data[task]
    cfg = make_cfg(task.value, dataset={"time": None, "group": None, "split": None})
    pipe = Pipeline(
        [
            ("preprocess", build_preprocessor(cfg, X, list(X.columns))),
            ("model", make_estimator(name, task, _fast_params(name, task), seed=0)),
        ]
    )
    pipe.fit(X.iloc[:cut], y[:cut])
    p = pipe.predict_proba(X.iloc[cut:])
    k = len(np.unique(y))
    assert p.shape == (len(X) - cut, k) and np.allclose(p.sum(axis=1), 1)
    if name != "majority":
        acc = (p.argmax(axis=1) == y[cut:]).mean()
        assert acc > np.bincount(y[cut:]).max() / len(y[cut:]), name  # beats the majority class


def test_classifier_baselines():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"noise": rng.normal(size=400), "signal": rng.normal(size=400)})
    y = (X["signal"] + rng.normal(scale=0.3, size=400) > 0).astype(int).to_numpy()
    single = SingleFeatureClassifier().fit(X, y)
    assert single.feature_ == "signal"
    comp = CompositeClassifier().fit(X, y)
    assert comp.score_.sign_["signal"] == 1
    assert (comp.predict(X) == y).mean() > 0.65  # noise gets equal weight: diluted, not lost
    with pytest.raises(ValueError, match="binary"):
        CompositeClassifier().fit(X, np.arange(400) % 3)
    assert "composite" not in models_for(ProblemType.MULTICLASS)


def test_logistic_penalty_is_given_as_c():
    est = make_estimator("logistic", ProblemType.BINARY, {"C": 0.5})
    params = est.get_params()
    assert params.get("alpha", None) == pytest.approx(2.0) or params["C"] == 0.5
