import importlib.util

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from dstk.demo import make_diabetes
from dstk.models import (
    MODELS,
    default_models,
    get_model,
    make_estimator,
    models_for,
)
from dstk.models.baselines import CompositeRegressor, SingleFeatureRegressor
from dstk.preprocess import build_preprocessor
from dstk.problem import ProblemType
from tests.conftest import make_cfg

REG = ProblemType.REGRESSION
FAST = {"n_estimators": 30, "iterations": 30, "max_iter": 50}


@pytest.fixture(scope="module")
def diabetes():
    df = make_diabetes()
    return df.iloc[:330], df.iloc[330:]


def _fast_params(name: str) -> dict:
    m = get_model(name)
    if m.family == "linear":  # max_iter there is a convergence limit, not a model size
        return {}
    return {k: v for k, v in FAST.items() if k in m.defaults}


@pytest.mark.parametrize("name", models_for(REG))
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
    with pytest.raises(NotImplementedError, match="no models for"):
        default_models(ProblemType.SURVIVAL)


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
