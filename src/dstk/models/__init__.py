"""Models behind one interface: a name in the config becomes a scikit-learn estimator.

    models:
      - mean                                  # a registered model, default settings
      - ridge
      - {model: random_forest, name: rf_deep, params: {min_samples_leaf: 2}}
      - {model: lightgbm, preprocess: {numeric: {impute: none}}}   # keep NaN for the model

Every model runs as Pipeline([preprocess, model]), so the preprocessing is refitted on
each fold's training rows. Defaults are fixed and conservative (small trees, strong
regularisation): on small data they beat noisy tuning. Linear, SVM and MLP regressors
standardise the target internally, so one regularisation strength suits any target scale.
Models from optional libraries (LightGBM, XGBoost, CatBoost) need the `boost` extra.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, PoissonRegressor, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from dstk._optional import require
from dstk.models.baselines import CompositeRegressor, SingleFeatureRegressor
from dstk.problem import ProblemType

Builder = Callable[[ProblemType, dict[str, Any], int], Any]


@dataclass(frozen=True)
class ModelDef:
    name: str
    family: str  # baseline, linear, trees, boosting, neighbors, svm, neural net
    tasks: frozenset[ProblemType]
    build: Builder
    description: str
    requires: tuple[str, str] | None = None  # (module, extra)
    defaults: dict[str, Any] = field(default_factory=dict)


REG = frozenset({ProblemType.REGRESSION})
MODELS: dict[str, ModelDef] = {}
DEFAULTS: dict[ProblemType, list[str]] = {
    ProblemType.REGRESSION: [
        "mean",
        "single_feature",
        "composite",
        "ridge",
        "random_forest",
        "hist_gb",
    ],
}


def register(model: ModelDef) -> ModelDef:
    if model.name in MODELS:
        raise ValueError(f"model {model.name!r} is already registered")
    MODELS[model.name] = model
    return model


def _scaled_y(est) -> TransformedTargetRegressor:
    return TransformedTargetRegressor(regressor=est, transformer=StandardScaler())


def _simple(name, family, cls, description, defaults=None, scaled_y=False, seeded=False):
    defaults = defaults or {}

    def build(task, params, seed):
        kw = {**defaults, **params}
        if seeded:
            kw.setdefault("random_state", seed)
        est = cls(**kw)
        return _scaled_y(est) if scaled_y else est

    register(ModelDef(name, family, REG, build, description, defaults=defaults))


_simple(
    "mean",
    "baseline",
    DummyRegressor,
    "Predicts the training mean (the null model).",
    {"strategy": "mean"},
)
_simple(
    "single_feature",
    "baseline",
    SingleFeatureRegressor,
    "A straight line on the single feature most correlated with the target in training.",
)
_simple(
    "composite",
    "baseline",
    CompositeRegressor,
    "Equal-weighted average of all standardised features, each signed by its correlation.",
)
_simple("ols", "linear", LinearRegression, "Ordinary least squares.")
_simple(
    "ridge",
    "linear",
    Ridge,
    "Least squares with an L2 penalty (shrinks coefficients).",
    {"alpha": 1.0},
    scaled_y=True,
)
_simple(
    "lasso",
    "linear",
    Lasso,
    "Least squares with an L1 penalty (sets some to zero).",
    {"alpha": 0.01, "max_iter": 10_000},
    scaled_y=True,
)
_simple(
    "elastic_net",
    "linear",
    ElasticNet,
    "Least squares with L1 and L2 penalties.",
    {"alpha": 0.01, "l1_ratio": 0.5, "max_iter": 10_000},
    scaled_y=True,
)
_simple(
    "poisson",
    "linear",
    PoissonRegressor,
    "Poisson GLM (log link) for counts and other non-negative targets.",
    {"alpha": 1e-3, "max_iter": 1000},
)
_simple(
    "random_forest",
    "trees",
    RandomForestRegressor,
    "Average of many deep decision trees.",
    {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.5, "n_jobs": -1},
    seeded=True,
)
_simple(
    "extra_trees",
    "trees",
    ExtraTreesRegressor,
    "Random forest with random split points.",
    {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.5, "n_jobs": -1},
    seeded=True,
)
_simple(
    "hist_gb",
    "boosting",
    HistGradientBoostingRegressor,
    "scikit-learn's gradient boosting: small trees added one by one, each fixing the last.",
    {
        "max_iter": 300,
        "learning_rate": 0.05,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 20,
        "l2_regularization": 1.0,
    },
    seeded=True,
)
_simple(
    "knn",
    "neighbors",
    KNeighborsRegressor,
    "Average target of the k most similar training rows.",
    {"n_neighbors": 15, "weights": "distance"},
)
_simple(
    "svm", "svm", SVR, "Support vector regression with an RBF kernel.", {"C": 1.0}, scaled_y=True
)
_simple(
    "mlp",
    "neural net",
    MLPRegressor,
    "A small feed-forward neural network (scikit-learn), stopped early on held-out rows.",
    {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "early_stopping": True, "max_iter": 500},
    scaled_y=True,
    seeded=True,
)


def _boost(name, module, extra, make, description, defaults):
    def build(task, params, seed):
        lib = require(module, extra)
        return make(lib, {**defaults, **params}, seed)

    register(ModelDef(name, "boosting", REG, build, description, (module, extra), defaults))


_boost(
    "lightgbm",
    "lightgbm",
    "boost",
    lambda lib, kw, seed: lib.LGBMRegressor(random_state=seed, **kw),
    "LightGBM gradient boosting.",
    {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 15,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "verbose": -1,
    },
)
_boost(
    "xgboost",
    "xgboost",
    "boost",
    lambda lib, kw, seed: lib.XGBRegressor(random_state=seed, **kw),
    "XGBoost gradient boosting.",
    {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "max_depth": 4,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
    },
)
_boost(
    "catboost",
    "catboost",
    "boost",
    lambda lib, kw, seed: lib.CatBoostRegressor(random_seed=seed, **kw),
    "CatBoost gradient boosting.",
    {
        "iterations": 300,
        "learning_rate": 0.05,
        "depth": 4,
        "verbose": 0,
        "allow_writing_files": False,
    },
)


def get_model(name: str) -> ModelDef:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(sorted(MODELS))}")
    return MODELS[name]


def make_estimator(name: str, task: ProblemType, params: dict | None = None, seed: int = 0):
    m = get_model(name)
    if task not in m.tasks:
        raise ValueError(f"model {name!r} doesn't support {task.value} tasks")
    return m.build(task, params or {}, seed)


def models_for(task: ProblemType) -> list[str]:
    return sorted(n for n, m in MODELS.items() if task in m.tasks)


def default_models(task: ProblemType) -> list[str]:
    if task not in DEFAULTS:
        raise NotImplementedError(f"no models for {task.value} yet (see docs/roadmap.md)")
    return list(DEFAULTS[task])


NULL_MODEL = {ProblemType.REGRESSION: "mean"}
