"""Models behind one interface: a name in the config becomes a scikit-learn estimator.

    models:
      - mean                                  # a registered model, default settings
      - ridge
      - {model: random_forest, name: rf_deep, params: {min_samples_leaf: 2}}
      - {model: lightgbm, preprocess: {numeric: {impute: none}}}   # keep NaN for the model

One name serves every task it supports: `random_forest` is a regressor for regression and
a classifier for binary and multiclass tasks. For quantile tasks a model predicts one column
per level (`quantile.levels`): `random_forest` becomes a quantile regression forest, `hist_gb`,
`lightgbm` and `xgboost` use a quantile loss, and every other regressor predicts its point
estimate plus quantiles of its cross-fitted residuals (see `dstk.models.quantile`). For
ordinal tasks a classifier becomes one binary model per threshold and a regressor-only model
predicts the class codes with residual-based probabilities (`dstk.models.ordinal`); for
multi-label tasks a classifier is fitted once per label (`dstk.models.multilabel`).
Every model runs as Pipeline([preprocess, model]), so preprocessing is refitted on each
fold's training rows.

Defaults are fixed and conservative (small trees, strong regularisation): on small data
they beat noisy tuning. Linear, SVM and MLP regressors standardise the target internally,
so one regularisation strength suits any target scale. Classifiers are trained on class
codes 0..K-1 (the run engine encodes labels) and report probabilities.
Models from optional libraries (LightGBM, XGBoost, CatBoost) need the `boost` extra.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    Lasso,
    LinearRegression,
    LogisticRegression,
    PoissonRegressor,
    QuantileRegressor,
    Ridge,
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from dstk._optional import require
from dstk.models.baselines import (
    CompositeClassifier,
    CompositeRegressor,
    SingleFeatureClassifier,
    SingleFeatureRegressor,
)
from dstk.models.multilabel import PerLabel
from dstk.models.ordinal import CumulativeOrdinal, RegressionOrdinal
from dstk.models.quantile import (
    DEFAULT_LEVELS,
    MarginalQuantiles,
    PerLevel,
    QuantileForest,
    ResidualQuantiles,
)
from dstk.models.survival import CoxBoost, CoxPH, KaplanMeier, KNNSurvival, WeibullAFT
from dstk.models.unsupervised import (
    ArrayLOF,
    AutoGaussianMixture,
    AutoKMeans,
    ConstantScore,
    MeanOnly,
    OneCluster,
)
from dstk.problem import ProblemType

REG = ProblemType.REGRESSION
RANK = ProblemType.RANKING  # pointwise: every regressor scores rows, metrics rank them
BIN = ProblemType.BINARY
MULTI = ProblemType.MULTICLASS
QUANT = ProblemType.QUANTILE
ORD = ProblemType.ORDINAL
MULTILABEL = ProblemType.MULTILABEL
SURV = ProblemType.SURVIVAL
FCST = ProblemType.FORECAST  # regressors predict the change h steps ahead (dstk.forecast)
CLUS, PCA_T, ANOM = ProblemType.CLUSTERING, ProblemType.PCA, ProblemType.ANOMALY
CLF = (BIN, MULTI)


@dataclass(frozen=True)
class Spec:
    """How to build the model for one task."""

    make: Callable[[dict[str, Any], int], Any]
    defaults: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelDef:
    name: str
    family: str  # baseline, linear, trees, boosting, neighbors, svm, neural net
    description: str
    specs: dict[ProblemType, Spec]
    requires: tuple[str, str] | None = None  # (module, extra)

    @property
    def tasks(self) -> frozenset[ProblemType]:
        return frozenset(self.specs)

    def defaults_for(self, task: ProblemType) -> dict[str, Any]:
        return dict(self.specs[task].defaults)

    def build(self, task: ProblemType, params: dict, seed: int, levels=None, times=None):
        if self.requires:
            require(*self.requires)
        spec = self.specs[task]
        est = spec.make({**spec.defaults, **params}, seed)
        if task is QUANT:
            est.set_params(levels=tuple(levels or DEFAULT_LEVELS))
        if task is SURV and times is not None:
            est.set_params(times=tuple(times))
        return est


MODELS: dict[str, ModelDef] = {}
DEFAULTS: dict[ProblemType, list[str]] = {
    REG: ["mean", "single_feature", "composite", "ridge", "random_forest", "hist_gb"],
    BIN: ["majority", "single_feature", "composite", "logistic", "random_forest", "hist_gb"],
    MULTI: ["majority", "single_feature", "logistic", "random_forest", "hist_gb"],
    RANK: ["mean", "single_feature", "composite", "ridge", "random_forest", "hist_gb"],
    QUANT: ["marginal", "ridge", "linear_quantile", "random_forest", "hist_gb"],
    ORD: ["majority", "ridge", "logistic", "random_forest", "hist_gb"],
    MULTILABEL: ["majority", "logistic", "random_forest", "hist_gb"],
    SURV: ["kaplan_meier", "cox", "weibull", "knn"],
    FCST: ["naive", "drift", "ridge", "random_forest", "hist_gb"],
    CLUS: ["one_cluster", "kmeans", "gaussian_mixture"],
    PCA_T: ["no_components", "pca"],
    ANOM: ["constant_score", "isolation_forest", "lof"],
}
NULL_MODEL = {
    REG: "mean",
    BIN: "majority",
    MULTI: "majority",
    RANK: "mean",
    QUANT: "marginal",
    ORD: "majority",
    MULTILABEL: "majority",
    SURV: "kaplan_meier",
    FCST: "naive",
    CLUS: "one_cluster",
    PCA_T: "no_components",
    ANOM: "constant_score",
}


def register(model: ModelDef) -> ModelDef:
    if model.name in MODELS:
        raise ValueError(f"model {model.name!r} is already registered")
    MODELS[model.name] = model
    return model


def _plain(cls, seeded=False, scaled_y=False, seed_arg="random_state"):
    """A builder: cls(**params), optionally seeded and with a standardised target."""

    def make(params, seed):
        kw = dict(params)
        if seeded:
            kw.setdefault(seed_arg, seed)
        est = cls(**kw)
        return (
            TransformedTargetRegressor(regressor=est, transformer=StandardScaler())
            if (scaled_y)
            else est
        )

    return make


def _residual(make):
    """A quantile builder from a point-regressor builder: residual quantiles."""

    def build(params, seed):
        return ResidualQuantiles(make(params, seed), random_state=seed)

    return build


def _wrap(cls, make, **kw):
    """A builder that wraps another builder's estimator in cls (ordinal, multi-label)."""

    def build(params, seed):
        return cls(make(params, seed), **kw)

    return build


def _reg_ordinal(make):
    def build(params, seed):
        return RegressionOrdinal(make(params, seed), random_state=seed)

    return build


def add(name, family, description, reg=None, clf=None, clf_tasks=CLF, requires=None, quant=None):
    """Register a model. reg / clf / quant: (builder, defaults) for regression /
    classification / quantile. A regressor without its own quantile builder serves quantile
    tasks through residual quantiles. A classifier serves ordinal tasks through one binary
    model per threshold and multi-label tasks through one model per label; a regressor-only
    model serves ordinal tasks through residual-based class probabilities."""
    specs = {}
    if reg:
        specs[REG] = specs[RANK] = specs[FCST] = Spec(*reg)
        specs[QUANT] = Spec(_residual(reg[0]), reg[1])
        specs[ORD] = Spec(_reg_ordinal(reg[0]), reg[1])
    if clf:
        specs[ORD] = Spec(_wrap(CumulativeOrdinal, clf[0]), clf[1])
        specs[MULTILABEL] = Spec(_wrap(PerLabel, clf[0]), clf[1])
    if quant:
        specs[QUANT] = Spec(*quant)
    if clf:
        for t in clf_tasks:
            specs[t] = Spec(*clf)
    return register(ModelDef(name, family, description, specs, requires))


TREE = {"n_estimators": 300, "min_samples_leaf": 5, "max_features": 0.5, "n_jobs": -1}
HGB = {
    "max_iter": 300,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
}

_SKLEARN = tuple(int(x) for x in sklearn.__version__.split(".")[:2])


def _logistic(params, seed):
    """Penalty given as C (inverse strength); scikit-learn 1.10+ takes alpha = 1 / C."""
    kw = dict(params)
    if _SKLEARN >= (1, 10) and "C" in kw:
        kw["alpha"] = 1 / kw.pop("C")
    return LogisticRegression(**kw)


def _svc(params, seed):
    """SVC scores turned into probabilities by Platt scaling, cross-fitted on the training
    rows (scikit-learn's replacement for the deprecated SVC(probability=True))."""
    svc = SVC(random_state=seed, **params)
    return CalibratedClassifierCV(svc, method="sigmoid", cv=5, ensemble=False)


# --- baselines ---------------------------------------------------------------------------
add(
    "mean",
    "baseline",
    "Predicts the training mean (the regression null model).",
    reg=(_plain(DummyRegressor), {"strategy": "mean"}),
)
add(
    "majority",
    "baseline",
    "Predicts the most common training class, with the training class shares as "
    "probabilities (the classification null model).",
    clf=(_plain(DummyClassifier), {"strategy": "prior"}),
)
add(
    "single_feature",
    "baseline",
    "A straight line (regression) or logistic curve (classification) on the one feature "
    "most associated with the target in training.",
    reg=(_plain(SingleFeatureRegressor), {}),
    clf=(_plain(SingleFeatureClassifier), {}),
)
add(
    "composite",
    "baseline",
    "Equal-weighted average of all standardised features, each signed by its training "
    "correlation with the target, mapped onto the target with one line or logistic curve.",
    reg=(_plain(CompositeRegressor), {}),
    clf=(_plain(CompositeClassifier), {}),
    clf_tasks=(BIN,),
)

add(
    "marginal",
    "baseline",
    "Predicts the training target's quantiles for every row (the quantile null model).",
    quant=(_plain(MarginalQuantiles), {}),
)

# --- linear and GLM ------------------------------------------------------------------------
add("ols", "linear", "Ordinary least squares.", reg=(_plain(LinearRegression), {}))
add(
    "ridge",
    "linear",
    "Least squares with an L2 penalty (shrinks coefficients).",
    reg=(_plain(Ridge, scaled_y=True), {"alpha": 1.0}),
)
add(
    "lasso",
    "linear",
    "Least squares with an L1 penalty (sets some coefficients to zero).",
    reg=(_plain(Lasso, scaled_y=True), {"alpha": 0.01, "max_iter": 10_000}),
)
add(
    "elastic_net",
    "linear",
    "Least squares with L1 and L2 penalties.",
    reg=(_plain(ElasticNet, scaled_y=True), {"alpha": 0.01, "l1_ratio": 0.5, "max_iter": 10_000}),
)
add(
    "poisson",
    "linear",
    "Poisson GLM (log link) for counts and other non-negative targets.",
    reg=(_plain(PoissonRegressor), {"alpha": 1e-3, "max_iter": 1000}),
)
add(
    "logistic",
    "linear",
    "Logistic regression with an L2 penalty: a linear model of the log-odds.",
    clf=(_logistic, {"C": 1.0, "max_iter": 2000}),
)


def _linear_quantile(params, seed):
    """Linear quantile regression on a standardised target, one model per level."""
    qr = QuantileRegressor(solver="highs", **params)
    return PerLevel(
        TransformedTargetRegressor(regressor=qr, transformer=StandardScaler()),
        "regressor__quantile",
    )


add(
    "linear_quantile",
    "linear",
    "Linear quantile regression: a straight line for each level, fitted with the pinball loss "
    "and an L1 penalty.",
    quant=(_linear_quantile, {"alpha": 0.01}),
)

# --- trees ---------------------------------------------------------------------------------
add(
    "random_forest",
    "trees",
    "Average of many deep decision trees.",
    reg=(_plain(RandomForestRegressor, seeded=True), TREE),
    clf=(_plain(RandomForestClassifier, seeded=True), TREE),
    quant=(_plain(QuantileForest, seeded=True), TREE),
)
add(
    "extra_trees",
    "trees",
    "Random forest with random split points.",
    reg=(_plain(ExtraTreesRegressor, seeded=True), TREE),
    clf=(_plain(ExtraTreesClassifier, seeded=True), TREE),
)
add(
    "hist_gb",
    "boosting",
    "scikit-learn's gradient boosting: small trees added one by one, each fixing the last.",
    reg=(_plain(HistGradientBoostingRegressor, seeded=True), HGB),
    clf=(_plain(HistGradientBoostingClassifier, seeded=True), HGB),
    quant=(
        lambda p, s: PerLevel(HistGradientBoostingRegressor(loss="quantile", random_state=s, **p)),
        HGB,
    ),
)

# --- neighbours, SVM, MLP --------------------------------------------------------------------
KNN = {"n_neighbors": 15, "weights": "distance"}
add(
    "knn",
    "neighbors",
    "Average target (or class shares) of the k most similar training rows.",
    reg=(_plain(KNeighborsRegressor), KNN),
    clf=(_plain(KNeighborsClassifier), KNN),
)
add(
    "svm",
    "svm",
    "Support vector machine with an RBF kernel.",
    reg=(_plain(SVR, scaled_y=True), {"C": 1.0}),
    clf=(_svc, {"C": 1.0}),
)
MLP = {"hidden_layer_sizes": (64, 32), "alpha": 1e-3, "early_stopping": True, "max_iter": 500}
add(
    "mlp",
    "neural net",
    "A small feed-forward neural network (scikit-learn), stopped early on held-out rows.",
    reg=(_plain(MLPRegressor, seeded=True, scaled_y=True), MLP),
    clf=(_plain(MLPClassifier, seeded=True), MLP),
)


# --- optional boosting libraries ---------------------------------------------------------------
def _lib(module: str, cls_name: str, seed_arg: str = "random_state", **fixed):
    def make(params, seed):
        cls = getattr(require(module, "boost"), cls_name)
        return cls(**{seed_arg: seed, **fixed, **params})

    return make


def _per_level(make, param: str):
    def build(params, seed):
        return PerLevel(make(params, seed), param)

    return build


LGBM = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 15,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "verbose": -1,
}
XGB = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "max_depth": 4,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
}
CAT = {
    "iterations": 300,
    "learning_rate": 0.05,
    "depth": 4,
    "verbose": 0,
    "allow_writing_files": False,
}
add(
    "lightgbm",
    "boosting",
    "LightGBM gradient boosting.",
    reg=(_lib("lightgbm", "LGBMRegressor"), LGBM),
    clf=(_lib("lightgbm", "LGBMClassifier"), LGBM),
    quant=(_per_level(_lib("lightgbm", "LGBMRegressor", objective="quantile"), "alpha"), LGBM),
    requires=("lightgbm", "boost"),
)
add(
    "xgboost",
    "boosting",
    "XGBoost gradient boosting.",
    reg=(_lib("xgboost", "XGBRegressor"), XGB),
    clf=(_lib("xgboost", "XGBClassifier"), XGB),
    quant=(
        _per_level(
            _lib("xgboost", "XGBRegressor", objective="reg:quantileerror"), "quantile_alpha"
        ),
        XGB,
    ),
    requires=("xgboost", "boost"),
)
add(
    "catboost",
    "boosting",
    "CatBoost gradient boosting.",
    reg=(_lib("catboost", "CatBoostRegressor", "random_seed"), CAT),
    clf=(_lib("catboost", "CatBoostClassifier", "random_seed"), CAT),
    requires=("catboost", "boost"),
)


# --- lookup ------------------------------------------------------------------------------------
def get_model(name: str) -> ModelDef:
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {', '.join(sorted(MODELS))}")
    return MODELS[name]


def make_estimator(
    name: str,
    task: ProblemType,
    params: dict | None = None,
    seed: int = 0,
    levels=None,
    times=None,
):
    """The model's estimator for `task`. levels: quantile tasks' levels (default 0.1/0.5/0.9);
    times: survival tasks' prediction times."""
    m = get_model(name)
    if task not in m.tasks:
        raise ValueError(f"model {name!r} doesn't support {task.value} tasks")
    return m.build(task, params or {}, seed, levels, times)


def models_for(task: ProblemType) -> list[str]:
    return sorted(n for n, m in MODELS.items() if task in m.tasks)


def default_models(task: ProblemType) -> list[str]:
    if task not in DEFAULTS:
        raise NotImplementedError(f"no models for {task.value} yet (see docs/roadmap.md)")
    return list(DEFAULTS[task])


# --- ensembles and tuning grids ------------------------------------------------------------------
def _not_direct(params, seed):
    raise TypeError("ensembles are built by the run engine from their members")


register(
    ModelDef(
        "ensemble",
        "ensemble",
        "Combines other models' predictions: an equal-weighted average (method: mean) or "
        "weights learned on out-of-fold predictions inside each fold (method: stack).",
        {t: Spec(_not_direct) for t in (REG, BIN, MULTI, RANK, QUANT, ORD, MULTILABEL, SURV, FCST)},
    )
)

# --- forecasting (models predict the change from the current value) ------------------------------
register(
    ModelDef(
        "naive",
        "baseline",
        "Forecasts no change: the value h steps ahead equals today's (the forecast null model).",
        {FCST: Spec(_plain(DummyRegressor), {"strategy": "constant", "constant": 0.0})},
    )
)
register(
    ModelDef(
        "drift",
        "baseline",
        "Forecasts the average change over h steps seen in training, added to today's value.",
        {FCST: Spec(_plain(DummyRegressor), {"strategy": "mean"})},
    )
)


# --- unsupervised ---------------------------------------------------------------------------------
def _unsup(name, family, description, task, make, defaults=None):
    register(ModelDef(name, family, description, {task: Spec(make, defaults or {})}))


_unsup(
    "one_cluster",
    "baseline",
    "Every row in one cluster (the clustering null model).",
    CLUS,
    _plain(OneCluster),
)
_unsup(
    "kmeans",
    "clustering",
    "k-means: each row joins the nearest of k centres; k chosen by silhouette on the training "
    "rows unless n_clusters is set.",
    CLUS,
    _plain(AutoKMeans, seeded=True),
    {"n_clusters": None, "max_clusters": 8},
)
_unsup(
    "gaussian_mixture",
    "clustering",
    "Gaussian mixture: clusters as overlapping bell shapes; the number chosen by BIC on the "
    "training rows unless n_clusters is set.",
    CLUS,
    _plain(AutoGaussianMixture, seeded=True),
    {"n_clusters": None, "max_clusters": 8},
)
_unsup(
    "no_components",
    "baseline",
    "No components: every row rebuilt as the training mean (the PCA null model).",
    PCA_T,
    _plain(MeanOnly),
)
_unsup(
    "pca",
    "linear",
    "Principal component analysis: the fewest directions that keep n_components of the "
    "variance (a share), or that many components (a whole number).",
    PCA_T,
    _plain(PCA, seeded=True),
    {"n_components": 0.9},
)
_unsup(
    "constant_score",
    "baseline",
    "The same anomaly score for every row (the anomaly null model).",
    ANOM,
    _plain(ConstantScore),
)
_unsup(
    "isolation_forest",
    "trees",
    "Isolation forest: rows that random splits isolate quickly are unusual.",
    ANOM,
    _plain(IsolationForest, seeded=True),
    {"n_estimators": 200},
)
_unsup(
    "lof",
    "neighbors",
    "Local outlier factor: rows in much sparser neighbourhoods than their neighbours are unusual.",
    ANOM,
    _plain(ArrayLOF),
    {"n_neighbors": 20, "novelty": True},
)

# --- survival ----------------------------------------------------------------------------------
register(
    ModelDef(
        "kaplan_meier",
        "baseline",
        "The Kaplan-Meier survival curve of the training rows, the same for every row (the "
        "survival null model).",
        {SURV: Spec(_plain(KaplanMeier))},
    )
)
register(
    ModelDef(
        "cox",
        "linear",
        "Cox proportional hazards: each feature multiplies the hazard by a fixed factor; L2 "
        "penalty, Breslow baseline.",
        {SURV: Spec(_plain(CoxPH), {"alpha": 1.0})},
    )
)
register(
    ModelDef(
        "weibull",
        "linear",
        "Weibull accelerated failure time: features stretch or shrink the time to the event "
        "by a fixed factor; a smooth parametric curve.",
        {SURV: Spec(_plain(WeibullAFT), {"alpha": 1.0})},
    )
)
MODELS["knn"].specs[SURV] = Spec(_plain(KNNSurvival), {"n_neighbors": 50})


def _cox_boost(params, seed):
    xgb = require("xgboost", "boost")
    model = xgb.XGBRegressor(objective="survival:cox", random_state=seed, **params)
    return CoxBoost(model)


# shallower and shorter than the regression defaults: the Breslow baseline is fitted to the
# booster's training scores, which an over-fitted booster spreads too far
XGB_COX = {**XGB, "n_estimators": 150, "max_depth": 2, "min_child_weight": 5}
MODELS["xgboost"].specs[SURV] = Spec(_cox_boost, XGB_COX)

# Small, conservative grids for `tune: true`, centred on each model's default. Searched on
# inner folds inside every outer fold (nested), so a tuned run's score stays honest.
GRIDS: dict[str, dict[str, list]] = {
    "ridge": {"alpha": [0.1, 1.0, 10.0]},
    "lasso": {"alpha": [0.001, 0.01, 0.1]},
    "elastic_net": {"alpha": [0.001, 0.01, 0.1], "l1_ratio": [0.2, 0.5, 0.8]},
    "poisson": {"alpha": [1e-4, 1e-3, 1e-2]},
    "linear_quantile": {"alpha": [0.001, 0.01, 0.1]},
    "cox": {"alpha": [0.1, 1.0, 10.0]},
    "weibull": {"alpha": [0.1, 1.0, 10.0]},
    "logistic": {"C": [0.1, 1.0, 10.0]},
    "random_forest": {"min_samples_leaf": [2, 5, 20], "max_features": [0.3, 0.5, 1.0]},
    "extra_trees": {"min_samples_leaf": [2, 5, 20], "max_features": [0.3, 0.5, 1.0]},
    "hist_gb": {"learning_rate": [0.03, 0.1], "max_leaf_nodes": [7, 15, 31]},
    "lightgbm": {"learning_rate": [0.03, 0.1], "num_leaves": [7, 15, 31]},
    "xgboost": {"learning_rate": [0.03, 0.1], "max_depth": [2, 4, 6]},
    "catboost": {"learning_rate": [0.03, 0.1], "depth": [2, 4, 6]},
    "knn": {"n_neighbors": [5, 15, 50]},
    "svm": {"C": [0.3, 1.0, 3.0]},
    "mlp": {"alpha": [1e-4, 1e-3, 1e-2]},
}


def grid_for(name: str, tune) -> dict[str, list]:
    """The search grid for a model entry's `tune` setting."""
    if isinstance(tune, dict):
        return tune
    if name not in GRIDS:
        raise ValueError(f"model {name!r} has no built-in grid; give tune: {{param: [values]}}")
    return GRIDS[name]
