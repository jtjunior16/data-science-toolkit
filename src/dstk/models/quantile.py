"""Quantile models: each predicts one column per level in `levels` (rows x levels, sorted
within each row so a lower level never gets a higher prediction).

- MarginalQuantiles: the training target's quantiles for every row (the null model).
- PerLevel: one copy of a model with a quantile loss per level (linear quantile
  regression, gradient boosting with a quantile loss).
- QuantileForest: a quantile regression forest (Meinshausen, 2006): a random forest whose
  leaves keep their training targets; a row's quantiles are weighted quantiles of the
  targets sharing its leaves.
- ResidualQuantiles: any point regressor plus quantiles of its cross-fitted residuals on the
  training rows (constant-width intervals). Turns every regressor into a quantile model.

Sorting each row (rearrangement; Chernozhukov, Fernandez-Val & Galichon, 2010) removes
quantile crossing and never makes the pinball loss worse.
"""

import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

DEFAULT_LEVELS = (0.1, 0.5, 0.9)


def level_column(level: float) -> str:
    """Prediction column for a level: 0.1 -> q10, 0.025 -> q2.5."""
    return f"q{level * 100:g}"


def middle_level(levels) -> int:
    """Index of the level closest to the median (what a single-output view shows)."""
    return int(np.argmin(np.abs(np.asarray(levels, float) - 0.5)))


def _levels(levels) -> np.ndarray:
    return np.asarray(levels if levels is not None else DEFAULT_LEVELS, dtype=float)


def weighted_quantiles(values: np.ndarray, weights: np.ndarray, levels) -> np.ndarray:
    """Quantiles of `values` under each row of `weights` (rows x len(values)): the smallest
    value whose cumulative weight reaches the level. Rows x levels."""
    order = np.argsort(values, kind="mergesort")
    return _sorted_quantiles(values[order], weights[:, order], levels)


def _sorted_quantiles(v: np.ndarray, w: np.ndarray, levels) -> np.ndarray:
    """weighted_quantiles for values already sorted ascending (weights in the same order)."""
    cdf = np.cumsum(w, axis=1)
    cdf /= cdf[:, -1:]
    out = np.empty((len(w), len(levels)))
    for j, q in enumerate(levels):
        idx = np.minimum((cdf < q - 1e-12).sum(axis=1), len(v) - 1)
        out[:, j] = v[idx]
    return out


class MarginalQuantiles(RegressorMixin, BaseEstimator):
    """The training target's quantiles, the same for every row."""

    def __init__(self, levels=DEFAULT_LEVELS):
        self.levels = levels

    def fit(self, X, y):
        self.quantiles_ = np.quantile(np.asarray(y, float), _levels(self.levels))
        return self

    def predict(self, X):
        return np.tile(self.quantiles_, (len(X), 1))


class PerLevel(RegressorMixin, BaseEstimator):
    """One clone of `estimator` per level, with `param` set to the level."""

    def __init__(self, estimator=None, param="quantile", levels=DEFAULT_LEVELS):
        self.estimator = estimator
        self.param = param
        self.levels = levels

    def fit(self, X, y):
        self.models_ = [
            clone(self.estimator).set_params(**{self.param: float(q)}).fit(X, y)
            for q in _levels(self.levels)
        ]
        return self

    def predict(self, X):
        out = np.column_stack([np.asarray(m.predict(X), float) for m in self.models_])
        return np.sort(out, axis=1)


class QuantileForest(RegressorMixin, BaseEstimator):
    """Quantile regression forest. Parameters as RandomForestRegressor's."""

    def __init__(
        self,
        levels=DEFAULT_LEVELS,
        n_estimators=300,
        min_samples_leaf=5,
        max_features=0.5,
        max_depth=None,
        n_jobs=-1,
        random_state=None,
    ):
        self.levels = levels
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.max_depth = max_depth
        self.n_jobs = n_jobs
        self.random_state = random_state

    def fit(self, X, y):
        self.forest_ = RandomForestRegressor(
            n_estimators=self.n_estimators,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            max_depth=self.max_depth,
            n_jobs=self.n_jobs,
            random_state=self.random_state,
        ).fit(X, y)
        y = np.asarray(y, float)
        order = np.argsort(y, kind="mergesort")
        self.y_sorted_ = y[order]
        nodes = [t.tree_.node_count for t in self.forest_.estimators_]
        self.offsets_ = np.r_[0, np.cumsum(nodes)[:-1]]
        self.n_nodes_ = int(np.sum(nodes))
        leaves = self.forest_.apply(X) + self.offsets_  # rows x trees, global node ids
        leaves = leaves[order]  # training rows in target order, so predict needn't sort
        n, t = leaves.shape
        member = sp.csr_matrix(
            (np.ones(n * t), (np.repeat(np.arange(n), t), leaves.ravel())),
            shape=(n, self.n_nodes_),
        )
        size = np.asarray(member.sum(axis=0)).ravel()
        size[size == 0] = 1
        # each leaf's training rows, weighted 1 / (leaf size x trees): nodes x train rows
        self.leaf_rows_ = (member @ sp.diags(1 / (size * t))).T.tocsr()
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X, batch: int = 2048):
        self.forest_.set_params(n_jobs=1 if len(X) < 1000 else self.n_jobs)  # small calls
        leaves = self.forest_.apply(X) + self.offsets_
        levels = _levels(self.levels)
        out = []
        for start in range(0, len(leaves), batch):
            block = leaves[start : start + batch]
            m, t = block.shape
            hit = sp.csr_matrix(
                (np.ones(m * t), (np.repeat(np.arange(m), t), block.ravel())),
                shape=(m, self.n_nodes_),
            )
            weights = (hit @ self.leaf_rows_).toarray()  # rows x train rows, each sums to 1
            out.append(_sorted_quantiles(self.y_sorted_, weights, levels))
        return np.vstack(out) if out else np.empty((0, len(levels)))


class ResidualQuantiles(RegressorMixin, BaseEstimator):
    """A point regressor plus quantiles of its cross-fitted residuals on the training rows.

    The residuals come from `cv` folds of the training rows (each residual from a model that
    didn't see that row), so the interval reflects out-of-sample error; the final model is
    fitted on all the training rows.
    """

    def __init__(self, estimator=None, levels=DEFAULT_LEVELS, cv=5, random_state=None):
        self.estimator = estimator
        self.levels = levels
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, float)
        resid = np.empty(len(y))
        folds = KFold(min(self.cv, len(y)), shuffle=True, random_state=self.random_state)
        for tr, va in folds.split(X):
            m = clone(self.estimator).fit(_rows(X, tr), y[tr])
            resid[va] = y[va] - np.asarray(m.predict(_rows(X, va)), float)
        self.residual_quantiles_ = np.quantile(resid, _levels(self.levels))
        self.model_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        point = np.asarray(self.model_.predict(X), float)
        return np.sort(point[:, None] + self.residual_quantiles_[None, :], axis=1)


def explained_model(est, index: int):
    """(single-output model, constant shift) behind one level's predictions, when `est` has
    one: PerLevel's model for that level (its prediction before crossing repair), or
    ResidualQuantiles' point model (each level is the point prediction plus a constant).
    None otherwise (the forest, the null model)."""
    mid = index
    if isinstance(est, PerLevel):
        return est.models_[mid], 0.0
    if isinstance(est, ResidualQuantiles):
        return est.model_, float(est.residual_quantiles_[mid])
    return None


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]
