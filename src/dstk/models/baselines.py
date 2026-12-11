"""Baselines every real model has to beat. They see preprocessed features, like any model."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression
from sklearn.utils.validation import check_is_fitted


def _corr_with(X: pd.DataFrame, y: np.ndarray) -> pd.Series:
    """Spearman correlation of each column with y (0 where undefined)."""
    yr = pd.Series(y).rank().to_numpy()
    out = {}
    for c in X.columns:
        x = X[c].rank().to_numpy()
        ok = ~np.isnan(x)
        if ok.sum() < 3 or np.std(x[ok]) == 0:
            out[c] = 0.0
        else:
            out[c] = float(np.corrcoef(x[ok], yr[ok])[0, 1])
    return pd.Series(out).fillna(0.0)


def _line(score: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares intercept and slope of y on score (slope 0 if score is constant)."""
    s = np.nan_to_num(score)
    if np.std(s) == 0:
        return float(np.mean(y)), 0.0
    slope, intercept = np.polyfit(s, y, 1)
    return float(intercept), float(slope)


class SingleFeatureRegressor(RegressorMixin, BaseEstimator):
    """A straight line on the one feature most rank-correlated with the target in training."""

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y, dtype=float)
        corr = _corr_with(X, y)
        self.feature_ = str(corr.abs().idxmax())
        self.intercept_, self.slope_ = _line(X[self.feature_].to_numpy(dtype=float), y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        check_is_fitted(self, "feature_")
        x = np.nan_to_num(pd.DataFrame(X)[self.feature_].to_numpy(dtype=float))
        return self.intercept_ + self.slope_ * x


class CompositeRegressor(RegressorMixin, BaseEstimator):
    """Equal-weighted composite: every feature standardised, signed by its training
    correlation with the target, averaged; then one straight line onto the target."""

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True).astype(float)
        y = np.asarray(y, dtype=float)
        self.mean_ = X.mean()
        self.std_ = X.std(ddof=0).replace(0, np.nan)
        self.sign_ = np.sign(_corr_with(X, y))
        self.intercept_, self.slope_ = _line(self._score(X), y)
        self.n_features_in_ = X.shape[1]
        return self

    def _score(self, X: pd.DataFrame) -> np.ndarray:
        z = (X.astype(float) - self.mean_) / self.std_
        used = self.sign_[self.sign_ != 0].index
        if len(used) == 0:
            return np.zeros(len(X))
        return (z[used] * self.sign_[used]).mean(axis=1, skipna=True).to_numpy()

    def predict(self, X):
        check_is_fitted(self, "sign_")
        return self.intercept_ + self.slope_ * np.nan_to_num(self._score(pd.DataFrame(X)))


def _auc_strength(x: np.ndarray, y: np.ndarray) -> float:
    """Best one-vs-rest |2*AUC - 1| of x over the classes in y (0 if undefined)."""
    ok = ~np.isnan(x)
    x, y = x[ok], y[ok]
    if len(x) < 3 or np.std(x) == 0:
        return 0.0
    ranks = pd.Series(x).rank().to_numpy()
    best = 0.0
    for c in np.unique(y):
        pos = y == c
        n1, n0 = pos.sum(), (~pos).sum()
        if n1 and n0:
            auc = (ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
            best = max(best, abs(2 * auc - 1))
    return best


class SingleFeatureClassifier(ClassifierMixin, BaseEstimator):
    """A logistic curve on the one feature that best separates the classes in training."""

    def fit(self, X, y):
        X = pd.DataFrame(X).reset_index(drop=True)
        y = np.asarray(y)
        strength = {c: _auc_strength(X[c].to_numpy(dtype=float), y) for c in X.columns}
        self.feature_ = str(max(strength, key=strength.get))
        self.model_ = LogisticRegression(max_iter=1000).fit(self._x(X), y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = X.shape[1]
        return self

    def _x(self, X) -> np.ndarray:
        return np.nan_to_num(pd.DataFrame(X)[self.feature_].to_numpy(dtype=float))[:, None]

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(self._x(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CompositeClassifier(ClassifierMixin, BaseEstimator):
    """Binary: the equal-weighted signed composite score, through one logistic curve."""

    def fit(self, X, y):
        y = np.asarray(y)
        if len(np.unique(y)) != 2:
            raise ValueError("the composite classifier is for binary targets")
        self.score_ = CompositeRegressor().fit(X, (y == np.unique(y)[1]).astype(float))
        self.model_ = LogisticRegression(max_iter=1000).fit(self._x(X), y)
        self.classes_ = self.model_.classes_
        self.n_features_in_ = pd.DataFrame(X).shape[1]
        return self

    def _x(self, X) -> np.ndarray:
        return np.nan_to_num(self.score_._score(pd.DataFrame(X)))[:, None]

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        return self.model_.predict_proba(self._x(X))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
