"""Ordinal models: classes in a fixed order (codes 0..K-1, e.g. ratings 1 to 5). Each predicts
class probabilities, like a multiclass model, but uses the order.

- CumulativeOrdinal (Frank & Hall, 2001): one binary model per threshold, P(class > k); class
  probabilities are the differences. Turns any binary classifier into an ordinal model.
- RegressionOrdinal: a regressor on the class codes plus its cross-fitted residuals; a row's
  class probabilities are the shares of (prediction + residual) that round to each class.
  Turns any regressor into an ordinal model.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import KFold


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


def _from_exceed(exceed: np.ndarray) -> np.ndarray:
    """Class probabilities from P(class > k) for each threshold k (rows x K-1)."""
    exceed = np.minimum.accumulate(np.clip(exceed, 0, 1), axis=1)  # non-increasing in k
    upper = np.c_[np.ones(len(exceed)), exceed]
    lower = np.c_[exceed, np.zeros(len(exceed))]
    p = np.clip(upper - lower, 0, None)
    return p / p.sum(axis=1, keepdims=True)


class CumulativeOrdinal(ClassifierMixin, BaseEstimator):
    """One binary classifier per threshold between neighbouring classes."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        self.models_ = []
        for k in self.classes_[:-1]:
            self.models_.append(clone(self.estimator).fit(X, (y > k).astype(int)))
        return self

    def predict_proba(self, X):
        if len(self.classes_) == 1:
            return np.ones((len(X), 1))
        exceed = []
        for m in self.models_:
            proba = np.asarray(m.predict_proba(X), dtype=float)
            exceed.append(proba[:, list(m.classes_).index(1)])
        return _from_exceed(np.column_stack(exceed))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RegressionOrdinal(ClassifierMixin, BaseEstimator):
    """A regressor on the class codes; probabilities from its cross-fitted residuals."""

    def __init__(self, estimator=None, cv=5, random_state=None):
        self.estimator = estimator
        self.cv = cv
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y).astype(int)
        self.classes_ = np.unique(y)
        yf = y.astype(float)
        resid = np.empty(len(y))
        folds = KFold(min(self.cv, len(y)), shuffle=True, random_state=self.random_state)
        for tr, va in folds.split(X):
            m = clone(self.estimator).fit(_rows(X, tr), yf[tr])
            resid[va] = yf[va] - np.asarray(m.predict(_rows(X, va)), dtype=float)
        self.residuals_ = np.sort(resid)
        self.model_ = clone(self.estimator).fit(X, yf)
        return self

    def predict_proba(self, X):
        pred = np.asarray(self.model_.predict(X), dtype=float)
        k = len(self.classes_)
        if k == 1:
            return np.ones((len(pred), 1))
        cuts = (self.classes_[:-1] + self.classes_[1:]) / 2
        n = len(self.residuals_)
        # P(prediction + residual <= cut): the share of residuals at or below cut - prediction
        below = np.searchsorted(self.residuals_, cuts[None, :] - pred[:, None], side="right")
        cdf = np.c_[below, np.full(len(pred), n)]
        counts = np.diff(np.c_[np.zeros(len(pred)), cdf], axis=1)
        p = counts + 1 / k  # a little smoothing: no class gets probability 0
        return p / p.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
