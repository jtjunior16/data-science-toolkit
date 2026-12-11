"""Multi-label models: several 0/1 targets per row (tags), each with its own probability.

PerLabel fits one binary classifier per label (binary relevance) and predicts a rows x labels
matrix of P(label = 1). A label that is constant in the training rows predicts its constant.
"""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone


class PerLabel(ClassifierMixin, BaseEstimator):
    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        Y = np.asarray(y).astype(int)
        if Y.ndim != 2:
            raise ValueError("PerLabel needs a rows x labels target")
        self.models_ = []
        for j in range(Y.shape[1]):
            col = Y[:, j]
            if col.min() == col.max():
                self.models_.append(float(col[0]))  # constant in training: predict it
            else:
                self.models_.append(clone(self.estimator).fit(X, col))
        self.n_labels_ = Y.shape[1]
        return self

    def predict_proba(self, X):
        out = np.empty((len(X), self.n_labels_))
        for j, m in enumerate(self.models_):
            if isinstance(m, float):
                out[:, j] = m
            else:
                proba = np.asarray(m.predict_proba(X), dtype=float)
                out[:, j] = proba[:, list(m.classes_).index(1)]
        return out

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)
