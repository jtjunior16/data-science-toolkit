"""Feature selection inside folds: keep the k columns most associated with the target in the
rows the pipeline is fitted on (a fold's training rows), so validation rows never pick them."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def univariate_strength(X: pd.DataFrame, y: np.ndarray, classification: bool) -> pd.Series:
    """|Spearman| with a numeric target; best one-vs-rest |2*AUC - 1| for classes."""
    out = {}
    yv = np.asarray(y)
    yr = pd.Series(yv).rank().to_numpy()
    for c in X.columns:
        x = pd.Series(np.asarray(X[c], dtype=float))
        ok = x.notna().to_numpy()
        xr = x[ok].rank().to_numpy()
        if ok.sum() < 3 or np.std(xr) == 0:
            out[c] = 0.0
            continue
        if not classification:
            out[c] = abs(float(np.corrcoef(xr, yr[ok])[0, 1]))
            continue
        best = 0.0
        for k in np.unique(yv[ok]):
            pos = yv[ok] == k
            n1, n0 = pos.sum(), (~pos).sum()
            if n1 and n0:
                auc = (xr[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
                best = max(best, abs(2 * auc - 1))
        out[c] = best
    return pd.Series(out).fillna(0.0)


class TopKSelector(TransformerMixin, BaseEstimator):
    def __init__(self, k: int = 20, classification: bool = False):
        self.k = k
        self.classification = classification

    def fit(self, X, y):
        X = pd.DataFrame(X)
        y = np.asarray(y)
        if y.ndim == 2:  # multi-label: average strength over the labels
            strength = (
                sum(univariate_strength(X, y[:, j], self.classification) for j in range(y.shape[1]))
                / y.shape[1]
            )
        else:
            strength = univariate_strength(X, y, self.classification)
        self.scores_ = strength
        self.selected_ = list(strength.sort_values(ascending=False).index[: self.k])
        self.selected_ = [c for c in X.columns if c in self.selected_]  # keep input order
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "selected_")
        return pd.DataFrame(X, columns=self.feature_names_in_)[self.selected_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.selected_, dtype=object)
