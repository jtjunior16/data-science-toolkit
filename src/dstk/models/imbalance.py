"""Class imbalance and probability calibration for classifiers, inside one fit.

`ImbalancedClassifier` wraps any classifier:
- class_weight="balanced": the model is fitted with weights n / (k * n_class), so each class
  counts equally.
- resample="over" / "under": the model's training rows are randomly over-sampled (smaller
  classes duplicated up to the largest) or under-sampled (larger classes cut to the smallest).
- calibrate="sigmoid" / "isotonic": probabilities are mapped back onto observed rates.

Weights and resampling change what the model learns, and they also push its probabilities
towards a balanced world. Calibration undoes that: its mapping is learned by cross-fitting on
the original, unweighted, unresampled rows (the model is fitted on the other splits, with
weights or resampling, and predicts the held-out split). So "balanced + calibrated" gives a
model that pays attention to the rare class and probabilities that match real rates.

Everything happens inside `fit`, on the rows it is given: in cross-validation that is the
fold's training rows, so validation rows never shape weights, resampling or calibration.
"""

import inspect

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted

_EPS = 1e-6


def balanced_weights(y: np.ndarray) -> np.ndarray:
    classes, inverse, counts = np.unique(y, return_inverse=True, return_counts=True)
    return len(y) / (len(classes) * counts[inverse])


def resample_rows(y: np.ndarray, how: str, rng: np.random.Generator) -> np.ndarray:
    """Row positions after random over- or under-sampling to equal class sizes."""
    if how == "none":
        return np.arange(len(y))
    classes, counts = np.unique(y, return_counts=True)
    target = counts.max() if how == "over" else counts.min()
    out = []
    for c in classes:
        members = np.flatnonzero(y == c)
        if how == "over":
            extra = rng.choice(members, target - len(members), replace=True)
            out.append(np.concatenate([members, extra]))
        else:
            out.append(rng.choice(members, target, replace=False))
    return np.sort(np.concatenate(out))


def accepts_weights(est) -> bool:
    return "sample_weight" in inspect.signature(est.fit).parameters


def _rows(X, idx):
    return X.iloc[idx] if hasattr(X, "iloc") else X[idx]


class ImbalancedClassifier(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        estimator=None,
        class_weight: str = "none",
        resample: str = "none",
        calibrate: str = "none",
        cv: int = 3,
        random_state: int = 0,
    ):
        self.estimator = estimator
        self.class_weight = class_weight
        self.resample = resample
        self.calibrate = calibrate
        self.cv = cv
        self.random_state = random_state

    def _fit_base(self, X, y, rng):
        idx = resample_rows(y, self.resample, rng)
        Xr, yr = _rows(X, idx), y[idx]
        est = clone(self.estimator)
        if self.class_weight == "balanced":
            if not accepts_weights(est):
                name = type(est).__name__
                raise ValueError(f"{name} can't take class weights; use classification.resample")
            return est.fit(Xr, yr, sample_weight=balanced_weights(yr))
        return est.fit(Xr, yr)

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        self.classes_ = np.unique(y)
        if self.calibrate != "none":
            self.calibrators_ = self._fit_calibrators(X, y, rng)
            # no exact 0 or 1: half an observation's worth of doubt (isotonic can hit both)
            self.floor_ = 0.5 / len(y)
        self.estimator_ = self._fit_base(X, y, rng)
        self.n_features_in_ = getattr(self.estimator_, "n_features_in_", None)
        return self

    def _fit_calibrators(self, X, y, rng):
        """Out-of-fold base probabilities on the original rows, then one map per class."""
        n_splits = min(self.cv, int(np.bincount(np.searchsorted(self.classes_, y)).min()))
        if n_splits < 2:
            raise ValueError("calibration needs at least 2 rows of every class in training")
        oof = np.zeros((len(y), len(self.classes_)))
        skf = StratifiedKFold(n_splits, shuffle=True, random_state=self.random_state)
        for tr, te in skf.split(np.zeros(len(y)), y):
            base = self._fit_base(_rows(X, tr), y[tr], rng)
            oof[te] = self._aligned(base, _rows(X, te))
        cols = range(1, 2) if len(self.classes_) == 2 else range(len(self.classes_))
        maps = {}
        for k in cols:
            target = (y == self.classes_[k]).astype(int)
            if self.calibrate == "isotonic":
                m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
                maps[k] = m.fit(oof[:, k], target)
            else:
                maps[k] = LogisticRegression().fit(_logit(oof[:, k]), target)
        return maps

    def _aligned(self, est, X) -> np.ndarray:
        """Probabilities in self.classes_ order, zero for a class the model never saw."""
        proba = est.predict_proba(X)
        out = np.zeros((proba.shape[0], len(self.classes_)))
        out[:, np.searchsorted(self.classes_, est.classes_)] = proba
        return out

    def predict_proba(self, X):
        check_is_fitted(self, "estimator_")
        p = self._aligned(self.estimator_, X)
        if self.calibrate == "none":
            return p
        out = np.zeros_like(p)
        for k, m in self.calibrators_.items():
            if self.calibrate == "isotonic":
                out[:, k] = m.predict(p[:, k])
            else:
                out[:, k] = m.predict_proba(_logit(p[:, k]))[:, 1]
        out = np.clip(out, self.floor_, 1 - self.floor_)
        if len(self.classes_) == 2:
            out[:, 0] = 1 - out[:, 1]
            return out
        total = out.sum(axis=1, keepdims=True)
        return np.where(total > 0, out / np.where(total > 0, total, 1), 1 / out.shape[1])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))[:, None]
