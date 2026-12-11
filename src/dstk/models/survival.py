"""Survival (time-to-event) models. The target is a duration plus an event flag (1 = the event
was seen, 0 = censored: the row left the study first, so we only know the event came later).

Every model predicts S(t | x), the probability of no event by time t, at the fixed times in
`times` (a rows x times matrix, non-increasing along each row). fit(X, y) takes y as a rows x 2
array: [duration, event].

- KaplanMeier: one survival curve for everyone (the null model).
- CoxPH: Cox proportional hazards with an L2 penalty; Breslow baseline hazard.
- WeibullAFT: Weibull accelerated failure time, a parametric linear model, by maximum
  likelihood with an L2 penalty.
- KNNSurvival: the Kaplan-Meier curve of each row's k nearest training rows (non-linear).
- CoxBoost: a gradient-boosted Cox model (XGBoost's `survival:cox`) with a Breslow baseline.
"""

import numpy as np
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, clone
from sklearn.neighbors import NearestNeighbors


def split_y(y) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y, dtype=float)
    return y[:, 0], y[:, 1].astype(bool)


def km_curve(time: np.ndarray, event: np.ndarray, at: np.ndarray, weights=None) -> np.ndarray:
    """Kaplan-Meier survival at each of `at` (optionally weighted rows)."""
    w = np.ones(len(time)) if weights is None else np.asarray(weights, float)
    order = np.argsort(time, kind="mergesort")
    t, e, w = time[order], event[order], w[order]
    uniq, start = np.unique(t, return_index=True)
    at_risk = w[::-1].cumsum()[::-1][start]
    deaths = np.add.reduceat(w * e, start)
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(at_risk > 0, 1 - deaths / at_risk, 1.0)
    surv = np.cumprod(factor)
    idx = np.searchsorted(uniq, at, side="right") - 1
    return np.where(idx >= 0, surv[np.maximum(idx, 0)], 1.0)


def breslow(time: np.ndarray, event: np.ndarray, risk: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Breslow baseline cumulative hazard H0 at `at`, for linear predictors exp(risk)."""
    order = np.argsort(time, kind="mergesort")
    t, e, r = time[order], event[order], np.exp(risk[order])
    uniq, start = np.unique(t, return_index=True)
    risk_sum = r[::-1].cumsum()[::-1][start]
    deaths = np.add.reduceat(e.astype(float), start)
    h0 = np.cumsum(deaths / risk_sum)
    idx = np.searchsorted(uniq, at, side="right") - 1
    return np.where(idx >= 0, h0[np.maximum(idx, 0)], 0.0)


def _times(times) -> np.ndarray:
    if times is None:
        raise ValueError("a survival model needs the times to predict at (set by the run engine)")
    return np.asarray(times, dtype=float)


class KaplanMeier(BaseEstimator):
    def __init__(self, times=None):
        self.times = times

    def fit(self, X, y):
        t, e = split_y(y)
        self.survival_ = km_curve(t, e, _times(self.times))
        return self

    def predict(self, X):
        return np.tile(self.survival_, (len(X), 1))


class CoxPH(BaseEstimator):
    """Cox proportional hazards (Breslow ties), L2 penalty alpha on the coefficients."""

    def __init__(self, times=None, alpha=1.0, max_iter=200):
        self.times = times
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        Xv = np.asarray(X, dtype=float)
        t, e = split_y(y)
        order = np.argsort(-t, kind="mergesort")  # longest first: risk sets are prefixes
        Xs, es, ts = Xv[order], e[order], t[order]
        # rows tied in time share the risk set of the first of them
        last = np.r_[np.flatnonzero(ts[1:] != ts[:-1]), len(ts) - 1]
        group_end = np.repeat(last, np.diff(np.r_[-1, last]))
        n = len(t)

        def loss(b):
            eta = Xs @ b
            m = eta.max()
            w = np.exp(eta - m)
            cw = np.cumsum(w)[group_end]
            cwx = np.cumsum(w[:, None] * Xs, axis=0)[group_end]
            ll = np.sum(es * (eta - m - np.log(cw)))
            grad = Xs[es].sum(axis=0) - (cwx[es] / cw[es, None]).sum(axis=0)
            pen = 0.5 * self.alpha * b @ b
            return (-ll + pen) / n, (-grad + self.alpha * b) / n

        res = minimize(
            loss,
            np.zeros(Xv.shape[1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter},
        )
        self.coef_ = res.x
        self.baseline_ = breslow(t, e, Xv @ self.coef_, _times(self.times))
        return self

    def predict(self, X):
        eta = np.asarray(X, dtype=float) @ self.coef_
        return np.exp(-np.outer(np.exp(eta), self.baseline_))


class WeibullAFT(BaseEstimator):
    """log T = b0 + x.b + sigma * W, W standard extreme-value; censored rows add log S."""

    def __init__(self, times=None, alpha=1.0, max_iter=500):
        self.times = times
        self.alpha = alpha
        self.max_iter = max_iter

    def fit(self, X, y):
        Xv = np.asarray(X, dtype=float)
        t, e = split_y(y)
        e = e.astype(float)
        logt = np.log(np.maximum(t, 1e-12))
        n, p = Xv.shape

        def loss(theta):
            b0, b, log_s = theta[0], theta[1 : p + 1], theta[-1]
            s = np.exp(log_s)
            z = (logt - b0 - Xv @ b) / s
            ez = np.exp(np.clip(z, -50, 50))
            ll = np.sum(e * (z - log_s) - ez)  # log density (events) / log survival (all)
            dz = e - ez  # d ll / d z
            g_b0 = -np.sum(dz) / s
            g_b = -(Xv.T @ dz) / s
            g_ls = np.sum(-e - dz * z)
            grad = -np.r_[g_b0, g_b, g_ls] + np.r_[0, self.alpha * b, 0]
            return (-ll + 0.5 * self.alpha * b @ b) / n, grad / n

        start = np.r_[logt.mean(), np.zeros(p), np.log(logt.std() + 1e-6)]
        res = minimize(loss, start, jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        self.intercept_, self.coef_, self.scale_ = res.x[0], res.x[1 : p + 1], np.exp(res.x[-1])
        return self

    def predict(self, X):
        mu = self.intercept_ + np.asarray(X, dtype=float) @ self.coef_
        times = np.maximum(_times(self.times), 1e-12)
        z = (np.log(times)[None, :] - mu[:, None]) / self.scale_
        return np.exp(-np.exp(np.clip(z, -50, 50)))


class KNNSurvival(BaseEstimator):
    """Kaplan-Meier curve of the k nearest training rows."""

    def __init__(self, times=None, n_neighbors=50):
        self.times = times
        self.n_neighbors = n_neighbors

    def fit(self, X, y):
        self.time_, self.event_ = split_y(y)
        k = min(self.n_neighbors, len(self.time_))
        self.nn_ = NearestNeighbors(n_neighbors=k).fit(np.asarray(X, dtype=float))
        return self

    def predict(self, X):
        _, idx = self.nn_.kneighbors(np.asarray(X, dtype=float))
        at = _times(self.times)
        return np.vstack([km_curve(self.time_[i], self.event_[i], at) for i in idx])


class CoxBoost(BaseEstimator):
    """A boosted model with a Cox objective (risk score), plus a Breslow baseline hazard
    estimated from its scores on the training rows (keep the booster shallow and short, or
    those scores are over-spread and the curves over-confident)."""

    def __init__(self, estimator=None, times=None):
        self.estimator = estimator
        self.times = times

    def fit(self, X, y):
        t, e = split_y(y)
        label = np.where(e, t, -t)  # XGBoost's survival:cox: negative = censored
        self.model_ = clone(self.estimator).fit(X, label)
        risk = np.log(np.maximum(self.model_.predict(X), 1e-300))
        self.baseline_ = breslow(t, e, risk, _times(self.times))
        return self

    def predict(self, X):
        hazard = np.maximum(np.asarray(self.model_.predict(X), dtype=float), 1e-300)
        return np.exp(-np.outer(hazard, self.baseline_))


def survival_column(time: float) -> str:
    """Prediction column for a time: S(12.5) -> s_12.5."""
    return f"s_{time:g}"
