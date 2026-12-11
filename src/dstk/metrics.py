"""Metrics by problem type, bootstrap confidence intervals, and the luck hurdle.

Inputs: regression metrics take the target and predictions. Classification metrics take
class codes (0..K-1) and probabilities: for binary tasks P(positive class), a 1-D array;
for multiclass tasks a rows x classes matrix.

Each metric has a one-line definition (the glossary reads these). Scores are computed on
pooled out-of-fold predictions, with a (1 - alpha) bootstrap interval. When the data has
a time column, the bootstrap resamples whole dates (rows on one date move together), so
same-day correlation doesn't make the interval too narrow.

Skill and luck: every run is compared with the task's null model (e.g. the training
mean) on the same rows. A paired bootstrap of the difference gives a z-score. After N
scored trials, the best of N no-skill tries would reach a z of about
E[max of N standard normals] by luck alone (Bailey & Lopez de Prado, 2014); that is the
expected luck maximum; a run clears the hurdle when its z beats that by a one-sided 95%
margin (the deflated Sharpe ratio's "probability above 0.95" rule).
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from dstk.problem import ProblemType

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()
Arr = np.ndarray


@dataclass(frozen=True)
class Metric:
    name: str
    fn: Callable[[Arr, Arr], float]
    greater_is_better: bool
    tasks: frozenset[ProblemType]
    definition: str


def _rmse(y: Arr, p: Arr) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def _mae(y: Arr, p: Arr) -> float:
    return float(np.mean(np.abs(y - p)))


def _r2(y: Arr, p: Arr) -> float:
    ss = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - p) ** 2) / ss) if ss > 0 else float("nan")


def _spearman(y: Arr, p: Arr) -> float:
    if np.std(p) == 0 or np.std(y) == 0:
        return float("nan")
    return float(pd.Series(y).rank().corr(pd.Series(p).rank()))


_EPS = 1e-15
_ECE_BINS = 10


def _onehot(y: Arr, k: int) -> Arr:
    out = np.zeros((len(y), k))
    out[np.arange(len(y)), y.astype(int)] = 1
    return out


def _both_classes(y: Arr) -> bool:
    return 0 < y.sum() < len(y)


# binary: y in {0, 1}, p = P(y = 1)
def _auc(y: Arr, p: Arr) -> float:
    if not _both_classes(y):
        return float("nan")
    ranks = pd.Series(p).rank().to_numpy()
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _pr_auc(y: Arr, p: Arr) -> float:
    """Average precision: precision averaged over the ranks of the positive rows."""
    if not _both_classes(y):
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    hits = y[order] == 1
    precision = np.cumsum(hits) / np.arange(1, len(y) + 1)
    return float(precision[hits].mean())


def _log_loss_bin(y: Arr, p: Arr) -> float:
    p = np.clip(p, _EPS, 1 - _EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _brier_bin(y: Arr, p: Arr) -> float:
    return float(np.mean((p - y) ** 2))


def _f1_bin(y: Arr, p: Arr, threshold: float = 0.5) -> float:
    pred = p >= threshold
    tp = np.sum(pred & (y == 1))
    denom = pred.sum() + (y == 1).sum()
    return float(2 * tp / denom) if denom else float("nan")


def _ece(conf: Arr, correct: Arr) -> float:
    """Expected calibration error over equal-width confidence bins."""
    bins = np.minimum((conf * _ECE_BINS).astype(int), _ECE_BINS - 1)
    total = 0.0
    for b in np.unique(bins):
        m = bins == b
        total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def _ece_bin(y: Arr, p: Arr) -> float:
    return _ece(p, y.astype(float))


# multiclass: y in 0..K-1, p = rows x K probabilities
def _log_loss_multi(y: Arr, p: Arr) -> float:
    p = np.clip(p, _EPS, 1)
    p = p / p.sum(axis=1, keepdims=True)
    return float(-np.mean(np.log(p[np.arange(len(y)), y.astype(int)])))


def _accuracy(y: Arr, p: Arr) -> float:
    return float(np.mean(p.argmax(axis=1) == y))


def _f1_macro(y: Arr, p: Arr) -> float:
    pred = p.argmax(axis=1)
    scores = []
    for c in range(p.shape[1]):
        tp = np.sum((pred == c) & (y == c))
        denom = np.sum(pred == c) + np.sum(y == c)
        if np.sum(y == c):
            scores.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(scores)) if scores else float("nan")


def _auc_ovr(y: Arr, p: Arr) -> float:
    aucs = [_auc((y == c).astype(int), p[:, c]) for c in range(p.shape[1])]
    aucs = [a for a in aucs if not np.isnan(a)]
    return float(np.mean(aucs)) if aucs else float("nan")


def _brier_multi(y: Arr, p: Arr) -> float:
    return float(np.mean(np.sum((p - _onehot(y, p.shape[1])) ** 2, axis=1)))


def _ece_multi(y: Arr, p: Arr) -> float:
    return _ece(p.max(axis=1), (p.argmax(axis=1) == y).astype(float))


def reliability(y: Arr, p: Arr, bins: int = _ECE_BINS) -> list[dict]:
    """Calibration table: per confidence bin, mean predicted vs observed rate and count.

    Binary: P(positive) against the positive rate. Multiclass: top-class confidence
    against accuracy.
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if p.ndim == 2:
        conf, hit = p.max(axis=1), (p.argmax(axis=1) == y).astype(float)
    else:
        conf, hit = p, y.astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return [
        {
            "bin": f"{b / bins:.1f}-{(b + 1) / bins:.1f}",
            "predicted": float(conf[idx == b].mean()),
            "observed": float(hit[idx == b].mean()),
            "count": int((idx == b).sum()),
        }
        for b in range(bins)
        if (idx == b).any()
    ]


REGRESSION = frozenset({ProblemType.REGRESSION})
BINARY = frozenset({ProblemType.BINARY})
MULTICLASS = frozenset({ProblemType.MULTICLASS})
METRICS: dict[str, Metric] = {
    m.name: m
    for m in [
        Metric(
            "rmse",
            _rmse,
            False,
            REGRESSION,
            "Root mean squared error: typical size of a prediction error, in target units; "
            "large errors count more. Lower is better.",
        ),
        Metric(
            "mae",
            _mae,
            False,
            REGRESSION,
            "Mean absolute error: average size of a prediction error, in target units. "
            "Lower is better.",
        ),
        Metric(
            "r2",
            _r2,
            True,
            REGRESSION,
            "R squared: share of the target's variance the predictions explain. 0 = no "
            "better than predicting the average; 1 = perfect; negative = worse than the average.",
        ),
        Metric(
            "spearman",
            _spearman,
            True,
            REGRESSION,
            "Spearman rank correlation between predictions and outcomes: do higher predictions "
            "go with higher outcomes? -1 to 1; 0 = no ordering skill.",
        ),
        Metric(
            "roc_auc",
            _auc,
            True,
            BINARY,
            "ROC AUC: the chance a random positive row gets a higher score than a random "
            "negative row. 0.5 = no skill, 1 = perfect ranking.",
        ),
        Metric(
            "pr_auc",
            _pr_auc,
            True,
            BINARY,
            "PR AUC (average precision): precision averaged over the positive rows, ranked by "
            "score. Its no-skill level is the positive rate, so it suits rare positives.",
        ),
        Metric(
            "log_loss",
            _log_loss_bin,
            False,
            BINARY,
            "Log loss: average penalty for the probability given to the true outcome; "
            "confident wrong answers cost the most. Lower is better.",
        ),
        Metric(
            "brier",
            _brier_bin,
            False,
            BINARY,
            "Brier score: mean squared gap between the predicted probability and the 0/1 "
            "outcome. Lower is better.",
        ),
        Metric(
            "f1",
            _f1_bin,
            True,
            BINARY,
            "F1: balance of precision and recall for the positive class, calling a row "
            "positive when its probability is at least 0.5. 0 to 1.",
        ),
        Metric(
            "ece",
            _ece_bin,
            False,
            BINARY,
            "Expected calibration error: average gap between predicted probability and the "
            "observed positive rate, over 10 probability bins. 0 = perfectly calibrated.",
        ),
        Metric(
            "log_loss_mc",
            _log_loss_multi,
            False,
            MULTICLASS,
            "Log loss: average penalty for the probability given to the true class; "
            "confident wrong answers cost the most. Lower is better.",
        ),
        Metric(
            "accuracy",
            _accuracy,
            True,
            MULTICLASS,
            "Accuracy: share of rows whose most likely class is the true class.",
        ),
        Metric(
            "f1_macro",
            _f1_macro,
            True,
            MULTICLASS,
            "Macro F1: F1 for each class (precision and recall balanced), averaged so every "
            "class counts equally however rare. 0 to 1.",
        ),
        Metric(
            "roc_auc_ovr",
            _auc_ovr,
            True,
            MULTICLASS,
            "One-vs-rest ROC AUC: for each class, the chance its rows outscore the others, "
            "averaged over classes. 0.5 = no skill.",
        ),
        Metric(
            "brier_mc",
            _brier_multi,
            False,
            MULTICLASS,
            "Brier score: squared gap between the predicted class probabilities and the "
            "one-hot truth, summed over classes and averaged over rows. Lower is better.",
        ),
        Metric(
            "ece_mc",
            _ece_multi,
            False,
            MULTICLASS,
            "Expected calibration error of the top class: average gap between confidence and "
            "accuracy over 10 confidence bins. 0 = perfectly calibrated.",
        ),
    ]
}
PRIMARY = {
    ProblemType.REGRESSION: "rmse",
    ProblemType.BINARY: "log_loss",
    ProblemType.MULTICLASS: "log_loss_mc",
}


def metrics_for(task: ProblemType) -> list[Metric]:
    return [m for m in METRICS.values() if task in m.tasks]


def primary_metric(task: ProblemType, override: str | None = None) -> Metric:
    name = override or PRIMARY.get(task)
    if name is None or name not in METRICS:
        raise ValueError(f"no metric {name!r} for {task.value}")
    m = METRICS[name]
    if task not in m.tasks:
        raise ValueError(f"metric {name!r} doesn't apply to {task.value}")
    return m


# --- bootstrap ----------------------------------------------------------------------------
def _boot_index(clusters: Arr | None, n: int, samples: int, seed: int) -> list[Arr]:
    """Row indices for each bootstrap sample, resampling whole clusters when given."""
    rng = np.random.default_rng(seed)
    if clusters is None:
        return [rng.integers(0, n, n) for _ in range(samples)]
    codes, uniq = pd.factorize(clusters)
    members = [np.flatnonzero(codes == i) for i in range(len(uniq))]
    out = []
    for _ in range(samples):
        pick = rng.integers(0, len(members), len(members))
        out.append(np.concatenate([members[i] for i in pick]))
    return out


@dataclass(frozen=True)
class Score:
    value: float
    low: float
    high: float


def score(
    y: Arr,
    p: Arr,
    metrics: list[Metric],
    clusters: Arr | None = None,
    samples: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Score]:
    """Each metric on all rows, with a percentile bootstrap interval."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    idx = _boot_index(clusters, len(y), samples, seed) if samples else []
    out = {}
    for m in metrics:
        boot = np.array([m.fn(y[i], p[i]) for i in idx]) if idx else np.array([np.nan])
        lo, hi = np.nanquantile(boot, [alpha / 2, 1 - alpha / 2]) if idx else (np.nan, np.nan)
        out[m.name] = Score(m.fn(y, p), float(lo), float(hi))
    return out


@dataclass(frozen=True)
class Skill:
    """The run against the null model on the same rows, in the primary metric."""

    metric: str
    null_value: float
    improvement: float  # positive = better than null, in metric units
    se: float  # bootstrap standard error of the improvement
    z: float


def skill_vs_null(
    y: Arr,
    p: Arr,
    p_null: Arr,
    metric: Metric,
    clusters: Arr | None = None,
    samples: int = 1000,
    seed: int = 0,
) -> Skill:
    y = np.asarray(y)
    p, p_null = np.asarray(p, dtype=float), np.asarray(p_null, dtype=float)
    sign = 1 if metric.greater_is_better else -1

    def gain(i):
        return sign * (metric.fn(y[i], p[i]) - metric.fn(y[i], p_null[i]))

    full = np.arange(len(y))
    imp = gain(full)
    boot = np.array([gain(i) for i in _boot_index(clusters, len(y), samples, seed)])
    se = float(np.nanstd(boot, ddof=1)) if len(boot) > 1 else float("nan")
    z = imp / se if se and se > 0 else float("nan")
    return Skill(metric.name, metric.fn(y, p_null), float(imp), se, float(z))


def expected_max_z(n_trials: int) -> float:
    """Expected best z among n_trials independent no-skill tries (0 for one trial)."""
    if n_trials <= 1:
        return 0.0
    a = _N.inv_cdf(1 - 1 / n_trials)
    b = _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return (1 - EULER_GAMMA) * a + EULER_GAMMA * b


CONFIDENCE = 0.95


def hurdle_z(n_trials: int, confidence: float = CONFIDENCE) -> float:
    """z a run needs: the luck maximum of n_trials plus a one-sided confidence margin.

    Equivalent to requiring a deflated-Sharpe-style probability of at least `confidence`.
    """
    return expected_max_z(n_trials) + _N.inv_cdf(confidence)


def p_beats_luck(z: float, n_trials: int) -> float:
    """Probability the run's true skill is above the best of n_trials no-skill tries."""
    return float("nan") if math.isnan(z) else _N.cdf(z - expected_max_z(n_trials))


def luck_hurdle(skill: Skill, metric: Metric, n_trials: int) -> float:
    """The metric value this run must beat for its skill to clear luck after n_trials."""
    margin = hurdle_z(n_trials) * skill.se
    return skill.null_value + margin if metric.greater_is_better else skill.null_value - margin
