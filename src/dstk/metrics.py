"""Metrics by problem type, bootstrap confidence intervals, and the luck hurdle.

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


REGRESSION = frozenset({ProblemType.REGRESSION})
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
    ]
}
PRIMARY = {ProblemType.REGRESSION: "rmse"}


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
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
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
    y, p, p_null = (np.asarray(a, dtype=float) for a in (y, p, p_null))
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
