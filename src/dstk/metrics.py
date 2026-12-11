"""Metrics by problem type, bootstrap confidence intervals, and the luck hurdle.

Inputs: regression metrics take the target and predictions. Classification metrics take
class codes (0..K-1) and probabilities: for binary tasks P(positive class), a 1-D array;
for multiclass and ordinal tasks a rows x classes matrix (ordinal: classes in order).
Multi-label metrics take a rows x labels 0/1 matrix and a rows x labels matrix of P(label).
Quantile metrics take the target and a rows x levels matrix of predicted quantiles; they need
the levels, bound by `metrics_for(task, levels)` (a metric used without them raises).
Survival metrics take a rows x 2 array [duration, event] and a rows x times matrix of predicted
survival probabilities; the times are bound the same way.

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
from dataclasses import dataclass, replace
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
    fn: Callable[..., float]
    greater_is_better: bool
    tasks: frozenset[ProblemType]
    definition: str
    grouped: bool = False  # ranking metrics: fn(y, p, groups), computed within each group
    needs_levels: bool = False  # quantile metrics: fn(y, p, levels)
    needs_reference: bool = False  # unsupervised metrics that need reference labels
    levels: tuple[float, ...] | None = None

    def bind(self, levels) -> "Metric":
        """This metric with the quantile levels it scores (other metrics: unchanged)."""
        if not self.needs_levels or levels is None:
            return self
        return replace(self, levels=tuple(float(q) for q in levels))

    def __call__(self, y: Arr, p: Arr, groups: Arr | None = None) -> float:
        if self.needs_levels:
            if self.levels is None:
                raise ValueError(f"metric {self.name!r} needs the quantile levels (bind them)")
            return self.fn(y, p, self.levels)
        if self.grouped:
            if groups is None:
                raise ValueError(f"metric {self.name!r} needs the groups to rank within")
            return self.fn(y, p, groups)
        return self.fn(y, p)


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


# ordinal: y in 0..K-1 (in order), p = rows x K probabilities
def _median_class(p: Arr) -> Arr:
    """The class at which the predicted cumulative probability first reaches 0.5."""
    return np.argmax(np.cumsum(p, axis=1) >= 0.5 - 1e-12, axis=1)


def _rps(y: Arr, p: Arr) -> float:
    """Ranked probability score: squared gaps between predicted and observed cumulative
    probabilities, averaged over the K-1 thresholds and the rows."""
    k = p.shape[1]
    if k < 2:
        return float("nan")
    cdf = np.cumsum(p, axis=1)[:, :-1]
    obs = (np.arange(k - 1)[None, :] >= np.asarray(y, int)[:, None]).astype(float)
    return float(np.mean(np.sum((cdf - obs) ** 2, axis=1) / (k - 1)))


def _mae_ordinal(y: Arr, p: Arr) -> float:
    return float(np.mean(np.abs(_median_class(p) - np.asarray(y, int))))


def _qwk(y: Arr, p: Arr) -> float:
    """Quadratic weighted kappa between the true and the median predicted class."""
    k = p.shape[1]
    a, b = np.asarray(y, int), _median_class(p)
    observed = np.zeros((k, k))
    np.add.at(observed, (a, b), 1)
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / len(a)
    i, j = np.indices((k, k))
    w = (i - j) ** 2 / (k - 1) ** 2
    denom = (w * expected).sum()
    return float(1 - (w * observed).sum() / denom) if denom > 0 else float("nan")


# multi-label: y = rows x labels 0/1, p = rows x labels P(label = 1)
def _ml_mean(fn, y: Arr, p: Arr) -> float:
    vals = [fn(np.asarray(y)[:, j], np.asarray(p)[:, j]) for j in range(np.shape(y)[1])]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _log_loss_ml(y: Arr, p: Arr) -> float:
    return _log_loss_bin(np.asarray(y, float).ravel(), np.asarray(p, float).ravel())


def _roc_auc_ml(y: Arr, p: Arr) -> float:
    return _ml_mean(_auc, y, p)


def _pr_auc_ml(y: Arr, p: Arr) -> float:
    return _ml_mean(_pr_auc, y, p)


def _brier_ml(y: Arr, p: Arr) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def _hamming(y: Arr, p: Arr) -> float:
    return float(np.mean((np.asarray(p) >= 0.5) != (np.asarray(y) == 1)))


def _f1_micro(y: Arr, p: Arr) -> float:
    pred, true = np.asarray(p) >= 0.5, np.asarray(y) == 1
    denom = pred.sum() + true.sum()
    return float(2 * np.sum(pred & true) / denom) if denom else float("nan")


def _f1_macro_ml(y: Arr, p: Arr) -> float:
    return _ml_mean(_f1_bin, y, p)


def _subset_accuracy(y: Arr, p: Arr) -> float:
    return float(np.mean(np.all((np.asarray(p) >= 0.5) == (np.asarray(y) == 1), axis=1)))


def per_label(y: Arr, p: Arr, labels: list[str]) -> list[dict]:
    """One row per label: prevalence and the label's own binary scores."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    return [
        {
            "label": name,
            "prevalence": float(y[:, j].mean()),
            "roc_auc": _auc(y[:, j], p[:, j]),
            "pr_auc": _pr_auc(y[:, j], p[:, j]),
            "log_loss": _log_loss_bin(y[:, j], p[:, j]),
            "f1": _f1_bin(y[:, j], p[:, j]),
        }
        for j, name in enumerate(labels)
    ]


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


# ranking: y numeric, p scores, g the group (date or query) each row is ranked within
TOP_FRACTION = 0.2
NDCG_K = 10


def _groups(y: Arr, p: Arr, g: Arr):
    order = np.argsort(g, kind="mergesort")
    y, p, g = np.asarray(y, float)[order], np.asarray(p, float)[order], np.asarray(g)[order]
    cuts = np.flatnonzero(g[1:] != g[:-1]) + 1
    return zip(np.split(y, cuts), np.split(p, cuts), strict=True), g[np.r_[0, cuts]]


def ic_series(y: Arr, p: Arr, g: Arr) -> pd.Series:
    """Spearman correlation of score and target within each group (index = group). A group
    whose scores are all equal carries no ranking information: IC 0. A group whose target is
    constant can't be ranked: NaN (left out). Vectorised over groups."""
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float), "g": np.asarray(g)})
    grp = df.groupby("g", sort=True)
    ry, rp = grp["y"].rank(), grp["p"].rank()
    df["ry"], df["rp"] = (
        ry - ry.groupby(df["g"]).transform("mean"),
        rp - rp.groupby(df["g"]).transform("mean"),
    )
    df["xy"], df["xx"], df["yy"] = df["ry"] * df["rp"], df["rp"] ** 2, df["ry"] ** 2
    sums = df.groupby("g", sort=True)[["xy", "xx", "yy"]].sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        ic = sums["xy"] / np.sqrt(sums["xx"] * sums["yy"])
    ic[(sums["xx"] == 0) & (sums["yy"] > 0)] = 0.0  # constant scores: no information
    ic[sums["yy"] == 0] = np.nan  # constant target: can't rank
    return ic.astype(float)


def _ic(y: Arr, p: Arr, g: Arr) -> float:
    s = ic_series(y, p, g).dropna()
    return float(s.mean()) if len(s) else float("nan")


def newey_west_t(x: Arr, lags: int | None = None) -> float:
    """t-stat of the mean of an ordered series with a Newey-West (HAC) standard error."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    lags = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    e = x - x.mean()
    var = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(var / n)) if var > 0 else float("nan")


def _ic_t(y: Arr, p: Arr, g: Arr) -> float:
    return newey_west_t(ic_series(y, p, g).sort_index().to_numpy())


def _ic_hit(y: Arr, p: Arr, g: Arr) -> float:
    s = ic_series(y, p, g).dropna()
    return float((s > 0).mean()) if len(s) else float("nan")


def _ndcg_group(y: Arr, p: Arr, k: int) -> float:
    """NDCG@k with gain = the target's percentile rank in the group (works for any numeric
    target); tied scores share their gains (the expected DCG over random tie-breaks)."""
    gain = pd.Series(y).rank(pct=True).to_numpy()
    k = min(k, len(y))
    disc = 1 / np.log2(np.arange(2, len(y) + 2))
    disc[k:] = 0
    order = np.argsort(-p, kind="mergesort")
    ps, gs = p[order], gain[order]
    _, inverse = np.unique(-ps, return_inverse=True)
    tied = np.bincount(inverse, weights=gs) / np.bincount(inverse)
    dcg = float(np.sum(tied[inverse] * disc))
    ideal = float(np.sum(np.sort(gain)[::-1] * disc))
    return dcg / ideal if ideal > 0 else float("nan")


def _ndcg(y: Arr, p: Arr, g: Arr) -> float:
    parts, _ = _groups(y, p, g)
    vals = [_ndcg_group(yy, pp, NDCG_K) for yy, pp in parts if len(yy) > 1]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def _spread(y: Arr, p: Arr, g: Arr) -> float:
    """Mean target of the top TOP_FRACTION of each group minus the bottom TOP_FRACTION,
    averaged over groups; tied scores rank together, so equal scores give 0."""
    df = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float), "g": np.asarray(g)})
    df["r"] = df.groupby("g")["p"].rank(pct=True, method="average")
    sizes = df.groupby("g")["y"].transform("size")
    df = df[sizes > 1]
    if df.empty:
        return float("nan")
    top = df[df["r"] > 1 - TOP_FRACTION].groupby("g")["y"].mean()
    bottom = df[df["r"] <= TOP_FRACTION].groupby("g")["y"].mean()
    spread = (top - bottom).reindex(df["g"].unique()).fillna(0.0)
    return float(spread.mean())


# quantile: y numeric, p rows x levels predicted quantiles (sorted), levels ascending
def _q(p: Arr, levels) -> tuple[Arr, Arr]:
    p = np.asarray(p, float)
    return (p[:, None] if p.ndim == 1 else p), np.asarray(levels, float)


def _pinball(y: Arr, p: Arr, levels) -> float:
    p, q = _q(p, levels)
    d = np.asarray(y, float)[:, None] - p
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def pinball_by_level(y: Arr, p: Arr, levels) -> list[float]:
    p, q = _q(p, levels)
    d = np.asarray(y, float)[:, None] - p
    return [float(v) for v in np.mean(np.maximum(q * d, (q - 1) * d), axis=0)]


def _outer(p: Arr, levels):
    p, q = _q(p, levels)
    if len(q) < 2:
        return None
    return p[:, 0], p[:, -1], q[0], q[-1]


def nominal_coverage(levels) -> float:
    q = sorted(levels)
    return float(q[-1] - q[0]) if len(q) > 1 else float("nan")


def _coverage(y: Arr, p: Arr, levels) -> float:
    o = _outer(p, levels)
    if o is None:
        return float("nan")
    y = np.asarray(y, float)
    return float(np.mean((y >= o[0]) & (y <= o[1])))


def _coverage_error(y: Arr, p: Arr, levels) -> float:
    return abs(_coverage(y, p, levels) - nominal_coverage(levels))


def _width(y: Arr, p: Arr, levels) -> float:
    o = _outer(p, levels)
    return float(np.mean(o[1] - o[0])) if o is not None else float("nan")


def _interval_score(y: Arr, p: Arr, levels) -> float:
    """Winkler / Gneiting-Raftery interval score of the outer interval: width plus misses
    scaled by the tail probabilities (a proper score: rewards narrow intervals that cover)."""
    o = _outer(p, levels)
    if o is None:
        return float("nan")
    lo, hi, qlo, qhi = o
    y = np.asarray(y, float)
    below, above = np.maximum(lo - y, 0), np.maximum(y - hi, 0)
    return float(np.mean(hi - lo + below / qlo + above / (1 - qhi)))


def quantile_calibration(y: Arr, p: Arr, levels) -> list[dict]:
    """Per level: the share of outcomes at or below the predicted quantile (ideal = level)."""
    p, q = _q(p, levels)
    below = np.asarray(y, float)[:, None] <= p
    return [
        {"level": float(lv), "observed": float(b), "count": int(len(p))}
        for lv, b in zip(q, below.mean(axis=0), strict=True)
    ]


def _qce(y: Arr, p: Arr, levels) -> float:
    rows = quantile_calibration(y, p, levels)
    return float(np.mean([abs(r["observed"] - r["level"]) for r in rows]))


# survival: y = rows x 2 [duration, event], p = rows x times S(t | x), times ascending
_G_FLOOR = 0.05  # censoring weights are capped at 1 / 0.05 so late rows can't dominate


def _surv(y: Arr, p: Arr, times):
    from dstk.models.survival import km_curve

    y = np.asarray(y, float)
    t, e = y[:, 0], y[:, 1].astype(bool)
    return t, e, np.asarray(p, float), np.asarray(times, float), km_curve


def brier_by_time(y: Arr, p: Arr, times) -> list[float]:
    """Time-dependent Brier score at each time, with inverse-probability-of-censoring weights
    (Graf et al., 1999): rows censored before t drop out, the rest are reweighted."""
    t, e, p, times, km = _surv(y, p, times)
    g_event = np.maximum(km(t, ~e, np.nextafter(t, -np.inf)), _G_FLOOR)  # G(T_i-)
    g_at = np.maximum(km(t, ~e, times), _G_FLOOR)
    out = []
    for k, tau in enumerate(times):
        died = (t <= tau) & e
        alive = t > tau
        bs = p[:, k] ** 2 * died / g_event + (1 - p[:, k]) ** 2 * alive / g_at[k]
        out.append(float(np.mean(bs)))
    return out


def _ibs(y: Arr, p: Arr, times) -> float:
    bs, times = brier_by_time(y, p, times), np.asarray(times, float)
    if len(times) == 1:
        return bs[0]
    return float(np.trapezoid(bs, times) / (times[-1] - times[0]))


def _brier_mid(y: Arr, p: Arr, times) -> float:
    return brier_by_time(y, p, times)[len(times) // 2]


def _c_index(y: Arr, p: Arr, times) -> float:
    """Harrell's concordance: among pairs where one row's event was seen before the other's
    time, the share where that row had the higher risk (risk = 1 - mean predicted survival)."""
    t, e, p, _, _ = _surv(y, p, times)
    risk = -p.mean(axis=1)
    events = np.flatnonzero(e)
    num = den = 0.0
    for chunk in np.array_split(events, len(events) // 500 + 1):
        comparable = t[chunk][:, None] < t[None, :]
        diff = risk[chunk][:, None] - risk[None, :]
        den += comparable.sum()
        num += ((diff > 0) & comparable).sum() + 0.5 * ((diff == 0) & comparable).sum()
    return float(num / den) if den else float("nan")


def survival_calibration(y: Arr, p: Arr, times) -> list[dict]:
    """Per time: mean predicted survival against the observed (Kaplan-Meier) survival."""
    t, e, p, times, km = _surv(y, p, times)
    observed = km(t, e, times)
    return [
        {"time": float(tau), "predicted": float(p[:, k].mean()), "observed": float(observed[k])}
        for k, tau in enumerate(times)
    ]


def _km_gap(y: Arr, p: Arr, times) -> float:
    rows = survival_calibration(y, p, times)
    return float(np.mean([abs(r["predicted"] - r["observed"]) for r in rows]))


def _smape(y: Arr, p: Arr) -> float:
    """Symmetric mean absolute percentage error, in percent (0 to 200)."""
    denom = np.abs(y) + np.abs(p)
    ok = denom > 0
    return float(np.mean(200 * np.abs(y - p)[ok] / denom[ok])) if ok.any() else float("nan")


# unsupervised (dstk.unsupervised): p = per-row outputs, y = reference labels (or, for PCA, the
# null's per-row error); label-based metrics are grouped by fold (cluster ids are per fold)
TOP_ANOMALIES = 0.05


def _by_group(fn, y: Arr, p: Arr, g: Arr) -> float:
    vals = []
    for key in pd.unique(g):
        m = g == key
        v = fn(y[m], p[m])
        if not np.isnan(v):
            vals.append(v)
    return float(np.mean(vals)) if vals else float("nan")


def _silhouette(y: Arr, p: Arr) -> float:
    return float(np.mean(p[:, 1]))


def _label_agreement(score_fn):
    def fn(y: Arr, p: Arr, g: Arr) -> float:
        def one(yy, pp):
            ok = ~np.isnan(yy)
            if ok.sum() < 2:
                return float("nan")
            return float(score_fn(yy[ok].astype(int), pp[ok, 0].astype(int)))

        return _by_group(one, np.asarray(y, float), np.asarray(p, float), np.asarray(g))

    return fn


def _ari_fn(a, b):
    from sklearn.metrics import adjusted_rand_score

    return adjusted_rand_score(a, b)


def _nmi_fn(a, b):
    from sklearn.metrics import normalized_mutual_info_score

    return normalized_mutual_info_score(a, b)


def _recon_error(y: Arr, p: Arr) -> float:
    return float(np.mean(p))


def _explained(y: Arr, p: Arr) -> float:
    base = float(np.mean(y))
    return float(1 - np.mean(p) / base) if base > 0 else float("nan")


def _gap_one(y: Arr, p: Arr) -> float:
    p = np.asarray(p, float)
    sd = p.std()
    if sd == 0 or len(p) < 2:
        return 0.0
    k = max(1, int(round(TOP_ANOMALIES * len(p))))
    order = np.sort(p)
    return float((order[-k:].mean() - order[:-k].mean()) / sd)


def _score_gap(y: Arr, p: Arr, g: Arr) -> float:
    return _by_group(_gap_one, np.asarray(y, float), np.asarray(p, float), np.asarray(g))


def _anomaly_auc(y: Arr, p: Arr, g: Arr) -> float:
    return _by_group(_auc, np.asarray(y, float), np.asarray(p, float), np.asarray(g))


def _anomaly_pr_auc(y: Arr, p: Arr, g: Arr) -> float:
    return _by_group(_pr_auc, np.asarray(y, float), np.asarray(p, float), np.asarray(g))


CLUSTERING = frozenset({ProblemType.CLUSTERING})
PCA_TASK = frozenset({ProblemType.PCA})
ANOMALY = frozenset({ProblemType.ANOMALY})

REGRESSION = frozenset({ProblemType.REGRESSION})
POINT = frozenset({ProblemType.REGRESSION, ProblemType.FORECAST})
FORECAST = frozenset({ProblemType.FORECAST})
SURVIVAL = frozenset({ProblemType.SURVIVAL})
QUANTILE = frozenset({ProblemType.QUANTILE})
RANKING = frozenset({ProblemType.RANKING})
BINARY = frozenset({ProblemType.BINARY})
MULTICLASS = frozenset({ProblemType.MULTICLASS})
CLASSES = frozenset({ProblemType.MULTICLASS, ProblemType.ORDINAL})  # rows x K probabilities
ORDINAL = frozenset({ProblemType.ORDINAL})
MULTILABEL = frozenset({ProblemType.MULTILABEL})
METRICS: dict[str, Metric] = {
    m.name: m
    for m in [
        Metric(
            "rmse",
            _rmse,
            False,
            POINT,
            "Root mean squared error: typical size of a prediction error, in target units; "
            "large errors count more. Lower is better.",
        ),
        Metric(
            "mae",
            _mae,
            False,
            POINT,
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
            "ic",
            _ic,
            True,
            RANKING,
            "Information coefficient: Spearman correlation between scores and outcomes within "
            "each group (e.g. each date), averaged over groups. 0 = no ordering skill.",
            grouped=True,
        ),
        Metric(
            "ic_t",
            _ic_t,
            True,
            RANKING,
            "t-statistic of the mean IC, with a Newey-West standard error that allows for "
            "correlation between neighbouring groups. Above about 2 is unlikely to be chance.",
            grouped=True,
        ),
        Metric(
            "ic_hit",
            _ic_hit,
            True,
            RANKING,
            "IC hit rate: share of groups where the IC is positive. 0.5 = a coin toss.",
            grouped=True,
        ),
        Metric(
            "ndcg",
            _ndcg,
            True,
            RANKING,
            "NDCG@10: how close the top 10 of each group is to the best possible order, with "
            "each row's gain its outcome's percentile in the group. 1 = perfect.",
            grouped=True,
        ),
        Metric(
            "spread",
            _spread,
            True,
            RANKING,
            "Top-minus-bottom spread: mean outcome of the top 20% by score minus the bottom 20%, "
            "within each group, averaged. In target units.",
            grouped=True,
        ),
        Metric(
            "silhouette",
            _silhouette,
            True,
            CLUSTERING,
            "Silhouette on held-out rows: how much closer each row is to its own cluster than "
            "to the next nearest, from -1 to 1, averaged. 0 = no structure (one cluster).",
        ),
        Metric(
            "ari",
            _label_agreement(_ari_fn),
            True,
            CLUSTERING,
            "Adjusted Rand index against the reference labels: agreement between clusters and "
            "labels beyond chance, within each fold. 0 = chance, 1 = the same grouping.",
            grouped=True,
            needs_reference=True,
        ),
        Metric(
            "nmi",
            _label_agreement(_nmi_fn),
            True,
            CLUSTERING,
            "Normalised mutual information between clusters and the reference labels, within "
            "each fold. 0 = unrelated, 1 = the same grouping.",
            grouped=True,
            needs_reference=True,
        ),
        Metric(
            "recon_error",
            _recon_error,
            False,
            PCA_TASK,
            "Reconstruction error on held-out rows: mean squared gap between each standardised "
            "row and its rebuild from the kept components. Lower is better.",
        ),
        Metric(
            "explained",
            _explained,
            True,
            PCA_TASK,
            "Share of held-out variance the kept components rebuild (1 minus the reconstruction "
            "error over the no-component error). 0 to 1.",
        ),
        Metric(
            "score_gap",
            _score_gap,
            True,
            ANOMALY,
            "Score gap: how far the top 5% anomaly scores stand above the rest, in standard "
            "deviations, within each fold. 0 = no row stands out. A rough guide without labels.",
            grouped=True,
        ),
        Metric(
            "anomaly_auc",
            _anomaly_auc,
            True,
            ANOMALY,
            "ROC AUC of the anomaly scores against the reference labels (1 = anomaly), within "
            "each fold: the chance a true anomaly scores above a normal row. 0.5 = no skill.",
            grouped=True,
            needs_reference=True,
        ),
        Metric(
            "anomaly_pr_auc",
            _anomaly_pr_auc,
            True,
            ANOMALY,
            "PR AUC (average precision) of the anomaly scores against the reference labels, "
            "within each fold. Its no-skill level is the share of anomalies.",
            grouped=True,
            needs_reference=True,
        ),
        Metric(
            "smape",
            _smape,
            False,
            FORECAST,
            "Symmetric MAPE: absolute error as a percent of the average of the actual and "
            "forecast size, averaged. Scale-free, so series of different sizes compare. Lower "
            "is better.",
        ),
        Metric(
            "ibs",
            _ibs,
            False,
            SURVIVAL,
            "Integrated Brier score: squared gap between the predicted chance of no event yet and "
            "what happened, averaged over the time grid, with censored rows reweighted. 0 = "
            "perfect; about 0.25 = no better than a coin. Lower is better.",
            needs_levels=True,
        ),
        Metric(
            "c_index",
            _c_index,
            True,
            SURVIVAL,
            "Concordance (C-index): of pairs where one row's event came first, the share where "
            "the model gave that row the higher risk. 0.5 = no skill, 1 = perfect ordering.",
            needs_levels=True,
        ),
        Metric(
            "brier_mid",
            _brier_mid,
            False,
            SURVIVAL,
            "Brier score at the middle time of the grid (censoring-weighted). Lower is better.",
            needs_levels=True,
        ),
        Metric(
            "km_gap",
            _km_gap,
            False,
            SURVIVAL,
            "Calibration gap: average distance between the mean predicted survival curve and the "
            "observed (Kaplan-Meier) curve over the time grid. 0 = calibrated on average.",
            needs_levels=True,
        ),
        Metric(
            "pinball",
            _pinball,
            False,
            QUANTILE,
            "Pinball (quantile) loss: for each level, misses below the predicted quantile cost "
            "the level and misses above cost one minus it; averaged over rows and levels. In "
            "target units. Lower is better.",
            needs_levels=True,
        ),
        Metric(
            "interval_score",
            _interval_score,
            False,
            QUANTILE,
            "Interval score of the outer interval (lowest to highest level): its width plus a "
            "penalty for each outcome outside it, scaled up by how rare a miss should be. "
            "Rewards narrow intervals that still cover. Lower is better.",
            needs_levels=True,
        ),
        Metric(
            "coverage_error",
            _coverage_error,
            False,
            QUANTILE,
            "Coverage error: gap between the share of outcomes inside the outer interval and "
            "the share it should hold (e.g. 0.8 for levels 0.1 to 0.9). 0 = right on.",
            needs_levels=True,
        ),
        Metric(
            "width",
            _width,
            False,
            QUANTILE,
            "Mean width of the outer interval, in target units. Narrower is better only if "
            "coverage holds.",
            needs_levels=True,
        ),
        Metric(
            "qce",
            _qce,
            False,
            QUANTILE,
            "Quantile calibration error: for each level, the gap between the level and the "
            "share of outcomes at or below the predicted quantile, averaged. 0 = calibrated.",
            needs_levels=True,
        ),
        Metric(
            "rps",
            _rps,
            False,
            ORDINAL,
            "Ranked probability score: how far the predicted cumulative probabilities (class "
            "at or below each step) are from the outcome's, averaged over steps. Being one class "
            "off costs less than being three off. 0 = perfect; lower is better.",
        ),
        Metric(
            "mae_ordinal",
            _mae_ordinal,
            False,
            ORDINAL,
            "Mean absolute error in classes: average number of steps between the true class and "
            "the predicted median class. Lower is better.",
        ),
        Metric(
            "qwk",
            _qwk,
            True,
            ORDINAL,
            "Quadratic weighted kappa: agreement between true and predicted (median) classes "
            "beyond chance, with far misses penalised more. 1 = perfect, 0 = chance.",
        ),
        Metric(
            "log_loss_ml",
            _log_loss_ml,
            False,
            MULTILABEL,
            "Log loss over labels: the binary log loss of every row and label, averaged. "
            "Lower is better.",
        ),
        Metric(
            "roc_auc_ml",
            _roc_auc_ml,
            True,
            MULTILABEL,
            "ROC AUC averaged over labels (each label's chance that a row with it outscores a "
            "row without it). 0.5 = no skill.",
        ),
        Metric(
            "pr_auc_ml",
            _pr_auc_ml,
            True,
            MULTILABEL,
            "PR AUC (average precision) averaged over labels. Each label's no-skill level is "
            "its prevalence.",
        ),
        Metric(
            "brier_ml",
            _brier_ml,
            False,
            MULTILABEL,
            "Brier score over labels: mean squared gap between each label's probability and "
            "its 0/1 outcome. Lower is better.",
        ),
        Metric(
            "hamming",
            _hamming,
            False,
            MULTILABEL,
            "Hamming loss: share of row-label pairs called wrongly (label on when its "
            "probability is at least 0.5). Lower is better.",
        ),
        Metric(
            "f1_micro",
            _f1_micro,
            True,
            MULTILABEL,
            "Micro F1: precision and recall balanced over all row-label pairs together, "
            "calling a label on at probability 0.5. 0 to 1.",
        ),
        Metric(
            "f1_macro_ml",
            _f1_macro_ml,
            True,
            MULTILABEL,
            "Macro F1 over labels: each label's F1 at probability 0.5, averaged so rare labels "
            "count equally. 0 to 1.",
        ),
        Metric(
            "subset_accuracy",
            _subset_accuracy,
            True,
            MULTILABEL,
            "Exact match: share of rows where every label is called right at probability 0.5. "
            "Strict: one wrong label makes the row wrong.",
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
            CLASSES,
            "Log loss: average penalty for the probability given to the true class; "
            "confident wrong answers cost the most. Lower is better.",
        ),
        Metric(
            "accuracy",
            _accuracy,
            True,
            CLASSES,
            "Accuracy: share of rows whose most likely class is the true class.",
        ),
        Metric(
            "f1_macro",
            _f1_macro,
            True,
            CLASSES,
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
            CLASSES,
            "Brier score: squared gap between the predicted class probabilities and the "
            "one-hot truth, summed over classes and averaged over rows. Lower is better.",
        ),
        Metric(
            "ece_mc",
            _ece_multi,
            False,
            CLASSES,
            "Expected calibration error of the top class: average gap between confidence and "
            "accuracy over 10 confidence bins. 0 = perfectly calibrated.",
        ),
    ]
}
PRIMARY = {
    ProblemType.REGRESSION: "rmse",
    ProblemType.RANKING: "ic",
    ProblemType.QUANTILE: "pinball",
    ProblemType.ORDINAL: "rps",
    ProblemType.MULTILABEL: "log_loss_ml",
    ProblemType.SURVIVAL: "ibs",
    ProblemType.FORECAST: "mae",
    ProblemType.CLUSTERING: "silhouette",
    ProblemType.PCA: "recon_error",
    ProblemType.ANOMALY: "score_gap",
    ProblemType.BINARY: "log_loss",
    ProblemType.MULTICLASS: "log_loss_mc",
}


# Reported with an interval for quantile tasks, but not ranked: its ideal is the nominal share.
COVERAGE = Metric(
    "coverage",
    _coverage,
    True,
    frozenset(),
    "Coverage: share of outcomes inside the outer interval (lowest to highest level). It "
    "should match the nominal share, e.g. 0.8 for levels 0.1 to 0.9.",
    needs_levels=True,
)
METRICS[COVERAGE.name] = COVERAGE


def metrics_for(task: ProblemType, levels=None) -> list[Metric]:
    """The task's metrics; quantile metrics bound to `levels`."""
    return [m.bind(levels) for m in METRICS.values() if task in m.tasks]


def primary_metric(task: ProblemType, override: str | None = None, levels=None) -> Metric:
    name = override or PRIMARY.get(task)
    if name is None or name not in METRICS:
        raise ValueError(f"no metric {name!r} for {task.value}")
    m = METRICS[name]
    if task not in m.tasks:
        raise ValueError(f"metric {name!r} doesn't apply to {task.value}")
    return m.bind(levels)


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
    groups: Arr | None = None,
) -> dict[str, Score]:
    """Each metric on all rows, with a percentile bootstrap interval.

    groups: what ranking metrics rank within (resampled rows keep their group).
    """
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    g = None if groups is None else np.asarray(groups)
    idx = _boot_index(clusters, len(y), samples, seed) if samples else []
    out = {}
    for m in metrics:
        boot = np.array([m(y[i], p[i], None if g is None else g[i]) for i in idx])
        ok = boot[np.isfinite(boot)] if len(boot) else boot
        lo, hi = np.quantile(ok, [alpha / 2, 1 - alpha / 2]) if len(ok) else (np.nan, np.nan)
        out[m.name] = Score(m(y, p, g), float(lo), float(hi))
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
    groups: Arr | None = None,
) -> Skill:
    y = np.asarray(y)
    p, p_null = np.asarray(p, dtype=float), np.asarray(p_null, dtype=float)
    g = None if groups is None else np.asarray(groups)
    sign = 1 if metric.greater_is_better else -1

    def gain(i):
        gi = None if g is None else g[i]
        return sign * (metric(y[i], p[i], gi) - metric(y[i], p_null[i], gi))

    full = np.arange(len(y))
    imp = gain(full)
    boot = np.array([gain(i) for i in _boot_index(clusters, len(y), samples, seed)])
    se = float(np.nanstd(boot, ddof=1)) if len(boot) > 1 else float("nan")
    z = imp / se if se and se > 0 else float("nan")
    return Skill(metric.name, metric(y, p_null, g), float(imp), se, float(z))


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
