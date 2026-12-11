"""Feature screening: how each feature relates to the target, how stable that is, and which
features overlap. Descriptive, on training rows only (never test rows).

- Signal: one feature's association with the target, alone. Numeric feature: Spearman rank
  correlation (numeric target), 2*AUC - 1 (binary: positive = higher values go with the
  positive class) or the class's share of the feature's variance (multiclass, unsigned).
  Categorical feature: the share of the target's variance (or class purity gain) explained by
  its levels (unsigned).
- By fold: the signal in each fold's validation rows. A feature whose signal flips sign or
  vanishes between folds is a weak bet.
- By period (time data): the signal per `validation.period` if set, else per year, quarter or
  month depending on the span.
- Correlation clusters: numeric features with |Spearman| >= 0.8 share a cluster.
- VIF (variance inflation factor): 1 / (1 - R²) of a feature regressed on all the others;
  above about 10 it is mostly explained by them.

Choosing features from this table and then scoring models on the same rows is a mild form of
lookahead. Prefer `select:` on a model (chosen inside each fold), and write any manual choice
in docs/decisions.md before running.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from dstk.problem import ProblemType
from dstk.sealed import TRAIN

SCREEN_DIR = "_screen"
CLUSTER_R = 0.8
MAX_MATRIX = 40  # features in the saved correlation matrix (the strongest by |signal|)


@dataclass
class ScreenResult:
    summary: pd.DataFrame
    by_fold: pd.DataFrame
    by_period: pd.DataFrame
    correlation: pd.DataFrame
    meta: dict


def _auc(x: np.ndarray, pos: np.ndarray) -> float:
    n1, n0 = pos.sum(), (~pos).sum()
    if not n1 or not n0:
        return np.nan
    r = pd.Series(x).rank().to_numpy()
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _eta2(values: np.ndarray, groups: np.ndarray) -> float:
    v = pd.Series(values, dtype=float)
    total = ((v - v.mean()) ** 2).sum()
    if not total:
        return np.nan
    means = v.groupby(groups).transform("mean")
    return float(((means - v.mean()) ** 2).sum() / total)


def signal(x: pd.Series, y: np.ndarray, task: ProblemType, categorical: bool) -> float:
    if task is ProblemType.SURVIVAL:  # y = [duration, event]: 2 * C-index - 1, x as risk
        ok = x.notna().to_numpy() & ~np.isnan(np.asarray(y, float)).any(axis=1)
        if categorical or ok.sum() < 10:
            return np.nan
        xf = x[ok].to_numpy(dtype=float)
        if np.std(xf) == 0:
            return np.nan
        from dstk.metrics import _c_index

        return float(2 * _c_index(np.asarray(y)[ok], -xf[:, None], [1.0]) - 1)
    if np.ndim(y) == 2:  # multi-label: mean strength over the labels, each a binary target
        vals = [abs(signal(x, y[:, j], ProblemType.BINARY, categorical)) for j in range(y.shape[1])]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else np.nan
    ok = x.notna().to_numpy() & ~pd.isna(y)
    if ok.sum() < 10:
        return np.nan
    xv, yv = x[ok], np.asarray(y)[ok]
    classification = task.classification
    if categorical:
        g = xv.astype(str).to_numpy()
        if classification:
            ys = pd.Series(yv)
            purity = ys.groupby(g).agg(lambda s: s.value_counts().iloc[0]).sum() / len(ys)
            base = ys.value_counts().iloc[0] / len(ys)
            return float((purity - base) / (1 - base)) if base < 1 else np.nan
        return _eta2(yv.astype(float), g)
    xf = xv.to_numpy(dtype=float)
    if np.std(xf) == 0:
        return np.nan
    if task is ProblemType.BINARY:
        return float(2 * _auc(xf, yv == 1) - 1)
    if classification:
        return _eta2(xf, yv)
    yr = pd.Series(yv.astype(float)).rank().to_numpy()
    return float(np.corrcoef(pd.Series(xf).rank().to_numpy(), yr)[0, 1])


def signed(task: ProblemType, categorical: bool) -> bool:
    return not categorical and (not task.classification or task is ProblemType.BINARY)


def _period(times: pd.Series) -> str:
    span = (times.max() - times.min()).days
    return "Y" if span >= 4 * 365 else ("Q" if span >= 365 else "M")


def vif(frame: pd.DataFrame) -> pd.Series:
    """Variance inflation factor of each column (median-imputed, standardised)."""
    X = frame.astype(float)
    X = X.fillna(X.median())
    X = (X - X.mean()) / X.std(ddof=0).replace(0, np.nan)
    X = X.dropna(axis=1, how="all").fillna(0.0)
    out = {}
    arr = X.to_numpy()
    for j, c in enumerate(X.columns):
        others = np.delete(arr, j, axis=1)
        if others.shape[1] == 0:
            out[c] = 1.0
            continue
        A = np.c_[np.ones(len(arr)), others]
        coef, *_ = np.linalg.lstsq(A, arr[:, j], rcond=None)
        resid = arr[:, j] - A @ coef
        r2 = 1 - resid.var() / arr[:, j].var() if arr[:, j].var() else 0.0
        out[c] = float(1 / (1 - r2)) if r2 < 1 - 1e-9 else float("inf")
    return pd.Series(out)


def screen(prep) -> ScreenResult:
    """Screen the features of a prepared run (dstk.run.prepare): training rows only."""
    cfg, df, task = prep.cfg, prep.df, prep.cfg.task
    train = np.flatnonzero(prep.labels.to_numpy() == TRAIN)
    if not task.supervised:  # no target: no signal column, correlations and VIF only
        y_all = np.full(len(df), np.nan)
    elif prep.codes is not None:
        y_all = prep.codes
    elif prep.multilabel is not None:
        y_all = df[prep.multilabel].to_numpy(dtype=float)
    elif prep.forecast_now is not None:  # forecasts: screen against the change ahead
        y_all = prep.train_y
    elif prep.event is not None:
        y_all = df[[prep.target, prep.event]].to_numpy(dtype=float)
    else:
        y_all = df[prep.target].to_numpy(dtype=float)
    cats = set(cfg.dataset.categorical_columns(df))
    feats = prep.features
    rows = df.iloc[train]
    y = y_all[train]

    overall = {f: signal(rows[f], y, task, f in cats) for f in feats}
    fold_rows = []
    for fold in prep.folds:
        va = fold.valid
        for f in feats:
            s = signal(df[f].iloc[va], y_all[va], task, f in cats)
            fold_rows.append({"fold": fold.name, "feature": f, "signal": s})
    by_fold = pd.DataFrame(fold_rows)

    period_rows, period = [], None
    t = cfg.dataset.time
    if t and t in df.columns:
        named = {"year": "Y", "quarter": "Q", "month": "M", "week": "W", "day": "D"}
        period = named.get(cfg.validation.period or "", None) or _period(rows[t])
        keys = rows[t].dt.to_period(period).astype(str).to_numpy()
        for key in sorted(set(keys)):
            sel = keys == key
            for f in feats:
                s = signal(rows[f][sel], y[sel], task, f in cats)
                period_rows.append({"period": key, "feature": f, "signal": s})
    by_period = pd.DataFrame(period_rows, columns=["period", "feature", "signal"])

    numeric = [f for f in feats if f not in cats and pd.api.types.is_numeric_dtype(rows[f])]
    corr = rows[numeric].rank().corr() if len(numeric) > 1 else pd.DataFrame()
    clusters = {}
    if len(numeric) > 1:
        dist = (1 - corr.abs().fillna(0)).clip(lower=0).to_numpy().copy()  # pandas 3: read-only
        np.fill_diagonal(dist, 0)
        z = linkage(squareform(dist, checks=False), method="average")
        ids = fcluster(z, t=1 - CLUSTER_R, criterion="distance")
        sizes = pd.Series(ids).value_counts()
        clusters = {
            f: (int(i) if sizes[i] > 1 else None) for f, i in zip(numeric, ids, strict=True)
        }
    vifs = vif(rows[numeric]) if numeric else pd.Series(dtype=float)

    g = by_fold.groupby("feature")["signal"]
    summary = pd.DataFrame({"feature": feats})
    summary["type"] = ["categorical" if f in cats else "numeric" for f in feats]
    summary["missing"] = [float(rows[f].isna().mean()) for f in feats]
    summary["signal"] = summary["feature"].map(overall)
    summary["signal_mean"] = summary["feature"].map(g.mean())
    summary["signal_std"] = summary["feature"].map(g.std(ddof=1))
    k = g.count()
    summary["t_stat"] = summary["signal_mean"] / (
        summary["signal_std"] / np.sqrt(summary["feature"].map(k))
    )

    def consistency(f):
        if not signed(task, f in cats) or pd.isna(overall[f]) or overall[f] == 0:
            return np.nan
        vals = by_fold.loc[by_fold["feature"] == f, "signal"].dropna()
        return float((np.sign(vals) == np.sign(overall[f])).mean()) if len(vals) else np.nan

    summary["sign_consistency"] = summary["feature"].map(consistency)
    summary["cluster"] = summary["feature"].map(clusters).astype("Int64")
    summary["vif"] = summary["feature"].map(vifs)
    summary = summary.reindex(summary["signal"].abs().sort_values(ascending=False).index)
    summary = summary.reset_index(drop=True)

    top = [f for f in summary["feature"] if f in numeric][:MAX_MATRIX]
    if top:
        long = corr.loc[top, top].stack().rename("correlation").reset_index()
        long.columns = ["feature_a", "feature_b", "correlation"]
    else:
        long = pd.DataFrame(columns=["feature_a", "feature_b", "correlation"])
    meta = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "task": task.value,
        "rows": len(train),
        "folds": len(prep.folds),
        "period": {"Y": "year", "Q": "quarter", "M": "month", "W": "week", "D": "day"}.get(period),
        "signal_kinds": {
            "numeric": (
                "2*C-index - 1 (higher value, earlier event)"
                if task is ProblemType.SURVIVAL
                else "mean |2*AUC - 1| over labels"
                if task is ProblemType.MULTILABEL
                else "Spearman"
                if not task.classification
                else "2*AUC - 1"
                if task is ProblemType.BINARY
                else "class eta squared"
            ),
            "categorical": (
                "mean class purity gain over labels"
                if task is ProblemType.MULTILABEL
                else "class purity gain"
                if task.classification
                else "eta squared"
            ),
        },
    }
    return ScreenResult(summary, by_fold, by_period, long, meta)


def save(result: ScreenResult, root: Path) -> Path:
    folder = root / SCREEN_DIR
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("summary", "by_fold", "by_period", "correlation"):
        getattr(result, name).to_parquet(folder / f"{name}.parquet", index=False)
    (folder / "screen.json").write_text(json.dumps(result.meta, indent=2), encoding="utf-8")
    return folder


def load(root: Path) -> ScreenResult | None:
    folder = root / SCREEN_DIR
    if not (folder / "screen.json").exists():
        return None
    frames = {
        n: pd.read_parquet(folder / f"{n}.parquet")
        for n in ("summary", "by_fold", "by_period", "correlation")
    }
    meta = json.loads((folder / "screen.json").read_text(encoding="utf-8"))
    return ScreenResult(meta=meta, **frames)


def correlated_pairs(result: ScreenResult, threshold: float = CLUSTER_R) -> pd.DataFrame:
    c = result.correlation
    pairs = c[(c["feature_a"] < c["feature_b"]) & (c["correlation"].abs() >= threshold)]
    return pairs.sort_values("correlation", key=np.abs, ascending=False).reset_index(drop=True)
