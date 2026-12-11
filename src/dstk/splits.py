"""Cross-validation splits, all point in time where time matters.

Methods (`validation.method`; `auto` picks from the task and the dataset contract):
- random: shuffled K-fold.
- stratified: K-fold keeping class shares (numeric targets are binned into quantiles,
  multilabel targets stratify on the label combination).
- group: K-fold where a group's rows are never split across train and validation.
- stratified_group: both.
- walk_forward: validation moves forward in time and training uses only earlier rows,
  expanding or rolling. One fold per calendar `period` (year, quarter, month, week, day),
  or `n_splits` equal blocks of time. Rows at the same time always share a fold.
- backtest: forecast-horizon backtesting. At each origin, train on rows up to the origin
  and validate on the next `horizon_steps` time steps.

Purge and embargo (time methods): a target that spans time (`horizon`, e.g. "4W", or a
`target_end` column) overlaps later rows. A training row is dropped when its target ends
at or after the validation start minus `embargo`, so no training label overlaps the
validation period.

Only rows labelled train are ever split: test and gap rows (see `dstk.sealed`) never
appear in any fold. Splits are row positions, for `df.iloc`.

auto: forecast -> backtest; a time column -> walk_forward; a group column -> group
(stratified_group for classification); classification -> stratified; else random.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from dstk.config import Config, ValidationConfig
from dstk.problem import ProblemType

TIME_METHODS = ("walk_forward", "backtest")
_PERIODS = {"year": "Y", "quarter": "Q", "month": "M", "week": "W", "day": "D"}


@dataclass(frozen=True)
class Fold:
    name: str
    train: np.ndarray  # row positions
    valid: np.ndarray  # row positions
    meta: dict = field(default_factory=dict, compare=False)

    @property
    def sizes(self) -> tuple[int, int]:
        return len(self.train), len(self.valid)


def resolve_method(cfg: Config, v: ValidationConfig | None = None) -> str:
    v = v or cfg.validation
    if v.method != "auto":
        return v.method
    d, task = cfg.dataset, cfg.task
    if task is ProblemType.FORECAST:  # targets ahead of each row: purged walk-forward
        return "walk_forward"
    if d.time:
        return "walk_forward"
    if task is ProblemType.MULTILABEL:  # label combinations are often too rare to stratify
        return "group" if d.group else "random"
    if d.group:
        return "stratified_group" if task.class_target else "group"
    if task.class_target:
        return "stratified"
    return "random"


def make_splits(
    df: pd.DataFrame,
    cfg: Config,
    labels: pd.Series | None = None,
    rows: np.ndarray | None = None,
    v: ValidationConfig | None = None,
) -> list[Fold]:
    """Folds over the rows labelled train.

    labels: train/test/gap per row (default: `dstk.sealed.assign_split`).
    rows: restrict to these positions (used for nested inner splits).
    """
    from dstk.sealed import TRAIN, assign_split

    v = v or cfg.validation
    labels = assign_split(df, cfg) if labels is None else labels
    usable = (labels.to_numpy() == TRAIN).copy()
    if rows is not None:
        keep = np.zeros(len(df), dtype=bool)
        keep[rows] = True
        usable &= keep
    pos = np.flatnonzero(usable)
    if len(pos) == 0:
        return []
    method = resolve_method(cfg, v)
    if method in TIME_METHODS:
        _need_time(df, cfg, method)
        fn = _walk_forward if method == "walk_forward" else _backtest
        folds = fn(df, cfg, v, pos)
    else:
        folds = _kfold(df, cfg, v, pos, method)
    return [f for f in folds if len(f.train) >= v.min_train and len(f.valid) > 0]


def inner_splits(df: pd.DataFrame, cfg: Config, fold: Fold, labels=None) -> list[Fold]:
    """Splits inside a fold's training rows, for tuning; the outer validation rows are unseen.

    Same method as the outer splits with `validation.inner_splits` folds. For time methods
    the inner validation blocks are the last periods of the outer training rows.
    """
    v = cfg.validation
    inner = v.model_copy(update={"n_splits": v.inner_splits, "first_valid": None})
    if resolve_method(cfg) == "walk_forward" and v.period:
        inner = inner.model_copy(update={"period": None})  # equal blocks inside the fold
    folds = make_splits(df, cfg, labels=labels, rows=fold.train, v=inner)
    return [Fold(f"{fold.name}/{f.name}", f.train, f.valid, f.meta) for f in folds]


# --- shuffled K-fold family -----------------------------------------------------------
def _strata(df: pd.DataFrame, cfg: Config, pos: np.ndarray) -> np.ndarray:
    targets = cfg.dataset.targets
    if not targets:
        raise ValueError("stratified splits need a target")
    y = df.iloc[pos][targets]
    if len(targets) > 1:  # multilabel: the combination of labels
        return y.astype(str).agg("|".join, axis=1).to_numpy()
    y = y.iloc[:, 0]
    if cfg.task.numeric_target and y.nunique() > 10:
        return pd.qcut(y.rank(method="first"), 10, labels=False).to_numpy()
    return y.astype(str).to_numpy()


def _kfold(df, cfg: Config, v: ValidationConfig, pos: np.ndarray, method: str) -> list[Fold]:
    n = v.n_splits
    seed = cfg.seed
    groups = None
    if method in ("group", "stratified_group"):
        if not cfg.dataset.group:
            raise ValueError(f"validation.method {method} needs dataset.group")
        groups = df.iloc[pos][cfg.dataset.group].to_numpy()
        n_groups = len(pd.unique(groups))
        if n_groups < n:
            raise ValueError(
                f"{n_groups} groups can't make {n} group folds; lower validation.n_splits"
            )
    if method == "random":
        splitter, args = KFold(n, shuffle=True, random_state=seed), ()
    elif method == "stratified":
        splitter, args = (
            StratifiedKFold(n, shuffle=True, random_state=seed),
            (_strata(df, cfg, pos),),
        )
    elif method == "group":
        splitter, args = GroupKFold(n, shuffle=True, random_state=seed), (None, groups)
    elif method == "stratified_group":
        strata = _strata(df, cfg, pos)
        splitter = StratifiedGroupKFold(n, shuffle=True, random_state=seed)
        args = (strata, groups)
    else:
        raise ValueError(f"unknown validation method {method!r}")
    X = np.zeros((len(pos), 1))
    folds = []
    for i, (tr, va) in enumerate(splitter.split(X, *args)):
        folds.append(Fold(str(i + 1), pos[tr], pos[va], {"method": method}))
    return folds


# --- time methods -----------------------------------------------------------------------
def _need_time(df: pd.DataFrame, cfg: Config, method: str) -> None:
    t = cfg.dataset.time
    if not t or t not in df.columns:
        raise ValueError(f"validation.method {method} needs dataset.time")
    if not pd.api.types.is_datetime64_any_dtype(df[t]):
        raise ValueError(f"dataset.time {t!r} must be a datetime column for {method}")


def target_end(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """When each row's target is fully known: target_end column, time + horizon, or time."""
    v, t = cfg.validation, cfg.dataset.time
    if v.target_end:
        return pd.to_datetime(df[v.target_end])
    times = df[t]
    return times + pd.Timedelta(v.horizon) if v.horizon else times


def _purged_train(
    times: pd.Series, ends: pd.Series, cand: np.ndarray, start, embargo: pd.Timedelta
) -> np.ndarray:
    """Candidate rows strictly before `start` whose targets end before start - embargo."""
    t = times.to_numpy()[cand]
    e = ends.to_numpy()[cand]
    cutoff = np.datetime64(start - embargo)
    ok = (t < np.datetime64(start)) & (e < cutoff)
    return cand[ok]


def _embargo(v: ValidationConfig) -> pd.Timedelta:
    return pd.Timedelta(v.embargo) if v.embargo else pd.Timedelta(0)


def _walk_forward(df, cfg: Config, v: ValidationConfig, pos: np.ndarray) -> list[Fold]:
    times = df[cfg.dataset.time]
    ends = target_end(df, cfg)
    t_pos = times.iloc[pos]
    if v.period:
        key = t_pos.dt.to_period(_PERIODS[v.period])
        blocks = [(str(p), pos[(key == p).to_numpy()]) for p in sorted(key.unique())]
    else:
        uniq = np.sort(t_pos.unique())
        if len(uniq) < v.n_splits + 1:
            raise ValueError(
                f"{len(uniq)} distinct times can't make {v.n_splits} walk-forward folds"
            )
        chunks = np.array_split(uniq, v.n_splits + 1)[1:]
        blocks = []
        for ch in chunks:
            sel = t_pos.isin(ch).to_numpy()
            name = f"{pd.Timestamp(ch[0]):%Y-%m-%d}..{pd.Timestamp(ch[-1]):%Y-%m-%d}"
            blocks.append((name, pos[sel]))
    first = pd.Timestamp(v.first_valid) if v.first_valid else None
    folds = []
    for name, valid in blocks:
        start = times.iloc[valid].min()
        if first is not None and start < first:
            continue
        train = _purged_train(times, ends, pos, start, _embargo(v))
        if v.window == "rolling":
            assert v.train_window is not None
            train = train[
                times.to_numpy()[train] >= np.datetime64(start - pd.Timedelta(v.train_window))
            ]
        if len(train) == 0:
            continue
        meta = {
            "method": "walk_forward",
            "valid_start": start,
            "valid_end": times.iloc[valid].max(),
        }
        folds.append(Fold(name, train, valid, meta))
    return folds


def _backtest(df, cfg: Config, v: ValidationConfig, pos: np.ndarray) -> list[Fold]:
    times = df[cfg.dataset.time]
    ends = target_end(df, cfg)
    t_pos = times.iloc[pos]
    uniq = np.sort(t_pos.unique())
    h, step = v.horizon_steps, v.step or v.horizon_steps
    last_origin = len(uniq) - h - 1
    origins = list(range(last_origin, -1, -step))[: v.n_splits][::-1]
    folds = []
    for o in origins:
        origin = pd.Timestamp(uniq[o])
        window = uniq[o + 1 : o + 1 + h]
        valid = pos[t_pos.isin(window).to_numpy()]
        train = _purged_train(times, ends, pos, pd.Timestamp(window[0]), _embargo(v))
        if v.window == "rolling":
            assert v.train_window is not None
            lo = np.datetime64(origin - pd.Timedelta(v.train_window))
            train = train[times.to_numpy()[train] > lo]
        if len(train) == 0:
            continue
        steps = {pd.Timestamp(t): i + 1 for i, t in enumerate(window)}
        meta = {"method": "backtest", "origin": origin, "steps": steps}
        folds.append(Fold(f"origin {origin:%Y-%m-%d}", train, valid, meta))
    return folds


def horizon_steps(df: pd.DataFrame, cfg: Config, fold: Fold) -> np.ndarray:
    """For a backtest fold: how many steps ahead of the origin each validation row is (1..h)."""
    steps = fold.meta.get("steps")
    if steps is None:
        raise ValueError("horizon_steps needs a backtest fold")
    t = df[cfg.dataset.time].iloc[fold.valid]
    return t.map(lambda x: steps[pd.Timestamp(x)]).to_numpy()


# --- inspection -----------------------------------------------------------------------
def describe_folds(df: pd.DataFrame, cfg: Config, folds: list[Fold]) -> pd.DataFrame:
    """One row per fold: sizes and, with a time column, the date ranges."""
    t = cfg.dataset.time if cfg.dataset.time in df.columns else None
    rows = []
    for f in folds:
        row = {"fold": f.name, "n_train": len(f.train), "n_valid": len(f.valid)}
        if t:
            tt, tv = df[t].iloc[f.train], df[t].iloc[f.valid]
            row |= {
                "train_start": tt.min(),
                "train_end": tt.max(),
                "valid_start": tv.min(),
                "valid_end": tv.max(),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def validate_folds(df: pd.DataFrame, cfg: Config, folds: list[Fold], labels=None) -> None:
    """Raise if folds break the rules: overlap, non-train rows, split groups, or lookahead."""
    from dstk.sealed import TRAIN, assign_split

    labels = assign_split(df, cfg) if labels is None else labels
    lab = labels.to_numpy()
    method = resolve_method(cfg)
    for f in folds:
        if np.intersect1d(f.train, f.valid).size:
            raise AssertionError(f"fold {f.name}: rows in both train and validation")
        if (lab[f.train] != TRAIN).any() or (lab[f.valid] != TRAIN).any():
            raise AssertionError(f"fold {f.name}: uses rows not labelled train")
        if method in ("group", "stratified_group"):
            g = df[cfg.dataset.group].to_numpy()
            if np.intersect1d(g[f.train], g[f.valid]).size:
                raise AssertionError(f"fold {f.name}: a group is in both train and validation")
        if method in TIME_METHODS:
            times = df[cfg.dataset.time]
            start = times.iloc[f.valid].min()
            ends = target_end(df, cfg).iloc[f.train]
            if (times.iloc[f.train] >= start).any():
                raise AssertionError(f"fold {f.name}: training rows at or after validation start")
            if (ends >= start - _embargo(cfg.validation)).any():
                raise AssertionError(f"fold {f.name}: a training target overlaps validation")
