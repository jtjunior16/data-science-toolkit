"""Point-in-time transforms, named in YAML and applied in order: e.g. ops: [log1p, mean_4].

Three kinds:
- Elementwise (each value on its own): log, log1p, sqrt.
- Time-ordered (each group's own past, oldest first; needs dataset.time):
  lag_k, diff_k, pct_k, mean_k (rolling mean of the last k rows), std_k (rolling
  standard deviation), ffill / ffill_k (carry the last seen value forward, at most k rows).
- Relative (z-score, rank, winsorize[_p]), which need `by`:
  - by: date: across all rows with the same time (cross-sectional).
  - by: group: against the group's own past (expanding window, current row included).
  A global z-score or rank learns from every row, future included, so it isn't
  offered here: use `preprocess.scale` (zscore, rank), which is fitted inside folds.

All of these only look backwards or sideways in time, so they can run once on the
whole dataset before splitting; `dstk.features.leakage_test` proves it for each one.
log and sqrt turn out-of-domain values into NaN rather than raising.
"""

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

ELEMENTWISE = ("log", "log1p", "sqrt")
TIME_OPS = ("lag", "diff", "pct", "mean", "std", "ffill")
RELATIVE = ("zscore", "rank", "winsorize")
_WITH_K = re.compile(r"^(lag|diff|pct|mean|std|ffill|winsorize)_(\d+)$")


@dataclass(frozen=True)
class Op:
    name: str  # the op family, e.g. "mean"
    k: int | None  # window, lag or winsorize percent; None when not given
    text: str  # as written, e.g. "mean_4"

    @property
    def kind(self) -> str:
        if self.name in ELEMENTWISE:
            return "elementwise"
        return "time" if self.name in TIME_OPS else "relative"


def parse_op(text: str) -> Op:
    """'log' -> Op('log'); 'mean_4' -> Op('mean', 4). Raises ValueError on an unknown op."""
    if text in ELEMENTWISE or text in RELATIVE or text == "ffill":
        return Op(text, None, text)
    m = _WITH_K.match(text)
    if m and int(m.group(2)) > 0:
        k = int(m.group(2))
        if m.group(1) == "winsorize" and k >= 50:
            raise ValueError(f"{text!r}: winsorize_p clips at p% and (100-p)%, so p must be < 50")
        return Op(m.group(1), k, text)
    raise ValueError(
        f"unknown transform {text!r}. Use {', '.join(ELEMENTWISE)}, "
        f"{{{','.join(o for o in TIME_OPS)}}}_<k> (e.g. mean_4), ffill, "
        f"or {', '.join(RELATIVE)} (winsorize_<p> for p% tails)"
    )


def validate_ops(ops: list[str], by: str | None) -> list[Op]:
    """Parse ops and check they fit `by`. Raises ValueError with a fix."""
    parsed = [parse_op(o) for o in ops]
    kinds = {op.kind for op in parsed}
    if "relative" in kinds and by is None:
        raise ValueError(
            f"{[o.text for o in parsed if o.kind == 'relative']} need `by`: date (across rows "
            "at the same time) or group (against the group's own past). For a global z-score "
            "or rank use preprocess.scale, which is fitted inside folds"
        )
    if "time" in kinds and by == "date":
        raise ValueError("lag/diff/pct/mean/std/ffill run through time, so they can't be by: date")
    return parsed


@dataclass(frozen=True)
class Frame:
    """The rows a transform sees, sorted by (group, time), and their role columns."""

    df: pd.DataFrame
    time: str | None
    group: str | None

    def keys(self) -> pd.Series:
        """Series key for groupby: the group, or one key for a single series."""
        if self.group:
            return self.df[self.group]
        return pd.Series(0, index=self.df.index)


def apply_ops(x: pd.Series, ops: list[Op], frame: Frame, by: str | None) -> pd.Series:
    """Apply parsed ops in order. `frame.df` must be sorted by (group, time)."""
    x = x.astype(float) if pd.api.types.is_bool_dtype(x) else x
    for op in ops:
        if op.kind == "elementwise":
            x = _elementwise(x, op)
        elif op.kind == "time":
            _need_time(frame, op)
            x = _time_op(x, op, frame.keys())
        elif by == "date":
            _need_time(frame, op)
            x = _relative(x.groupby(frame.df[frame.time], sort=False), x, op)
        else:
            _need_time(frame, op)
            x = _expanding(x, op, frame.keys())
    return x


def _need_time(frame: Frame, op: Op) -> None:
    if not frame.time:
        raise ValueError(f"transform {op.text!r} needs dataset.time to order or align rows")


def _elementwise(x: pd.Series, op: Op) -> pd.Series:
    x = x.astype(float)
    if op.name == "log":
        return np.log(x.where(x > 0))
    if op.name == "log1p":
        return np.log1p(x.where(x > -1))
    return np.sqrt(x.where(x >= 0))


def _time_op(x: pd.Series, op: Op, keys: pd.Series) -> pd.Series:
    g = x.groupby(keys, sort=False)
    k = op.k
    if op.name == "ffill":
        return g.ffill(limit=k)
    if op.name == "lag":
        return g.shift(k)
    if op.name == "diff":
        return x - g.shift(k)
    if op.name == "pct":
        prev = g.shift(k)
        return x / prev.where(prev != 0) - 1
    roll = g.rolling(k, min_periods=k)
    out = roll.mean() if op.name == "mean" else roll.std()
    return out.reset_index(level=0, drop=True).reindex(x.index)


def _relative(g, x: pd.Series, op: Op) -> pd.Series:
    """Cross-sectional: each time's rows compared with each other."""
    if op.name == "zscore":
        std = g.transform("std")
        return (x - g.transform("mean")) / std.where(std > 0)
    if op.name == "rank":
        return g.rank(pct=True)
    p = (op.k or 1) / 100
    return x.clip(g.transform(lambda s: s.quantile(p)), g.transform(lambda s: s.quantile(1 - p)))


def _expanding(x: pd.Series, op: Op, keys: pd.Series) -> pd.Series:
    """Against the group's own past: expanding statistics up to and including each row."""
    exp = x.groupby(keys, sort=False).expanding()

    def back(s: pd.Series) -> pd.Series:
        return s.reset_index(level=0, drop=True).reindex(x.index)

    if op.name == "zscore":
        std = back(exp.std())
        return (x - back(exp.mean())) / std.where(std > 0)
    if op.name == "rank":
        return back(exp.rank(pct=True))
    p = (op.k or 1) / 100
    return x.clip(back(exp.quantile(p)), back(exp.quantile(1 - p)))
