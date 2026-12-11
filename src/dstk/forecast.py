"""Forecasting: predict a series' value `forecast.horizon` steps ahead, for one or many series.

Each row at time t gets, as its target, the same series' value h steps later; every feature
is something known at t. So a forecast is an ordinary supervised problem with no lookahead:
- features: the current value (`<target>_now`), its lags and rolling means, the value one
  season before the target time, calendar fields of the target time (known in advance), a
  trend counter, and every other feature column as of t;
- the target's time (t + h steps) bounds what each row's target covers, so walk-forward
  validation purges training rows whose targets reach into the validation period, and the
  sealed test drops the training rows whose targets fall inside it;
- models learn the change from the current value (y[t+h] - y[t]) and add it back, so tree
  models can follow a trend they never saw; `naive` (no change) is the null model.

Series are taken as regularly spaced: a step is the series' median time gap.
"""

import numpy as np
import pandas as pd

from dstk.config import Config

TARGET_AHEAD = "__target_ahead"  # the value h steps ahead: what models are scored on
TARGET_TIME = "__target_time"  # when that value is observed (t + h steps)
INTERNAL = (TARGET_AHEAD, TARGET_TIME)


def now_column(cfg: Config) -> str:
    return f"{cfg.dataset.targets[0]}_now"


def _groups(df: pd.DataFrame, cfg: Config):
    g = cfg.dataset.group
    return df.groupby(g, sort=False) if g else df.groupby(np.zeros(len(df)), sort=False)


def forecast_frame(df: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, list[str]]:
    """df with the forecast target, its time, and the forecast features added (feature names
    returned). Every feature uses the row's own series at or before its time."""
    f, d = cfg.forecast, cfg.dataset
    y_col, t_col, h = d.targets[0], d.time, f.horizon
    out = df.sort_values([c for c in (d.group, t_col) if c], kind="mergesort").copy()
    grp = _groups(out, cfg)
    y = grp[y_col]
    feats: dict[str, pd.Series] = {}
    now = now_column(cfg)
    feats[now] = out[y_col].astype(float)
    for k in f.lags:
        feats[f"{y_col}_lag_{k}"] = y.shift(k)
    for r in f.rolling:
        feats[f"{y_col}_mean_{r}"] = y.transform(lambda s, r=r: s.rolling(r, min_periods=r).mean())
    if f.season and f.season >= h:  # the value one season before the target time
        feats[f"{y_col}_season"] = y.shift(f.season - h)
    step = grp[t_col].transform(lambda s: s.diff().median())
    target_time = out[t_col] + h * step
    for part in f.calendar:
        feats[f"target_{part}"] = _calendar(target_time, part)
    if f.trend:
        feats["trend"] = grp.cumcount().astype(float)
    out[TARGET_AHEAD] = y.shift(-h)
    out[TARGET_TIME] = target_time
    new = pd.DataFrame(feats, index=out.index)
    clash = [c for c in new.columns if c in out.columns]
    if clash:
        raise ValueError(f"forecast features would overwrite columns: {clash}")
    out = pd.concat([out, new], axis=1).loc[df.index]  # back to the input's row order
    return out, list(new.columns)


def _calendar(times: pd.Series, part: str) -> pd.Series:
    if part == "weekofyear":
        return times.dt.isocalendar().week.astype(float)
    return getattr(times.dt, part).astype(float)


def split_config(cfg: Config) -> Config:
    """The config splits use: each row's target ends at its target time (purge and gap)."""
    v = cfg.validation.model_copy(update={"target_end": TARGET_TIME})
    return cfg.model_copy(update={"validation": v})
