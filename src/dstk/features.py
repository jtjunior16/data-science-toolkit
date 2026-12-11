"""Feature registry and builder: point-in-time features computed before splitting.

A new feature is one function. Put it in a project file listed under
`features.modules`, decorate it, and name it under `features.build`::

    # features.py
    from dstk.features import feature

    @feature()
    def spend_per_visit(df, ctx, spend="spend", visits="visits"):
        return df[spend] / df[visits].where(df[visits] > 0)

    @feature()
    def momentum(df, ctx, col="x1", k=4):
        return df[col] - ctx.groupby(df[col]).shift(k)   # each group's own past

    # config.yaml
    features:
      modules: [features.py]
      build:
        spv: {fn: spend_per_visit}
        mom: {fn: momentum, params: {k: [4, 12]}}      # -> mom_4, mom_12
      transforms:
        - {column: x4, ops: [log1p, mean_4]}            # -> x4_log1p_mean_4
        - {column: x1, ops: [rank], by: date}           # -> x1_rank_by_date

A function receives the frame sorted by (group, time) and a `FeatureContext`, and
returns a Series on the same index. It must use only rows at or before each row's
time: `leakage_test` checks every configured feature by truncating and perturbing
the future and requiring past values not to move.
"""

import importlib
import importlib.util
import inspect
import itertools
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dstk.config import Config
from dstk.transforms import Frame, Op, apply_ops, validate_ops

FeatureFn = Callable[..., pd.Series]


@dataclass(frozen=True)
class FeatureContext:
    """Role columns, for feature functions. The frame is sorted by (group, time)."""

    df: pd.DataFrame
    time: str | None
    group: str | None

    def groupby(self, s: pd.Series):
        """Group a series by the dataset's group (or as one series): ctx.groupby(x).shift(1)."""
        keys = self.df[self.group] if self.group else pd.Series(0, index=s.index)
        return s.groupby(keys, sort=False)


@dataclass(frozen=True)
class Feature:
    name: str
    fn: FeatureFn
    description: str = ""


class Registry:
    def __init__(self) -> None:
        self._features: dict[str, Feature] = {}

    def register(self, fn: FeatureFn, name: str | None = None) -> FeatureFn:
        name = name or fn.__name__
        old = self._features.get(name)
        if old is not None and _origin(old.fn) != _origin(fn):
            raise ValueError(f"a feature named {name!r} is already registered ({_origin(old.fn)})")
        doc = (inspect.getdoc(fn) or "").split("\n", 1)[0]
        self._features[name] = Feature(name, fn, doc)
        return fn

    def get(self, name: str) -> Feature:
        if name not in self._features:
            known = ", ".join(sorted(self._features)) or "none"
            raise KeyError(
                f"no feature function {name!r} (registered: {known}). "
                "Is its file listed under features.modules?"
            )
        return self._features[name]

    def names(self) -> list[str]:
        return sorted(self._features)


REGISTRY = Registry()


def feature(name: str | None = None, registry: Registry = REGISTRY):
    """Decorator: register a feature function under `name` (default: its own name)."""

    def deco(fn: FeatureFn) -> FeatureFn:
        return registry.register(fn, name)

    return deco


def _origin(fn: FeatureFn) -> str:
    return f"{getattr(fn, '__module__', '?')}.{getattr(fn, '__qualname__', '?')}"


# --- built-in feature functions ---------------------------------------------------
@feature()
def ratio(df: pd.DataFrame, ctx: FeatureContext, num: str, den: str) -> pd.Series:
    """num / den, missing where den is 0."""
    d = df[den].astype(float)
    return df[num].astype(float) / d.where(d != 0)


@feature()
def product(df: pd.DataFrame, ctx: FeatureContext, a: str, b: str) -> pd.Series:
    """a × b: an interaction term."""
    return df[a].astype(float) * df[b].astype(float)


# --- plan -------------------------------------------------------------------------
@dataclass(frozen=True)
class FeatureSpec:
    """One output column: a raw column or a registered function, then ops."""

    name: str
    ops: tuple[Op, ...]
    by: str | None
    column: str | None = None
    fn: str | None = None
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def source(self) -> str:
        if self.column is not None:
            return f"{self.column} -> {', '.join(o.text for o in self.ops)}"
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        ops = f" -> {', '.join(o.text for o in self.ops)}" if self.ops else ""
        return f"{self.fn}({args}){ops}"


def plan_features(cfg: Config) -> list[FeatureSpec]:
    """Every feature column the config asks for, list-valued params expanded."""
    specs: list[FeatureSpec] = []
    for name, b in cfg.features.build.items():
        ops = tuple(validate_ops(b.ops, b.by))
        grid = {k: v for k, v in b.params.items() if isinstance(v, list)}
        fixed = {k: v for k, v in b.params.items() if not isinstance(v, list)}
        for combo in itertools.product(*grid.values()) if grid else [()]:
            params = {**fixed, **dict(zip(grid, combo, strict=True))}
            out = "_".join([name, *map(str, combo)])
            specs.append(FeatureSpec(out, ops, b.by, fn=b.fn, params=params))
    for t in cfg.features.transforms:
        ops = tuple(validate_ops(t.ops, t.by))
        specs.append(FeatureSpec(t.output, ops, t.by, column=t.column))
    names = [s.name for s in specs]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"two features would have the same name: {dupes}; set `name`")
    return specs


def load_feature_modules(cfg: Config) -> None:
    """Import the project's feature files (paths relative to the config) or modules."""
    for entry in cfg.features.modules:
        if entry.endswith(".py"):
            path = cfg.resolve(entry)
            if not path.exists():
                raise FileNotFoundError(f"feature module not found: {path}")
            mod_name = f"dstk_project_features.{path.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, path)
            assert spec and spec.loader
            module = importlib.util.module_from_spec(spec)
            sys.modules[mod_name] = module
            spec.loader.exec_module(module)
        else:
            importlib.import_module(entry)


# --- build ------------------------------------------------------------------------
def _sorted(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    keys = [c for c in (cfg.dataset.group, cfg.dataset.time) if c and c in df.columns]
    return df.sort_values(keys, kind="mergesort") if keys else df


def _check_order(df: pd.DataFrame, cfg: Config, spec: FeatureSpec) -> None:
    """Time-ordered ops need one row per (group, time): otherwise "previous" is ambiguous."""
    if not any(op.kind in ("time", "relative") for op in spec.ops) or spec.by == "date":
        return
    keys = [c for c in (cfg.dataset.group, cfg.dataset.time) if c]
    if cfg.dataset.time and df.duplicated(subset=keys).any():
        raise ValueError(
            f"feature {spec.name!r} runs through time, but some ({', '.join(keys)}) pairs repeat; "
            "set dataset.group to the series id, or use by: date"
        )


def compute_feature(
    df: pd.DataFrame, cfg: Config, spec: FeatureSpec, registry: Registry = REGISTRY
) -> pd.Series:
    """One feature column for `df` (any row order), on df's index."""
    srt = _sorted(df, cfg)
    _check_order(srt, cfg, spec)
    time, group = cfg.dataset.time, cfg.dataset.group
    if spec.column is not None:
        if spec.column not in srt.columns:
            raise KeyError(f"feature {spec.name!r}: column {spec.column!r} is not in the data")
        x = srt[spec.column]
    else:
        assert spec.fn is not None
        fn = registry.get(spec.fn).fn
        x = fn(srt, FeatureContext(srt, time, group), **spec.params)
        if not isinstance(x, pd.Series) or not x.index.equals(srt.index):
            raise TypeError(
                f"feature function {spec.fn!r} must return a Series on the frame's index"
            )
    x = apply_ops(x, list(spec.ops), Frame(srt, time, group), spec.by)
    return x.reindex(df.index).rename(spec.name)


def build_features(
    df: pd.DataFrame, cfg: Config, registry: Registry = REGISTRY
) -> tuple[pd.DataFrame, list[str]]:
    """df with every configured feature added, and the new column names."""
    load_feature_modules(cfg)
    specs = plan_features(cfg)
    clash = [s.name for s in specs if s.name in df.columns]
    if clash:
        raise ValueError(f"features would overwrite existing columns: {clash}; set `name`")
    new = {s.name: compute_feature(df, cfg, s, registry) for s in specs}
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1), list(new)


def model_feature_columns(cfg: Config, df: pd.DataFrame, new: list[str]) -> list[str]:
    """Features for modeling: declared (or all non-role) columns plus the built ones."""
    base = cfg.dataset.feature_columns(df)
    return list(dict.fromkeys([*base, *new]))


# --- leakage test ---------------------------------------------------------------------
@dataclass(frozen=True)
class LeakageResult:
    feature: str
    passed: bool | None  # None: not testable (no time column)
    detail: str


def _perturb_future(df: pd.DataFrame, cfg: Config, future: np.ndarray, seed: int) -> pd.DataFrame:
    """Change every non-role value (targets included) in future rows."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    keep = {cfg.dataset.row_id, cfg.dataset.time, cfg.dataset.group, cfg.dataset.split}
    n = int(future.sum())
    for col in out.columns:
        if col in keep or n == 0:
            continue
        s = out[col]
        if pd.api.types.is_bool_dtype(s):
            out.loc[future, col] = ~s[future].astype(bool)
        elif pd.api.types.is_numeric_dtype(s):
            vals = s[future].astype(float).to_numpy()
            spread = np.nanstd(s.astype(float)) or 1.0
            out[col] = s.astype(float)
            out.loc[future, col] = vals * rng.uniform(0.5, 1.5, n) + rng.normal(0, spread, n)
        else:
            pool = s.dropna().unique()
            if len(pool):
                out[col] = s.astype(object)
                out.loc[future, col] = rng.choice(pool, n)
    return out


def _same(a: pd.Series, b: pd.Series) -> int:
    """How many values differ (NaN equals NaN)."""
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
        close = np.isclose(x, y, rtol=1e-9, atol=1e-12, equal_nan=True)
        return int((~close).sum())
    eq = (a == b) | (a.isna() & b.isna())
    return int((~eq).sum())


def leakage_test(
    df: pd.DataFrame,
    cfg: Config,
    registry: Registry = REGISTRY,
    cutoffs: tuple[float, ...] = (0.5, 0.8),
    seed: int = 0,
) -> list[LeakageResult]:
    """Every configured feature, at each cutoff (a quantile of time):

    1. truncation: computed on rows up to the cutoff only, past values equal the full build;
    2. perturbation: with every value after the cutoff changed, past values don't move.
    """
    load_feature_modules(cfg)
    specs = plan_features(cfg)
    time = cfg.dataset.time
    if not time or time not in df.columns:
        why = "no time column: nothing is in the future"
        return [LeakageResult(s.name, None, why) for s in specs]
    results = []
    times = df[time]
    for spec in specs:
        full = compute_feature(df, cfg, spec, registry)
        problems = []
        for i, q in enumerate(cutoffs):
            cutoff = times.quantile(q, interpolation="lower")
            past = (times <= cutoff).to_numpy()
            if past.all() or not past.any():
                continue
            trunc = compute_feature(df[past], cfg, spec, registry)
            n_trunc = _same(full[past], trunc)
            pert = _perturb_future(df, cfg, ~past, seed + i)
            n_pert = _same(full[past], compute_feature(pert, cfg, spec, registry)[past])
            when = f"{cutoff:%Y-%m-%d}" if hasattr(cutoff, "strftime") else str(cutoff)
            if n_trunc or n_pert:
                problems.append(
                    f"after {when}: removing the future changes {n_trunc} past values, "
                    f"altering it changes {n_pert}"
                )
        detail = "; ".join(problems) if problems else f"past values stable at cutoffs {cutoffs}"
        results.append(LeakageResult(spec.name, not problems, detail))
    return results


def assert_point_in_time(df: pd.DataFrame, cfg: Config, registry: Registry = REGISTRY) -> None:
    """For a project's tests: fail if any configured feature uses the future."""
    failed = [r for r in leakage_test(df, cfg, registry) if r.passed is False]
    if failed:
        lines = "\n".join(f"  {r.feature}: {r.detail}" for r in failed)
        raise AssertionError(f"features that look ahead:\n{lines}")
