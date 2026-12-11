"""Data checks run on load: they flag problems, they never fix them.

Each check adds `Finding`s with a severity:
- error: the data breaks the contract and modeling should not start
  (a missing column, duplicate row ids, a target of the wrong type, an unparseable time).
- warning: probably a problem, worth a look (high missing rates, a feature that
  predicts the target almost perfectly, drift between older and newer rows).
- info: context (e.g. which rows the drift check compared).

Drift uses the population stability index (PSI). On small samples raw PSI is well
above zero even when nothing shifted, so the report shows PSI minus its chance level,
(bins - 1) * (1/n_reference + 1/n_newer), and a column is flagged only when that
corrected PSI passes the threshold *and* the shift is unlikely to be chance
(p < 0.01: under no drift, PSI / (1/n_reference + 1/n_newer) is roughly chi-squared
with bins - 1 degrees of freedom).

Checks that look at the target (leakage red flags) use training rows only, so they
never peek at a sealed test set's labels.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2

from dstk.config import Config
from dstk.problem import ProblemType

ERROR, WARNING, INFO = "error", "warning", "info"
_MIN_PAIRS = 20  # fewest non-missing rows for an association or drift estimate
_PSI_BINS = 10
_EPS = 1e-4
_DRIFT_P = 0.01
DRIFT_COLUMNS = ["column", "psi", "psi_raw", "noise", "p_value", "status"]


@dataclass(frozen=True)
class Finding:
    check: str
    severity: str
    message: str
    column: str | None = None
    value: float | None = None


@dataclass
class CheckReport:
    findings: list[Finding]
    n_rows: int
    features: list[str]
    drift: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(columns=DRIFT_COLUMNS))

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == ERROR]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == WARNING]

    @property
    def ok(self) -> bool:
        """No errors (warnings are allowed)."""
        return not self.errors

    def by_check(self, check: str) -> list[Finding]:
        return [f for f in self.findings if f.check == check]

    def to_frame(self) -> pd.DataFrame:
        cols = ["severity", "check", "column", "message", "value"]
        return pd.DataFrame([{c: getattr(f, c) for c in cols} for f in self.findings], columns=cols)

    def format(self) -> str:
        head = (
            f"{self.n_rows:,} rows, {len(self.features)} features: "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"
        )
        lines = [head]
        order = {ERROR: 0, WARNING: 1, INFO: 2}
        for f in sorted(self.findings, key=lambda f: order[f.severity]):
            where = f" [{f.column}]" if f.column else ""
            lines.append(f"  {f.severity.upper():7} {f.check}{where}: {f.message}")
        return "\n".join(lines)

    def raise_for_errors(self) -> "CheckReport":
        if self.errors:
            raise ValueError("data checks failed:\n" + self.format())
        return self


def run_checks(df: pd.DataFrame, cfg: Config, newer: pd.DataFrame | None = None) -> CheckReport:
    """Validate `df` against the config's dataset contract.

    newer: optional newer data to compare with for drift. Without it, drift compares
    train rows with test rows (if the contract has a split column), or the oldest
    rows with the most recent `checks.drift_recent_fraction` (if it has a time column).
    """
    c = _Checker(df, cfg)
    c.columns()
    c.row_id()
    c.duplicates()
    c.time()
    c.target()
    c.features()
    c.ranges()
    c.unknown_categories(newer)
    c.leakage()
    drift = c.drift(newer)
    return CheckReport(c.findings, len(df), c.feats, drift)


class _Checker:
    def __init__(self, df: pd.DataFrame, cfg: Config):
        self.df, self.cfg = df, cfg
        self.spec, self.opts, self.task = cfg.dataset, cfg.checks, cfg.task
        self.findings: list[Finding] = []
        self.feats = [c for c in self.spec.feature_columns(df) if c in df.columns]
        self.cats = set(self.spec.categorical_columns(df))
        self.train = self._train_rows()

    def add(self, check, severity, message, column=None, value=None) -> None:
        val = None if value is None else float(value)
        self.findings.append(Finding(check, severity, message, column, val))

    def by(self, check: str) -> list[Finding]:
        return [f for f in self.findings if f.check == check]

    def has(self, col: str | None) -> bool:
        return bool(col) and col in self.df.columns

    def _train_rows(self) -> pd.DataFrame:
        split = self.spec.split
        if self.has(split):
            return self.df[self.df[split] == self.spec.split_labels.train]
        return self.df

    # --- contract ---------------------------------------------------------------
    def columns(self) -> None:
        for col in self.spec.required_columns():
            if col not in self.df.columns:
                self.add("columns", ERROR, "column named in the config is missing", col)
        if not self.feats:
            self.add("columns", ERROR, "no feature columns")
        split = self.spec.split
        if self.has(split):
            labels = self.spec.split_labels
            seen = set(self.df[split].dropna().unique())
            unknown = seen - {labels.train, labels.test}
            if unknown:
                self.add("split", ERROR, f"unknown split labels {sorted(map(str, unknown))}", split)
            if labels.train not in seen:
                self.add("split", ERROR, f"no rows labelled {labels.train!r}", split)
            missing = self.df[split].isna().sum()
            if missing:
                self.add("split", ERROR, f"{missing:,} rows have no split label", split)

    def row_id(self) -> None:
        col = self.spec.row_id
        if not self.has(col):
            return
        ids = self.df[col]
        if ids.isna().any():
            self.add("row_id", ERROR, f"{ids.isna().sum():,} missing row ids", col)
        dup = ids.dropna().duplicated().sum()
        if dup:
            self.add("row_id", ERROR, f"{dup:,} duplicate row ids", col, dup)

    def duplicates(self) -> None:
        cols = [c for c in self.df.columns if c != self.spec.row_id]
        if cols:
            dup = self.df.duplicated(subset=cols).sum()
            if dup:
                msg = f"{dup:,} rows are exact copies of another row (ignoring the row id)"
                self.add("duplicates", WARNING, msg, value=dup)
        # In forecasting a group is one series: it should have one row per time.
        g, t = self.spec.group, self.spec.time
        if self.task is ProblemType.FORECAST and self.has(g) and self.has(t):
            dup = self.df.duplicated(subset=[g, t]).sum()
            if dup:
                msg = f"{dup:,} repeated ({g}, {t}) pairs; a series needs one row per time"
                self.add("duplicates", WARNING, msg, value=dup)

    def time(self) -> None:
        col = self.spec.time
        if not self.has(col):
            return
        s = self.df[col]
        if not pd.api.types.is_datetime64_any_dtype(s):
            self.add("time", ERROR, f"not a datetime column (dtype {s.dtype})", col)
            return
        if s.isna().any():
            self.add("time", ERROR, f"{s.isna().sum():,} missing times", col)

    # --- target -----------------------------------------------------------------
    def target(self) -> None:
        if not self.task.supervised:
            return
        for col in self.spec.targets:
            if not self.has(col):
                continue
            y = self.df[col]
            miss = y.isna().sum()
            if miss:
                self.add("target", WARNING, f"{miss:,} rows have no target", col, miss)
            y = y.dropna()
            if y.empty:
                self.add("target", ERROR, "target has no values", col)
                continue
            self._target_type(col, y)

    def _target_type(self, col: str, y: pd.Series) -> None:
        task, n_levels = self.task, y.nunique()
        if task.numeric_target and not _is_numeric(y):
            msg = f"a {task.value} target must be numeric (dtype {y.dtype})"
            self.add("target", ERROR, msg, col)
            return
        if task is ProblemType.BINARY and n_levels != 2:
            self.add("target", ERROR, f"a binary target needs 2 classes, found {n_levels}", col)
        elif task is ProblemType.MULTICLASS and n_levels < 3:
            hint = " (use task: binary)" if n_levels == 2 else ""
            msg = f"a multiclass target needs 3+ classes, found {n_levels}{hint}"
            self.add("target", ERROR, msg, col)
        elif task is ProblemType.MULTILABEL and not set(y.unique()) <= {0, 1}:
            self.add("target", ERROR, "each multilabel target column must be 0/1", col)
        elif task is ProblemType.SURVIVAL:
            if (y < 0).any():
                self.add("target", ERROR, f"{(y < 0).sum():,} negative durations", col)
            ev = self.spec.event
            if self.has(ev) and not set(self.df[ev].dropna().unique()) <= {0, 1}:
                self.add("target", ERROR, "the event column must be 0/1 (1 = event seen)", ev)
        elif task is ProblemType.ORDINAL and not np.allclose(y, np.round(y)):
            self.add("target", WARNING, "ordinal target has non-integer values", col)

        if task.classification:
            counts = y.value_counts()
            small = counts[counts < self.opts.min_class_rows]
            for level, n in small.items():
                msg = (
                    f"class {level!r} has only {n} rows (min_class_rows={self.opts.min_class_rows})"
                )
                self.add("target", WARNING, msg, col, n)

    # --- features ---------------------------------------------------------------
    def features(self) -> None:
        n = len(self.df)
        for col in self.feats:
            s = self.df[col]
            rate = s.isna().mean() if n else 0.0
            if rate == 1:
                self.add("missing", WARNING, "feature is entirely missing", col, rate)
                continue
            if rate > self.opts.max_missing:
                msg = f"{rate:.0%} missing (max_missing={self.opts.max_missing:.0%})"
                self.add("missing", WARNING, msg, col, rate)
            if s.nunique(dropna=True) <= 1:
                self.add("constant", WARNING, "feature has a single value", col)
            if pd.api.types.is_datetime64_any_dtype(s):
                msg = "datetime used as a feature; declare it as dataset.time or derive features"
                self.add("types", WARNING, msg, col)
            elif col in self.cats:
                self._categorical_feature(col, s)
            elif _is_numeric(s):
                inf = np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).sum()
                if inf:
                    self.add("types", WARNING, f"{inf:,} infinite values", col, inf)
            else:
                self.add("types", WARNING, f"unsupported dtype {s.dtype}", col)

    def _categorical_feature(self, col: str, s: pd.Series) -> None:
        vals = s.dropna()
        if vals.empty:
            return
        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            as_num = pd.to_numeric(vals, errors="coerce")
            if as_num.notna().mean() > 0.9:
                msg = "text column holds numbers; convert it, or declare it categorical on purpose"
                self.add("types", WARNING, msg, col)
        ratio = vals.nunique() / len(vals)
        if len(vals) >= _MIN_PAIRS and ratio >= self.opts.id_like_ratio:
            msg = f"{ratio:.0%} of values are unique: looks like an identifier, not a feature"
            self.add("id_like", WARNING, msg, col, ratio)

    def ranges(self) -> None:
        for col, (lo, hi) in self.opts.ranges.items():
            if not self.has(col):
                self.add("ranges", WARNING, "range given for a column that isn't in the data", col)
                continue
            s = pd.to_numeric(self.df[col], errors="coerce")
            bad = pd.Series(False, index=s.index)
            if lo is not None:
                bad |= s < lo
            if hi is not None:
                bad |= s > hi
            if bad.any():
                msg = f"{bad.sum():,} values outside [{lo}, {hi}]"
                self.add("ranges", WARNING, msg, col, bad.sum())
        for col, allowed in self.opts.allowed_categories.items():
            if not self.has(col):
                msg = "allowed categories given for a column that isn't in the data"
                self.add("categories", WARNING, msg, col)
                continue
            vals = self.df[col].dropna()
            extra = sorted(map(str, set(vals.unique()) - set(allowed)))
            if extra:
                shown = ", ".join(extra[:5]) + (" ..." if len(extra) > 5 else "")
                msg = f"{len(extra)} value(s) not in allowed_categories: {shown}"
                self.add("categories", WARNING, msg, col, len(extra))

    def unknown_categories(self, newer: pd.DataFrame | None) -> None:
        """Categories in newer or test rows that training rows never show."""
        if newer is not None:
            later = newer
        elif self.has(self.spec.split):
            later = self.df[self.df[self.spec.split] == self.spec.split_labels.test]
        else:
            return
        if later.empty:
            return
        for col in sorted(self.cats):
            if col not in later.columns:
                continue
            known = set(self.train[col].dropna().unique())
            new = later[col].dropna()
            unseen = new[~new.isin(known)]
            if len(unseen):
                levels = sorted(map(str, unseen.unique()))
                shown = ", ".join(levels[:5]) + (" ..." if len(levels) > 5 else "")
                msg = f"{len(unseen):,} newer rows have categories unseen in training: {shown}"
                self.add("unknown_categories", WARNING, msg, col, len(unseen))

    # --- leakage ----------------------------------------------------------------
    def leakage(self) -> None:
        """Features that predict the target almost perfectly: often a leak of the answer."""
        if not self.task.supervised:
            return
        thr = self.opts.leakage_threshold
        id_like = {f.column for f in self.by("id_like")}
        for target in self.spec.targets:
            if not self.has(target):
                continue
            y = self.train[target]
            for col in self.feats:
                if col in id_like:
                    continue
                strength, how = self._association(self.train[col], y, col in self.cats)
                if strength is not None and strength >= thr:
                    msg = (
                        f"predicts {target!r} almost perfectly ({how} {strength:.3f}); "
                        "check it is known before the target is"
                    )
                    self.add("leakage", WARNING, msg, col, strength)

    def _association(self, x: pd.Series, y: pd.Series, categorical: bool):
        """(strength in [0, 1], how it was measured), or (None, "") if it can't be measured."""
        ok = x.notna() & y.notna()
        x, y = x[ok], y[ok]
        if len(x) < _MIN_PAIRS or x.nunique() < 2 or y.nunique() < 2:
            return None, ""
        discrete_y = self.task.classification
        if categorical or not _is_numeric(x):
            if discrete_y:
                purity = y.groupby(x).agg(lambda v: v.value_counts().iloc[0]).sum() / len(y)
                base = y.value_counts().iloc[0] / len(y)
                return (purity - base) / (1 - base), "class purity gain"
            if not _is_numeric(y):
                return None, ""
            yv = y.astype(float)
            total = ((yv - yv.mean()) ** 2).sum()
            between = (yv.groupby(x).transform("mean") - yv.mean()).pow(2).sum()
            return (between / total if total else None), "eta squared"
        xv = x.astype(float)
        if discrete_y:
            if y.nunique() == 2:
                level = y.unique()[0]
                return abs(2 * _auc(xv, (y == level).to_numpy()) - 1), "|2*AUC - 1|"
            # multiclass: share of the feature's variance explained by the class. One feature
            # often separates one class; a leak separates them all (in any order).
            total = ((xv - xv.mean()) ** 2).sum()
            between = ((xv.groupby(y).transform("mean") - xv.mean()) ** 2).sum()
            return (between / total if total else None), "class eta squared"
        if not _is_numeric(y):
            return None, ""
        rho = xv.rank().corr(y.astype(float).rank())
        return (abs(rho) if pd.notna(rho) else None), "|Spearman|"

    # --- drift ------------------------------------------------------------------
    def drift(self, newer: pd.DataFrame | None) -> pd.DataFrame:
        ref, cur, label = self._drift_pair(newer)
        if ref is None:
            self.add("drift", INFO, "no newer rows to compare (no split, time or newer data)")
            return pd.DataFrame(columns=DRIFT_COLUMNS)
        msg = f"compared {len(ref):,} {label[0]} rows with {len(cur):,} {label[1]} rows"
        self.add("drift", INFO, msg)
        rows = []
        for col in self.feats:
            if col not in cur.columns:
                continue
            a, b = ref[col], cur[col]
            if a.notna().sum() < _MIN_PAIRS or b.notna().sum() < _MIN_PAIRS:
                continue
            if col in self.cats or not _is_numeric(a):
                raw, k = _psi_categorical(a, b)
            else:
                raw, k = _psi_numeric(a.astype(float), b.astype(float))
            scale = 1 / len(a) + 1 / len(b)
            noise = (k - 1) * scale
            psi = max(raw - noise, 0.0)
            p_value = float(chi2.sf(raw / scale, max(k - 1, 1)))
            status = "ok"
            if p_value < _DRIFT_P and psi >= self.opts.drift_psi_alert:
                status = "alert"
            elif p_value < _DRIFT_P and psi >= self.opts.drift_psi_warn:
                status = "warn"
            rows.append(
                {
                    "column": col,
                    "psi": psi,
                    "psi_raw": raw,
                    "noise": noise,
                    "p_value": p_value,
                    "status": status,
                }
            )
            if status != "ok":
                msg = (
                    f"distribution shifted between {label[0]} and {label[1]} rows "
                    f"(PSI {psi:.2f} above chance)"
                )
                self.add("drift", WARNING, msg, col, psi)
        return pd.DataFrame(rows, columns=DRIFT_COLUMNS)

    def _drift_pair(self, newer):
        if newer is not None:
            return self.train, newer, ("training", "newer")
        split = self.spec.split
        if self.has(split):
            test = self.df[self.df[split] == self.spec.split_labels.test]
            if len(test):
                return self.train, test, ("train", "test")
        t = self.spec.time
        if self.has(t) and pd.api.types.is_datetime64_any_dtype(self.df[t]):
            times = self.df[t]
            cutoff = times.quantile(1 - self.opts.drift_recent_fraction)
            old, recent = self.df[times < cutoff], self.df[times >= cutoff]
            if len(old) and len(recent):
                return old, recent, ("older", f"recent (from {cutoff:%Y-%m-%d})")
        return None, None, None


def _is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def _auc(x: pd.Series, positive: np.ndarray) -> float:
    """ROC AUC of score x for a boolean label (Mann-Whitney), ties averaged."""
    n1 = positive.sum()
    n0 = len(positive) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = x.rank().to_numpy()
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _psi(ref: np.ndarray, cur: np.ndarray) -> tuple[float, int]:
    """PSI and the number of bins either sample uses (for the chance-level correction)."""
    used = (ref > 0) | (cur > 0)
    ref = np.clip(ref[used], _EPS, None)
    cur = np.clip(cur[used], _EPS, None)
    return float(np.sum((cur - ref) * np.log(cur / ref))), int(used.sum())


def _psi_numeric(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    """PSI over the reference's deciles; missing values are their own bin."""
    a, b = a.replace([np.inf, -np.inf], np.nan), b.replace([np.inf, -np.inf], np.nan)
    edges = np.unique(np.nanquantile(a.to_numpy(), np.linspace(0, 1, _PSI_BINS + 1)))
    if len(edges) < 2:  # a single value: split around it
        edges = np.array([edges[0], edges[0]])
    edges = np.concatenate([[-np.inf], edges[1:-1], [np.inf]])

    def props(s: pd.Series) -> np.ndarray:
        counts = pd.cut(s, edges).value_counts(sort=False).to_numpy()
        return np.append(counts, s.isna().sum()) / len(s)

    return _psi(props(a), props(b))


def _psi_categorical(a: pd.Series, b: pd.Series) -> tuple[float, int]:
    pa = a.astype(object).fillna("<missing>").value_counts(normalize=True)
    pb = b.astype(object).fillna("<missing>").value_counts(normalize=True)
    levels = pa.index.union(pb.index)
    return _psi(
        pa.reindex(levels, fill_value=0).to_numpy(), pb.reindex(levels, fill_value=0).to_numpy()
    )
