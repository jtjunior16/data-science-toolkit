"""Fitted preprocessing: imputation, encoding, scaling and global winsorize/z-score/rank.

These learn statistics from data (medians, category lists, target means, quantiles), so
they are scikit-learn transformers that later steps fit on each fold's training rows
only and apply to its validation rows. Never fit one on the whole dataset before
splitting.

Settings come from `preprocess:` in the config::

    preprocess:
      numeric:
        impute: median          # median | mean | constant | none (keep NaN for the model)
        missing_indicator: true # add <col>_missing (0/1) for columns missing in training
        winsorize: [0.01, 0.99] # clip at training quantiles; omit to skip
        scale: standard         # none | standard (= zscore) | robust | minmax | rank
      categorical:
        impute: constant        # constant ("__missing__") | most_frequent | none
        encode: onehot          # onehot | ordinal | target | none
        min_frequency: 0.01     # onehot: rarer levels share one "infrequent" column
      columns:
        x4: {scale: none}
        zip_code: {kind: categorical, encode: target}

Target encoding uses scikit-learn's TargetEncoder, which cross-fits on the training
rows (each row is encoded from the other folds' targets), so a row never sees its own
label. Categories unseen in training are handled: one-hot gives all zeros (or the
infrequent column), ordinal gives -1, target encoding gives the training mean.
"""

from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)
from sklearn.utils.validation import check_is_fitted

from dstk.config import CategoricalPrep, Config, NumericPrep
from dstk.problem import ProblemType

MISSING_LEVEL = "__missing__"
_SKLEARN = tuple(int(p) for p in sklearn.__version__.split(".")[:2])
_NUMERIC_KEYS = set(NumericPrep.model_fields)
_CATEGORICAL_KEYS = set(CategoricalPrep.model_fields)


class Winsorizer(TransformerMixin, BaseEstimator):
    """Clip each column at quantiles learned in fit (NaN ignored and kept)."""

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(arr, self.lower, axis=0)
        self.hi_ = np.nanquantile(arr, self.upper, axis=0)
        self.n_features_in_ = arr.shape[1]
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "lo_")
        out = np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)
        if hasattr(X, "columns"):
            return pd.DataFrame(out, columns=X.columns, index=X.index)
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        default = np.array([f"x{i}" for i in range(self.n_features_in_)], dtype=object)
        return getattr(self, "feature_names_in_", default)


class MissingFlags(TransformerMixin, BaseEstimator):
    """A 0/1 `<col>_missing` column for each column that had missing values in fit."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.columns_ = [c for c in X.columns if X[c].isna().any()]
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        X = pd.DataFrame(X, columns=self.feature_names_in_)
        flags = {f"{c}_missing": X[c].isna().astype(float).to_numpy() for c in self.columns_}
        return pd.DataFrame(flags, index=X.index, columns=self.get_feature_names_out())

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_missing" for c in self.columns_], dtype=object)


def _as_text(X: pd.DataFrame) -> pd.DataFrame:
    """Categorical values as Python strings (NaN kept), so mixed types encode consistently."""
    X = pd.DataFrame(X)
    return X.apply(lambda c: c.map(lambda v: v if pd.isna(v) else str(v))).astype(object)


def _target_type(task: ProblemType) -> str:
    if task is ProblemType.BINARY:
        return "binary"
    if task is ProblemType.MULTICLASS:
        return "multiclass"
    if task.classification:
        raise ValueError(f"target encoding isn't supported for {task.value} targets yet")
    return "continuous"


def _target_encoder(task: ProblemType, seed: int) -> TargetEncoder:
    target_type = _target_type(task)
    if _SKLEARN >= (1, 9):  # shuffle/random_state deprecated in favour of a cv splitter
        splitter = StratifiedKFold if target_type != "continuous" else KFold
        return TargetEncoder(
            target_type=target_type, cv=splitter(5, shuffle=True, random_state=seed)
        )
    return TargetEncoder(target_type=target_type, shuffle=True, random_state=seed)


def _numeric_steps(s: dict[str, Any]) -> Pipeline | str:
    """Values only: missing-value flags are a separate part, so they are never scaled."""
    steps: list[tuple[str, Any]] = []
    if s["winsorize"]:
        steps.append(("winsorize", Winsorizer(*s["winsorize"])))
    if s["impute"] != "none":
        strategy = s["impute"]
        fill = s["fill_value"] if strategy == "constant" else None
        imputer = SimpleImputer(strategy=strategy, fill_value=fill, keep_empty_features=True)
        steps.append(("impute", imputer))
    scale = s["scale"]
    if scale in ("standard", "zscore"):
        steps.append(("scale", StandardScaler()))
    elif scale == "robust":
        steps.append(("scale", RobustScaler()))
    elif scale == "minmax":
        steps.append(("scale", MinMaxScaler()))
    elif scale == "rank":
        steps.append(("scale", QuantileTransformer(n_quantiles=1000, subsample=None)))
    return Pipeline(steps) if steps else "passthrough"


def _categorical_steps(s: dict[str, Any], task: ProblemType, seed: int) -> Pipeline:
    steps: list[tuple[str, Any]] = [
        ("as_text", FunctionTransformer(_as_text, feature_names_out="one-to-one"))
    ]
    if s["impute"] == "constant":
        steps.append(("impute", SimpleImputer(strategy="constant", fill_value=MISSING_LEVEL)))
    elif s["impute"] == "most_frequent":
        steps.append(("impute", SimpleImputer(strategy="most_frequent")))
    enc = s["encode"]
    if enc == "onehot":
        steps.append(
            (
                "encode",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=s["min_frequency"],
                    max_categories=s["max_categories"],
                    sparse_output=False,
                ),
            )
        )
    elif enc == "ordinal":
        steps.append(
            (
                "encode",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                    encoded_missing_value=-1,
                    min_frequency=s["min_frequency"],
                    max_categories=s["max_categories"],
                ),
            )
        )
    elif enc == "target":
        steps.append(("encode", _target_encoder(task, seed)))
    return Pipeline(steps)


def column_settings(cfg: Config, df: pd.DataFrame, features: list[str]) -> dict[str, dict]:
    """Effective settings per feature: kind plus the numeric or categorical options."""
    prep = cfg.preprocess
    unknown = sorted(set(prep.columns) - set(features))
    if unknown:
        raise ValueError(f"preprocess.columns names columns that aren't features: {unknown}")
    cats = set(cfg.dataset.categorical_columns(df))
    out = {}
    for col in features:
        override = prep.columns.get(col)
        given = override.model_dump(exclude_none=True) if override else {}
        kind = given.pop("kind", None) or ("categorical" if col in cats else "numeric")
        base = (prep.categorical if kind == "categorical" else prep.numeric).model_dump()
        allowed = _CATEGORICAL_KEYS if kind == "categorical" else _NUMERIC_KEYS
        wrong = sorted(set(given) - allowed)
        if wrong:
            raise ValueError(f"preprocess.columns.{col}: {wrong} don't apply to a {kind} column")
        settings = {**base, **given}
        model = CategoricalPrep if kind == "categorical" else NumericPrep
        model.model_validate(settings)  # same value checks as the defaults
        out[col] = {"kind": kind, **settings}
    return out


def build_preprocessor(
    cfg: Config, df: pd.DataFrame, features: list[str] | None = None
) -> ColumnTransformer:
    """An unfitted ColumnTransformer for `features` (default: the contract's features).

    `df` is used only to tell numeric from categorical columns, never to learn values.
    Output is a pandas DataFrame with readable column names.
    """
    features = features if features is not None else cfg.dataset.feature_columns(df)
    settings = column_settings(cfg, df, features)
    groups: dict[tuple, list[str]] = {}
    for col, s in settings.items():
        key = tuple(sorted((k, str(v)) for k, v in s.items()))
        groups.setdefault(key, []).append(col)
    parts: list[tuple[str, Any, list[str]]] = []
    for i, cols in enumerate(groups.values()):
        s = settings[cols[0]]
        if s["kind"] == "categorical":
            if s["encode"] == "target" and not cfg.task.supervised:
                raise ValueError("target encoding needs a target; this task is unsupervised")
            pipe = _categorical_steps(s, cfg.task, cfg.seed)
            parts.append((f"categorical_{i}", pipe, cols))
        else:
            parts.append((f"numeric_{i}", _numeric_steps(s), cols))
    flagged = [c for c, s in settings.items() if s["kind"] == "numeric" and s["missing_indicator"]]
    if flagged:
        parts.append(("missing_flags", MissingFlags(), flagged))
    ct = ColumnTransformer(parts, remainder="drop", verbose_feature_names_out=False)
    return ct.set_output(transform="pandas")
