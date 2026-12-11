"""Run models: cross-validate, score, save. The engine behind `dstk run`.

For each model in the config (or the task's defaults):
1. Load the data, build the point-in-time features, label train/test/gap rows, make folds.
2. In every fold, fit Pipeline([preprocess, model]) on the fold's training rows and
   predict its validation rows: out-of-fold (OOF) predictions for every train row.
3. Score the pooled OOF predictions (bootstrap intervals), per fold, and against the null
   model on the same rows (skill z).
4. Refit on every train row and save the pipeline (unless run.save_model is false).
5. Save the run folder and count it as a trial.

Test rows are never touched here: scoring the sealed test set is a separate, one-time step.
"""

import hashlib
import importlib.util
import json
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from dstk._optional import require
from dstk._version import __version__
from dstk.combine import detail, fit_ensemble, member_entries, tune
from dstk.config import ClassificationConfig, Config, ModelEntry, PreprocessConfig
from dstk.explain import (
    ShapSkipped,
    permutation_drop,
    shap_importance,
    shap_values,
    summarise_permutation,
)
from dstk.features import build_features, model_feature_columns
from dstk.forecast import (
    INTERNAL,
    TARGET_AHEAD,
    TARGET_TIME,
    forecast_frame,
    now_column,
    split_config,
)
from dstk.loaders import load_data
from dstk.metrics import (
    COVERAGE,
    Skill,
    brier_by_time,
    hurdle_z,
    luck_hurdle,
    metrics_for,
    nominal_coverage,
    per_label,
    pinball_by_level,
    primary_metric,
    quantile_calibration,
    reliability,
    score,
    skill_vs_null,
    survival_calibration,
)
from dstk.models import NULL_MODEL, default_models, get_model, grid_for, make_estimator
from dstk.models.imbalance import ImbalancedClassifier
from dstk.models.quantile import level_column, middle_level
from dstk.models.selection import TopKSelector
from dstk.models.survival import survival_column
from dstk.preprocess import build_preprocessor
from dstk.problem import ProblemType
from dstk.sealed import TRAIN, assign_split, config_hash
from dstk.splits import Fold, describe_folds, make_splits, resolve_method, validate_folds
from dstk.store import REPRODUCTION, RunStore


@dataclass
class Prepared:
    """Everything a model run needs, computed once per batch."""

    cfg: Config
    df: pd.DataFrame  # data with built features
    features: list[str]
    labels: pd.Series
    folds: list[Fold]
    target: str
    data_hash: str
    clusters: np.ndarray | None = None  # bootstrap clusters (dates, else groups)
    classes: list | None = None  # classification: labels in code order (binary: positive last)
    codes: np.ndarray | None = None  # classification: class code per row (NaN = no target)
    rank_groups: np.ndarray | None = None  # ranking: the group (date or query) per row
    train_y: np.ndarray | None = None  # ranking with train_target: rank: what models learn
    levels: tuple[float, ...] | None = None  # quantile: the levels each model predicts
    multilabel: list[str] | None = None  # multi-label: the 0/1 target columns, in order
    event: str | None = None  # survival: the event column (1 = seen, 0 = censored)
    times: tuple[float, ...] | None = None  # survival: the times models predict S(t) at
    forecast_now: str | None = None  # forecast: the current-value column added back
    reference: np.ndarray | None = None  # unsupervised: reference labels as numbers (scoring)
    reference_labels: np.ndarray | None = None  # unsupervised: reference labels as written

    @property
    def grid(self) -> tuple[float, ...] | None:
        """What the task's metrics are bound to: quantile levels or survival times."""
        return self.levels if self.levels is not None else self.times

    null_oof: pd.DataFrame | None = field(default=None, repr=False)


def prepare(cfg: Config, df: pd.DataFrame | None = None) -> Prepared:
    if not cfg.task.supervised:  # clustering, PCA, anomaly: no target (dstk.unsupervised)
        from dstk import unsupervised

        return unsupervised.prepare(cfg, df)
    multi = cfg.task is ProblemType.MULTILABEL
    if not cfg.task.supervised or (len(cfg.dataset.targets) != 1 and not multi):
        raise NotImplementedError("`dstk run` supports supervised tasks only so far")
    raw = load_data(cfg) if df is None else df
    built, new = build_features(raw, cfg)
    forecasting = cfg.task is ProblemType.FORECAST
    split_cfg = cfg
    if forecasting:  # target = the value h steps ahead; its time bounds purging and the gap
        built, extra = forecast_frame(built, cfg)
        new = [*new, *extra]
        split_cfg = split_config(cfg)
    features = [f for f in model_feature_columns(cfg, built, new) if f not in INTERNAL]
    labels = assign_split(built, split_cfg)
    folds = make_splits(built, split_cfg, labels)
    if not folds:
        raise ValueError("no cross-validation folds: check the validation settings (dstk folds)")
    validate_folds(built, split_cfg, folds, labels)
    d = cfg.dataset
    cluster_col = d.time if d.time else d.group
    clusters = built[cluster_col].to_numpy() if cluster_col else None
    digest = pd.util.hash_pandas_object(raw, index=False).to_numpy()
    data_hash = hashlib.sha256(digest.tobytes()).hexdigest()[:12]
    target = TARGET_AHEAD if forecasting else d.targets[0]
    classes = codes = None
    if cfg.task.class_target:
        classes = class_order(cfg, built.loc[(labels == TRAIN).to_numpy(), target])
        codes = encode(built[target], classes)
    prep = Prepared(
        cfg, built, features, labels, folds, target, data_hash, clusters, classes, codes
    )
    prep.levels = cfg.levels()
    if multi:
        prep.multilabel = list(d.targets)
    if forecasting:  # models learn the change from the current value
        prep.forecast_now = now_column(cfg)
        prep.train_y = (built[TARGET_AHEAD] - built[prep.forecast_now]).to_numpy(dtype=float)
    if cfg.task is ProblemType.SURVIVAL:
        prep.event = d.event
        prep.times = survival_times(cfg, built.loc[(labels == TRAIN).to_numpy()], target)
    rank_col = cfg.rank_column()
    if rank_col:
        prep.rank_groups = built[rank_col].to_numpy()
        prep.clusters = prep.rank_groups  # resample whole groups
        if cfg.ranking.train_target == "rank":
            # each row's percentile within its own group: same-group rows only, point in time
            prep.train_y = built[target].groupby(built[rank_col]).rank(pct=True).to_numpy()
    return prep


def survival_times(cfg: Config, train: pd.DataFrame, target: str) -> tuple[float, ...]:
    """The prediction times: survival.times, else evenly spaced quantiles of the training rows'
    event times (training rows only; the sealed test never sets them), to 4 significant
    figures."""
    if cfg.survival.times:
        return tuple(cfg.survival.times)
    seen = train[train[cfg.dataset.event] == 1][target].dropna().to_numpy(dtype=float)
    if len(seen) < 2:
        raise ValueError("a survival task needs at least 2 training rows with an event")
    k = cfg.survival.n_times
    qs = np.quantile(seen, np.arange(1, k + 1) / (k + 1))
    return tuple(sorted({float(f"{q:.4g}") for q in qs if q > 0}))


def _sortable(v):
    return (0, v, "") if isinstance(v, int | float | np.number) else (1, 0, str(v))


def class_order(cfg: Config, y: pd.Series) -> list:
    """Training labels in code order. Binary: the positive class gets code 1. Ordinal: lowest
    to highest (`ordinal.order`, else sorted)."""
    seen = [v.item() if isinstance(v, np.generic) else v for v in pd.unique(y.dropna())]
    classes = sorted(seen, key=_sortable)
    if cfg.task is ProblemType.ORDINAL:
        if cfg.ordinal.order:
            order = list(cfg.ordinal.order)
            unknown = [c for c in classes if not any(c == o or str(c) == str(o) for o in order)]
            if unknown:
                raise ValueError(f"ordinal.order {order} lacks training labels {unknown}")
            # keep the data's own values (types) where they match an order entry
            classes = [next((c for c in seen if c == o or str(c) == str(o)), o) for o in order]
        if len(classes) < 3:
            raise ValueError(f"an ordinal target needs 3+ classes, found {classes}")
    if cfg.task is ProblemType.BINARY:
        if len(classes) != 2:
            raise ValueError(f"a binary target needs 2 classes in training, found {classes}")
        pos = cfg.classification.positive_class
        if pos is not None:
            match = [c for c in classes if c == pos or str(c) == str(pos)]
            if not match:
                raise ValueError(f"positive_class {pos!r} is not a training label {classes}")
            i = classes.index(match[0])
            classes = classes[:i] + classes[i + 1 :] + [match[0]]
    elif cfg.task is ProblemType.MULTICLASS and len(classes) < 3:
        raise ValueError(f"a multiclass target needs 3+ classes in training, found {classes}")
    return classes


def encode(y: pd.Series, classes: list) -> np.ndarray:
    """Class code per row; NaN where the target is missing or a label unseen in training."""
    lookup = {str(c): i for i, c in enumerate(classes)}
    return y.map(lambda v: np.nan if pd.isna(v) else lookup.get(str(v), np.nan)).to_numpy(
        dtype=float
    )


def entry_config(cfg: Config, entry: ModelEntry) -> Config:
    """The config with the model's preprocess override merged in."""
    if not entry.preprocess:
        return cfg
    merged = _deep_merge(cfg.preprocess.model_dump(), entry.preprocess)
    out = cfg.model_copy(update={"preprocess": PreprocessConfig.model_validate(merged)})
    out.base_dir = cfg.base_dir
    return out


def _deep_merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = (
            _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
        )
    return out


def entry_classification(cfg: Config, entry: ModelEntry) -> ClassificationConfig:
    """The classification settings with the model's override merged in."""
    if not entry.classification:
        return cfg.classification
    return ClassificationConfig.model_validate(
        {**cfg.classification.model_dump(), **entry.classification}
    )


def make_pipeline(prep: Prepared, entry: ModelEntry) -> Pipeline:
    cfg = entry_config(prep.cfg, entry)
    pre = build_preprocessor(cfg, prep.df, prep.features)
    est = make_estimator(entry.model, cfg.task, entry.params, cfg.seed, prep.levels, prep.times)
    cc = entry_classification(cfg, entry)
    imbalance = (cc.class_weight, cc.resample, cc.calibrate) != ("none", "none", "none")
    if imbalance and cfg.task not in (ProblemType.BINARY, ProblemType.MULTICLASS):
        raise ValueError(
            f"class weights, resampling and calibration are for binary and multiclass tasks, "
            f"not {cfg.task.value}"
        )
    if prep.classes is not None:
        if imbalance:
            est = ImbalancedClassifier(
                est, cc.class_weight, cc.resample, cc.calibrate, random_state=cfg.seed
            )
    steps = [("preprocess", pre)]
    if entry.select and not cfg.task.supervised:
        raise ValueError("in-fold feature selection (select) needs a target")
    if entry.select and prep.times is not None:
        raise ValueError("in-fold feature selection (select) isn't available for survival yet")
    if entry.select:
        discrete = prep.classes is not None and cfg.task is not ProblemType.ORDINAL
        steps.append(
            ("select", TopKSelector(entry.select, discrete or prep.multilabel is not None))
        )
    return Pipeline([*steps, ("model", est)])


def _has_target(prep: Prepared, rows: np.ndarray) -> np.ndarray:
    if not prep.cfg.task.supervised:
        return rows
    if prep.codes is not None:
        return rows[~np.isnan(prep.codes[rows])]
    if prep.multilabel is not None:
        return rows[prep.df[prep.multilabel].iloc[rows].notna().all(axis=1).to_numpy()]
    if prep.event is not None:
        both = prep.df[[prep.target, prep.event]].iloc[rows].notna().all(axis=1)
        return rows[both.to_numpy()]
    if prep.forecast_now is not None:  # a target ahead and a current value to add it to
        both = prep.df[[prep.target, prep.forecast_now]].iloc[rows].notna().all(axis=1)
        return rows[both.to_numpy()]
    return rows[prep.df[prep.target].iloc[rows].notna().to_numpy()]


def _y(prep: Prepared, rows: np.ndarray) -> np.ndarray:
    """Target values: class codes, a rows x labels 0/1 matrix (multi-label), or numbers."""
    if prep.codes is not None:
        return prep.codes[rows].astype(int)
    if prep.multilabel is not None:
        return prep.df[prep.multilabel].iloc[rows].to_numpy(dtype=float).astype(int)
    if prep.event is not None:  # rows x 2: [duration, event]
        return prep.df[[prep.target, prep.event]].iloc[rows].to_numpy(dtype=float)
    return prep.df[prep.target].iloc[rows].to_numpy(dtype=float)


def truth_columns(prep: Prepared) -> list[str]:
    """OOF columns holding the target: `y`, `y_<label>` per multi-label target, or `y` and
    `event` (survival)."""
    if prep.multilabel is not None:
        return [f"y_{t}" for t in prep.multilabel]
    return ["y", "event"] if prep.event is not None else ["y"]


def _truth(prep: Prepared, frame: pd.DataFrame) -> np.ndarray:
    cols = truth_columns(prep)
    return frame[cols[0]].to_numpy() if len(cols) == 1 else frame[cols].to_numpy()


def fit_pipeline(prep: Prepared, entry: ModelEntry, rows: np.ndarray) -> Pipeline:
    """Fit the model's pipeline on these rows (weights, resampling and calibration happen
    inside the model step, on these rows only)."""
    if entry.model == "ensemble":
        return fit_ensemble(prep, entry, rows)
    tuned = None
    if entry.tune:
        tuned, _ = tune(prep, entry, rows)
        entry = entry.model_copy(update={"params": {**entry.params, **tuned}, "tune": False})
    pipe = make_pipeline(prep, entry)
    if not prep.cfg.task.supervised:
        y = None
    else:
        y = prep.train_y[rows] if prep.train_y is not None else _y(prep, rows)
    pipe.fit(prep.df.iloc[rows][prep.features], y)
    if tuned is not None:
        pipe.dstk_tuned_ = tuned  # what the inner search chose, for the run's metadata
    return pipe


def pred_columns(prep: Prepared) -> list[str]:
    """OOF prediction columns: `pred` (regression, binary P(positive)), one per class
    (multiclass) or one per quantile level (`q10`, `q50`, ...)."""
    if not prep.cfg.task.supervised:
        from dstk.unsupervised import output_columns

        return output_columns(prep.cfg.task)
    if prep.levels is not None:
        return [level_column(q) for q in prep.levels]
    if prep.multilabel is not None:
        return [f"p_{t}" for t in prep.multilabel]
    if prep.times is not None:
        return [survival_column(t) for t in prep.times]
    if prep.classes is None or len(prep.classes) == 2:
        return ["pred"]
    return [f"p_{c}" for c in prep.classes]


def predict(
    prep: Prepared, model: Pipeline, X: pd.DataFrame, base: np.ndarray | None = None
) -> np.ndarray:
    """Regression: predictions. Quantile: rows x levels. Classification: rows x classes
    probabilities (all classes, in code order, even if a training fold lacked one)."""
    if prep.multilabel is not None:  # rows x labels P(label = 1)
        return np.asarray(model.predict_proba(X[prep.features]), dtype=float)
    if prep.forecast_now is not None:  # predicted change + the current value
        if base is None:
            base = X[prep.forecast_now].to_numpy(dtype=float)
        return np.asarray(model.predict(X[prep.features]), dtype=float) + base
    if prep.classes is None:
        return np.asarray(model.predict(X[prep.features]), dtype=float)
    proba = np.asarray(model.predict_proba(X[prep.features]), dtype=float)
    full = np.zeros((len(X), len(prep.classes)))
    full[:, np.asarray(model.classes_, dtype=int)] = proba
    return full


def _loss_fn(
    prep: Prepared,
    model: Pipeline,
    y: np.ndarray,
    groups: np.ndarray | None = None,
    base: np.ndarray | None = None,
):
    """X -> the primary metric as a loss (higher = worse), for permutation importance. base:
    forecast tasks' unshuffled current values (shuffling a feature mustn't move the level the
    predicted change is added to)."""
    m = primary_metric(prep.cfg.task, prep.cfg.run.metric, prep.grid)
    sign = -1.0 if m.greater_is_better else 1.0

    def loss(X: pd.DataFrame) -> float:
        out = predict(prep, model, X, base)
        if prep.classes is not None and len(prep.classes) == 2:
            out = out[:, 1]
        return sign * m(y, out, groups)

    return loss


def cross_validate(
    prep: Prepared, entry: ModelEntry, importance: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Out-of-fold predictions for every train row with a target, and (optionally)
    permutation importance per fold and feature."""
    if not prep.cfg.task.supervised:
        from dstk import unsupervised

        return unsupervised.cross_validate(prep, entry)
    d = prep.cfg.dataset
    ex = prep.cfg.explain
    rng = np.random.default_rng(prep.cfg.seed)
    parts, perm, chosen = [], [], []
    for fold in prep.folds:
        tr, va = _has_target(prep, fold.train), _has_target(prep, fold.valid)
        if len(tr) == 0 or len(va) == 0:
            continue
        model = fit_pipeline(prep, entry, tr)
        if (info := detail(model)) is not None:
            chosen.append({"fold": fold.name, **info})
        X_va = prep.df.iloc[va]
        out = predict(prep, model, X_va)
        part = pd.DataFrame({"row_id": X_va[d.row_id].to_numpy(), "fold": fold.name})
        for role in (d.time, d.group):
            if role:
                part[role] = X_va[role].to_numpy()
        if prep.forecast_now is not None:
            part["target_time"] = X_va[TARGET_TIME].to_numpy()
        y_va = _y(prep, va)
        if y_va.ndim == 2:  # multi-label labels, or survival [duration, event]
            for j, col in enumerate(truth_columns(prep)):
                part[col] = y_va[:, j]
        else:
            part["y"] = y_va
        if prep.levels is not None or prep.multilabel is not None or prep.times is not None:
            for i, col in enumerate(pred_columns(prep)):
                part[col] = out[:, i]
        elif prep.classes is None:
            part["pred"] = out
        else:
            labels = np.asarray(prep.classes, dtype=object)
            part["y_label"] = labels[part["y"].to_numpy()]
            if len(prep.classes) == 2:
                part["pred"] = out[:, 1]
            else:
                for i, col in enumerate(pred_columns(prep)):
                    part[col] = out[:, i]
            part["pred_label"] = labels[out.argmax(axis=1)]
        part["_pos"] = va
        parts.append(part)
        if importance:
            g = prep.rank_groups[va] if prep.rank_groups is not None else None
            base = X_va[prep.forecast_now].to_numpy(dtype=float) if prep.forecast_now else None
            loss = _loss_fn(prep, model, _y(prep, va), g, base)
            drops = permutation_drop(loss, X_va[prep.features], prep.features, ex.repeats, rng)
            perm += [{"fold": fold.name, "feature": f, "importance": v} for f, v in drops.items()]
    oof = pd.concat(parts, ignore_index=True)
    oof.attrs["chosen"] = chosen  # tuned params or ensemble weights per fold
    return oof, (pd.DataFrame(perm) if importance else None)


def null_predictions(prep: Prepared) -> pd.DataFrame:
    if prep.null_oof is None:
        prep.null_oof, _ = cross_validate(prep, ModelEntry(model=NULL_MODEL[prep.cfg.task]))
    return prep.null_oof


def _p(prep: Prepared, frame: pd.DataFrame) -> np.ndarray:
    cols = pred_columns(prep)
    return frame[cols[0]].to_numpy() if len(cols) == 1 else frame[cols].to_numpy()


def _rank_groups(prep: Prepared, frame: pd.DataFrame) -> np.ndarray | None:
    return prep.rank_groups[frame["_pos"].to_numpy()] if prep.rank_groups is not None else None


def evaluate(prep: Prepared, oof: pd.DataFrame) -> dict:
    cfg = prep.cfg
    if not cfg.task.supervised:
        from dstk import unsupervised

        return unsupervised.evaluate(prep, oof)
    metrics = metrics_for(cfg.task, prep.grid)
    primary = primary_metric(cfg.task, cfg.run.metric, prep.grid)
    clusters = prep.clusters[oof["_pos"].to_numpy()] if prep.clusters is not None else None
    y, p = _truth(prep, oof), _p(prep, oof)
    groups = _rank_groups(prep, oof)
    kw = {"samples": cfg.run.bootstrap, "seed": cfg.seed, "groups": groups}
    pooled = score(y, p, metrics, clusters, alpha=cfg.run.alpha, **kw)
    by_fold = {
        name: {m.name: m(_truth(prep, g), _p(prep, g), _rank_groups(prep, g)) for m in metrics}
        for name, g in oof.groupby("fold", sort=False)
    }
    keys = ["_pos", "fold"]  # backtest folds can share rows, so match on both
    null_oof = null_predictions(prep)[[*keys, *pred_columns(prep)]]
    null = _p(prep, oof[keys].merge(null_oof, on=keys, how="left"))
    skill = skill_vs_null(y, p, null, primary, clusters, **kw)
    out = {
        "primary": primary.name,
        "scores": {k: vars(v) for k, v in pooled.items()},
        "by_fold": by_fold,
        "skill": vars(skill),
        "n_rows": len(oof),
        "bootstrap": {
            "samples": cfg.run.bootstrap,
            "alpha": cfg.run.alpha,
            "clusters": cfg.dataset.time or cfg.dataset.group,
        },
    }
    if prep.classes is not None:
        out["classes"] = prep.classes
        out["class_counts"] = {str(c): int((y == i).sum()) for i, c in enumerate(prep.classes)}
        out["reliability"] = reliability(y, p)
    if prep.multilabel is not None:
        out["labels"] = prep.multilabel
        out["per_label"] = per_label(y, p, prep.multilabel)
        out["reliability"] = reliability(y.ravel(), p.ravel())  # every row-label pair
    if prep.times is not None:
        out["survival"] = {
            "times": list(prep.times),
            "columns": pred_columns(prep),
            "brier_by_time": brier_by_time(y, p, prep.times),
            "calibration": survival_calibration(y, p, prep.times),
        }
    if prep.levels is not None:
        out["quantile"] = quantile_summary(prep.levels, y, p, clusters, cfg.run.alpha, kw)
    return out


def quantile_summary(levels, y, p, clusters, alpha: float, kw: dict) -> dict:
    """Interval coverage (with its bootstrap interval) and per-level calibration."""
    cov = score(y, p, [COVERAGE.bind(levels)], clusters, alpha=alpha, **kw)["coverage"]
    return {
        "levels": list(levels),
        "columns": [level_column(q) for q in levels],
        "nominal": nominal_coverage(levels),
        "coverage": vars(cov),
        "calibration": quantile_calibration(y, p, levels),
        "pinball_by_level": pinball_by_level(y, p, levels),
    }


def fit_final(prep: Prepared, entry: ModelEntry) -> dict:
    """The pipeline refitted on every train row with a target, plus what scoring needs."""
    rows = _has_target(prep, np.flatnonzero(prep.labels.to_numpy() == TRAIN))
    pipe = fit_pipeline(prep, entry, rows)
    return {
        "pipeline": pipe,
        "features": prep.features,
        "classes": prep.classes,  # a classifier predicts codes 0..K-1 into this list
        "levels": list(prep.levels) if prep.levels is not None else None,
        "labels": prep.multilabel,  # multi-label: the target columns, in output order
        "times": list(prep.times) if prep.times is not None else None,  # survival
        "forecast_now": prep.forecast_now,  # forecast: predictions are a change from this
        "task": prep.cfg.task.value,
        "target": prep.target,
        "model": entry.model,
        "label": entry.label,
        "dstk_version": __version__,
    }


def shap_enabled(cfg: Config) -> bool:
    mode = cfg.explain.shap
    if mode == "off":
        return False
    installed = importlib.util.find_spec("shap") is not None
    if mode == "on" and not installed:
        require("shap", extra="explain")
    return installed


def explain_run(
    prep: Prepared, bundle: dict | None, perm: pd.DataFrame | None, use_shap: bool
) -> dict:
    """Permutation summary and SHAP values for a run, as frames to save."""
    out: dict = {"meta": {"permutation": perm is not None, "shap": None}}
    if perm is not None:
        out["permutation_by_fold"] = perm
        out["permutation"] = summarise_permutation(perm)
    if use_shap and bundle is not None:
        ex = prep.cfg.explain
        rng = np.random.default_rng(prep.cfg.seed)
        rows = _has_target(prep, np.flatnonzero(prep.labels.to_numpy() == TRAIN))
        explained = np.sort(rng.choice(rows, min(ex.shap_rows, len(rows)), replace=False))
        background = rng.choice(rows, min(ex.background_rows, len(rows)), replace=False)
        X = prep.df.iloc[explained][prep.features]
        try:
            res = shap_values(
                bundle["pipeline"],
                X,
                prep.df.iloc[explained][prep.cfg.dataset.row_id].to_numpy(),
                prep.df.iloc[background][prep.features],
                prep.features,
                prep.multilabel or prep.classes,
                prep.cfg.seed,
                multilabel=prep.multilabel is not None,
                budget=None if ex.shap == "on" else ex.shap_budget,
                output=_shap_output(prep),
                output_name=(
                    level_column(prep.levels[middle_level(prep.levels)]) if prep.levels else None
                ),
                units=(
                    SURVIVAL_SHAP_UNITS
                    if prep.times is not None
                    else FORECAST_SHAP_UNITS
                    if prep.forecast_now
                    else None
                ),
            )
        except ShapSkipped as why:
            out["meta"]["shap_skipped"] = f"{why}. Permutation importance is shown instead."
            return out
        out["shap_values"], out["shap_data"] = res.values, res.data
        out["shap_importance"] = shap_importance(res.values)
        out["meta"]["shap"] = {
            "method": res.method,
            "units": res.units,
            "base": res.base,
            "rows": len(explained),
            "background": len(background),
        }
    return out


FORECAST_SHAP_UNITS = "predicted change from the current value (target units)"
SURVIVAL_SHAP_UNITS = "risk (1 minus the mean predicted survival over the time grid)"


def survival_risk(s: np.ndarray) -> np.ndarray:
    """One risk number per row from its survival curve: 1 - mean S(t) over the grid."""
    return 1 - np.asarray(s, dtype=float).mean(axis=1)


def _shap_output(prep: Prepared):
    """What SHAP explains when a model has several outputs per row."""
    if prep.levels is not None:
        return middle_level(prep.levels)
    if prep.times is not None:
        return survival_risk
    return None


@dataclass
class RunResult:
    run_id: str
    path: object
    label: str
    metrics: dict
    meta: dict
    oof: pd.DataFrame


def run_one(
    prep: Prepared, entry: ModelEntry, store: RunStore, check_of: str | None = None
) -> RunResult:
    cfg = prep.cfg
    model_def = get_model(entry.model)
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    explaining = not check_of
    oof, perm = cross_validate(prep, entry, importance=explaining and cfg.explain.permutation)
    metrics = evaluate(prep, oof)
    supervised = cfg.task.supervised
    use_shap = explaining and supervised and shap_enabled(cfg) and entry.model != "ensemble"
    bundle = None
    if not check_of and (cfg.run.save_model or use_shap or not supervised):
        bundle = fit_final(prep, entry)
    if explaining and not supervised:  # a map of the rows from the final model
        from dstk import unsupervised

        explanations = unsupervised.explain(prep, bundle)
    else:
        explanations = explain_run(prep, bundle, perm, use_shap) if explaining else {}
    kind = "check" if check_of else "trial"
    run_id, path = store.new_dir(entry.label, check_of)
    trials = store.n_trials() + (0 if check_of else 1)
    meta = {
        "run_id": run_id,
        "kind": kind,
        "check_of": check_of,
        "project": cfg.project.name,
        "task": cfg.task.value,
        "model": entry.model,
        "label": entry.label,
        "family": model_def.family,
        "params": {**model_def.defaults_for(cfg.task), **entry.params},
        "preprocess_override": entry.preprocess,
        "classification": (
            entry_classification(cfg, entry).model_dump() if prep.classes is not None else None
        ),
        "features": prep.features,
        "n_features": len(prep.features),
        "n_train_rows": int((prep.labels == TRAIN).sum()),
        "validation": resolve_method(cfg),
        "n_folds": len(prep.folds),
        "seed": cfg.seed,
        "config_hash": config_hash(cfg),
        "data_hash": prep.data_hash,
        "dstk_version": __version__,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "seconds": round(time.perf_counter() - t0, 2),
        "trials_at_run": trials,
        "chosen_by_fold": oof.attrs.get("chosen") or None,
        "chosen_final": detail(bundle["pipeline"]) if bundle else None,
        "members": entry.members,
        "ensemble_method": entry.method if entry.model == "ensemble" else None,
    }
    folds = describe_folds(prep.df, cfg, prep.folds).to_dict(orient="records")
    meta["explain"] = explanations.get("meta")
    saved = bundle if cfg.run.save_model else None
    store.save(path, cfg, meta, metrics, oof.drop(columns="_pos"), folds, saved)
    store.save_explanations(path, explanations)
    if not check_of:
        store.record_trial(run_id, meta, metrics)
    return RunResult(run_id, path, entry.label, metrics, meta, oof)


def run_models(
    cfg: Config, models: list[str] | None = None, df: pd.DataFrame | None = None
) -> list[RunResult]:
    """Run the named models (default: config `models`, else the task's defaults)."""
    entries = select_models(cfg, models)
    prep = prepare(cfg, df)
    store = RunStore.for_config(cfg)
    return [run_one(prep, e, store) for e in entries]


def select_models(cfg: Config, names: list[str] | None = None) -> list[ModelEntry]:
    configured = cfg.models or [ModelEntry(model=m) for m in default_models(cfg.task)]
    if names:
        by_label = {e.label: e for e in configured}
        entries = [by_label.get(n) or ModelEntry(model=n) for n in names]
    else:
        entries = configured
    for e in entries:  # fail before any fitting
        m = get_model(e.model)
        if cfg.task not in m.tasks:
            raise ValueError(f"model {e.model!r} doesn't support {cfg.task.value} tasks")
        if e.model == "ensemble":
            member_entries(cfg, e)
        if e.tune:
            grid_for(e.model, e.tune)
    return entries


def reproduce(cfg: Config, run_id: str, df: pd.DataFrame | None = None) -> dict:
    """Rerun a saved run from its own config and compare. Not a trial."""
    store = RunStore.for_config(cfg)
    saved_cfg = Config.model_validate(store.config(run_id))
    saved_cfg.base_dir = cfg.base_dir
    meta = store.meta(run_id)
    entry = next(
        (e for e in saved_cfg.models or [] if e.label == meta["label"]),
        ModelEntry(model=meta["model"], name=meta["label"]),
    )
    prep = prepare(saved_cfg, df)
    result = run_one(prep, entry, store, check_of=run_id)
    cols = pred_columns(prep)
    old = store.oof(run_id).set_index(["row_id", "fold"])[cols]
    new = result.oof.set_index(["row_id", "fold"])[cols].reindex(old.index)
    diff = float(np.nanmax(np.abs(old.to_numpy() - new.to_numpy()))) if len(old) else 0.0
    primary = result.metrics["primary"]
    was = store.metrics(run_id)["scores"][primary]["value"]
    now = result.metrics["scores"][primary]["value"]
    verdict = {
        "run": run_id,
        "check": result.run_id,
        "data_same": prep.data_hash == meta["data_hash"],
        "max_abs_pred_diff": diff,
        "metric": primary,
        "was": was,
        "now": now,
        "matches": diff <= 1e-8 and prep.data_hash == meta["data_hash"],
    }
    (result.path / REPRODUCTION).write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    return verdict


def luck_summary(cfg: Config, skill: Skill) -> dict:
    """Hurdle numbers for one result, at the store's current trial count."""
    n = max(RunStore.for_config(cfg).n_trials(), 1)
    metric = primary_metric(cfg.task, cfg.run.metric)
    return {
        "n_trials": n,
        "hurdle_z": hurdle_z(n),
        "hurdle_value": luck_hurdle(skill, metric, n),
    }
