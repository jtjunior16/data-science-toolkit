"""Tuning and ensembles. Both need out-of-sample predictions inside the rows being fitted, so
both use inner folds of those rows (`dstk.splits.inner_splits`): time-aware when the outer
validation is, and never touching the outer validation rows.

Tuning (`tune: true` or `tune: {param: [values]}`): every combination of the grid is scored
on the inner folds; the best (lowest loss in the primary metric) is refitted on all the rows.
In cross-validation this happens inside each outer fold (nested), so a tuned run's score is an
honest estimate of "tune, then fit" and counts as one trial.

Ensembles (`model: ensemble, members: [...]`):
- method: mean: the members' predictions (regression), quantiles (quantile) or probabilities
  (classification), averaged with equal weights. An average of sorted quantiles stays sorted.
- method: stack: weights learned from the members' inner out-of-fold predictions, constrained
  to be non-negative and sum to 1 (a convex blend: conservative, and no member can be used
  "negatively"), minimising the primary metric's loss.
"""

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from dstk.config import ModelEntry
from dstk.metrics import primary_metric
from dstk.models import get_model, grid_for
from dstk.splits import Fold, inner_splits


def inner_folds(prep, rows: np.ndarray) -> list[Fold]:
    folds = inner_splits(prep.df, prep.cfg, Fold("fit", rows, np.array([], dtype=int)), prep.labels)
    if not folds:
        raise ValueError(
            "no inner folds inside the training rows: too few rows or periods "
            "for tuning or stacking (see validation.inner_splits)"
        )
    return folds


def _loss(prep, y: np.ndarray, out: np.ndarray, groups: np.ndarray | None = None) -> float:
    """The primary metric as a loss (lower = better) for predictions from run.predict."""
    m = primary_metric(prep.cfg.task, prep.cfg.run.metric, prep.levels)
    if prep.classes is not None and len(prep.classes) == 2:
        out = out[:, 1]
    value = m(y, out, groups)
    return -value if m.greater_is_better else value


def _inner_outputs(prep, entry: ModelEntry, rows: np.ndarray, folds: list[Fold]):
    """(y, predictions, ranking groups or None) over all inner validation rows."""
    from dstk import run as R

    ys, outs, gs = [], [], []
    for f in folds:
        tr, va = R._has_target(prep, f.train), R._has_target(prep, f.valid)
        if not len(tr) or not len(va):
            continue
        model = R.fit_pipeline(prep, entry, tr)
        ys.append(R._y(prep, va))
        outs.append(R.predict(prep, model, prep.df.iloc[va]))
        if prep.rank_groups is not None:
            gs.append(prep.rank_groups[va])
    return np.concatenate(ys), np.concatenate(outs), (np.concatenate(gs) if gs else None)


# --- tuning ------------------------------------------------------------------------------------
def tune(prep, entry: ModelEntry, rows: np.ndarray) -> tuple[dict, list[dict]]:
    """Best params for the entry on inner folds of `rows`, and every candidate's loss."""
    grid = grid_for(entry.model, entry.tune)
    keys = list(grid)
    folds = inner_folds(prep, rows)
    results = []
    for values in itertools.product(*(grid[k] for k in keys)):
        params = dict(zip(keys, values, strict=True))
        cand = entry.model_copy(update={"params": {**entry.params, **params}, "tune": False})
        y, out, g = _inner_outputs(prep, cand, rows, folds)
        results.append({"params": params, "loss": _loss(prep, y, out, g)})
    best = min(results, key=lambda r: r["loss"])  # first wins a tie: grid order
    return best["params"], results


# --- ensembles ---------------------------------------------------------------------------------
class FittedEnsemble:
    """Member pipelines and their weights. Takes raw feature frames, like a pipeline."""

    def __init__(
        self,
        members: dict,
        weights: dict[str, float],
        n_classes: int | None,
        multilabel: bool = False,
    ):
        self.members = members
        self.weights = weights
        self.n_classes = n_classes
        self.multilabel = multilabel
        if n_classes is not None:
            self.classes_ = np.arange(n_classes)

    def _proba(self, model, X) -> np.ndarray:
        p = np.asarray(model.predict_proba(X), dtype=float)
        full = np.zeros((len(X), self.n_classes))
        full[:, np.asarray(model.classes_, dtype=int)] = p
        return full

    def predict_proba(self, X):
        if self.multilabel:  # rows x labels P(label = 1), averaged
            return sum(
                w * np.asarray(self.members[k].predict_proba(X), dtype=float)
                for k, w in self.weights.items()
            )
        return sum(w * self._proba(self.members[k], X) for k, w in self.weights.items())

    def predict(self, X):
        if self.multilabel:
            return (self.predict_proba(X) >= 0.5).astype(int)
        if self.n_classes is not None:
            return self.predict_proba(X).argmax(axis=1)
        return sum(
            w * np.asarray(self.members[k].predict(X), dtype=float) for k, w in self.weights.items()
        )


def member_entries(cfg, entry: ModelEntry) -> list[ModelEntry]:
    """The ensemble's members: configured entries by label, else registered models."""
    configured = {e.label: e for e in cfg.models or []}
    out = []
    for name in entry.members or []:
        member = configured.get(name) or ModelEntry(model=name)
        if member.model == "ensemble":
            raise ValueError(f"ensemble {entry.label!r}: member {name!r} is itself an ensemble")
        model = get_model(member.model)  # KeyError for an unknown name
        if cfg.task not in model.tasks:
            raise ValueError(f"ensemble member {name!r} doesn't support {cfg.task.value}")
        out.append(member)
    return out


def stack_weights(
    prep, y: np.ndarray, outputs: dict[str, np.ndarray], groups: np.ndarray | None = None
) -> dict[str, float]:
    """Convex weights (>= 0, sum 1) minimising the primary metric's loss on `outputs`."""
    names = list(outputs)
    arrays = [outputs[n] for n in names]

    def loss(w):
        return _loss(prep, y, sum(wi * a for wi, a in zip(w, arrays, strict=True)), groups)

    k = len(names)
    start = np.full(k, 1 / k)
    res = minimize(
        loss,
        start,
        method="SLSQP",
        bounds=[(0, 1)] * k,
        constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
    )
    w = np.clip(res.x if res.success else start, 0, None)
    w = w / w.sum()
    return {n: float(v) for n, v in zip(names, w, strict=True)}


def fit_ensemble(prep, entry: ModelEntry, rows: np.ndarray) -> FittedEnsemble:
    from dstk import run as R

    members = member_entries(prep.cfg, entry)
    if entry.method == "stack":
        folds = inner_folds(prep, rows)
        outputs, y, g = {}, None, None
        for m in members:
            y, outputs[m.label], g = _inner_outputs(prep, m, rows, folds)
        weights = stack_weights(prep, y, outputs, g)
    else:
        weights = {m.label: 1 / len(members) for m in members}
    fitted = {m.label: R.fit_pipeline(prep, m, rows) for m in members}
    n_classes = len(prep.classes) if prep.classes is not None else None
    return FittedEnsemble(fitted, weights, n_classes, prep.multilabel is not None)


def detail(model) -> dict | None:
    """What a fitted model chose: tuned params or ensemble weights (for the run's metadata)."""
    if isinstance(model, FittedEnsemble):
        return {"weights": model.weights}
    params = getattr(model, "dstk_tuned_", None)
    return {"params": params} if params is not None else None


def details_table(details: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(details)
