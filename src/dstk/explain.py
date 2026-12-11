"""Explanations saved with every run: permutation importance and SHAP values.

Permutation importance (no extra library): in each fold, shuffle one original feature in the
validation rows and measure how much the primary metric gets worse. Positive = the model
relies on the feature; about 0 = it doesn't; negative = shuffling helped (noise). Averaged over
repeats, then over folds, with the spread across folds.

SHAP values (the `explain` extra): how much each feature moved one row's prediction away from
the average prediction, for a sample of training rows, on the model refitted on all training
rows. Units are the prediction's: target units for regression, probability for classification
(per class for multiclass). Tree regressors use exact tree SHAP; every other model uses SHAP's
model-agnostic permutation method on the prediction itself, so units match across models.
Random forest and extra trees classifiers use exact tree SHAP in probability units, checked to
add up to the predicted probabilities.
Values of derived columns (one-hot levels, missing-value flags, target-encoded classes) are
added up to the original feature.
"""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from dstk.models.multilabel import PerLabel
from dstk.models.ordinal import CumulativeOrdinal
from dstk.models.quantile import explained_model


class ShapSkipped(Exception):  # noqa: N818 - a reason, not an error
    """SHAP would be too slow for this model; the message says why."""


# Exact tree SHAP in probability units works for scikit-learn's forests. Boosting classifiers
# can't give it (they explain log-odds), and multiclass CatBoost crashes SHAP's native code,
# so they use the generic method.
TREE_CLASSIFIERS = {"RandomForestClassifier", "ExtraTreesClassifier"}
TREE_REGRESSORS = {
    "RandomForestRegressor",
    "ExtraTreesRegressor",
    "HistGradientBoostingRegressor",
    "LGBMRegressor",
    "XGBRegressor",
    "CatBoostRegressor",
}


# --- permutation importance -------------------------------------------------------------------
def permutation_drop(
    score_fn, X: pd.DataFrame, features: list[str], repeats: int, rng: np.random.Generator
) -> dict[str, float]:
    """For each feature: mean over repeats of (score with the feature shuffled - score), where
    score_fn(X) returns a loss-like number (higher = worse)."""
    base = score_fn(X)
    out = {}
    for f in features:
        drops = []
        for _ in range(repeats):
            Xp = X.copy()
            Xp[f] = rng.permutation(Xp[f].to_numpy())
            drops.append(score_fn(Xp) - base)
        out[f] = float(np.mean(drops))
    return out


def summarise_permutation(by_fold: pd.DataFrame) -> pd.DataFrame:
    """feature, importance (mean over folds), importance_std, folds_positive; biggest first."""
    g = by_fold.groupby("feature")["importance"]
    out = pd.DataFrame(
        {
            "importance": g.mean(),
            "importance_std": g.std(ddof=1).fillna(0.0),
            "folds_positive": g.apply(lambda s: float((s > 0).mean())),
        }
    )
    return out.sort_values("importance", ascending=False).reset_index()


# --- SHAP ------------------------------------------------------------------------------
def feature_origin(ct: ColumnTransformer, features: list[str]) -> dict[str, str]:
    """Map each transformed column name to the original feature it came from."""
    out: dict[str, str] = {}
    for _name, trans, cols in ct.transformers_:
        if trans == "drop" or not len(cols):
            continue
        cols = list(cols)
        names = list(trans.get_feature_names_out(cols)) if trans != "passthrough" else cols
        for n in names:
            if n in cols:
                out[n] = n
                continue
            if n.endswith("_missing") and n[: -len("_missing")] in cols:
                out[n] = n[: -len("_missing")]
                continue
            matches = [c for c in cols if n.startswith(f"{c}_") or n == c]
            out[n] = max(matches, key=len) if matches else (cols[0] if len(cols) == 1 else n)
    return out


@dataclass
class ShapResult:
    values: pd.DataFrame  # row_id, [class,] one column per original feature
    data: pd.DataFrame  # row_id, original feature values of the explained rows
    base: dict[str, float]  # expected prediction, per class for classification
    method: str  # "tree" or "permutation"
    units: str


def _split_pipeline(pipe: Pipeline):
    """(transform-only pipeline, final estimator)."""
    return pipe[:-1], pipe.steps[-1][1]


def shap_values(
    pipe: Pipeline,
    X: pd.DataFrame,
    row_ids: np.ndarray,
    background: pd.DataFrame,
    features: list[str],
    classes: list | None,
    seed: int = 0,
    multilabel: bool = False,
    budget: float | None = None,
    output=None,
    output_name: str | None = None,
    units: str | None = None,
) -> ShapResult:
    """SHAP values for rows X (original features), aggregated to original features.

    output: for a model with several outputs per row, what to explain: a column index
    (quantile levels; output_name names it, e.g. q50) or a function of the prediction matrix
    (survival risk); units overrides the units text."""
    import shap  # the `explain` extra; callers check it is installed

    front, est = _split_pipeline(pipe)
    shift, units_reg = 0.0, "target units"
    if output_name:
        units_reg = f"target units ({output_name} prediction)"
    if units:
        units_reg = units
    if output is not None and not callable(output):
        single = explained_model(est, output)
        if single is not None:  # explain the one model behind that level (fast, exact)
            est, shift = single
            output = None
    Z = front.transform(X)
    Zbg = front.transform(background)
    cols = list(Z.columns)
    ct = pipe.named_steps["preprocess"]
    origin = feature_origin(ct, features)

    name = type(est).__name__
    if classes is None and name in TREE_REGRESSORS:
        try:
            explainer = shap.TreeExplainer(est)
            vals = np.asarray(explainer.shap_values(Z, check_additivity=False))
            base = {"prediction": float(np.ravel(explainer.expected_value)[0]) + shift}
            return _package(
                vals[:, :, None],
                [None],
                base,
                cols,
                origin,
                X,
                row_ids,
                features,
                "tree",
                units_reg,
            )
        except Exception:  # unsupported model or version: fall back to the generic method
            pass
    if classes is not None and not multilabel and name in TREE_CLASSIFIERS:
        tree = _tree_probability(shap, est, Z, Zbg, classes)
        if tree is not None:
            vals, out_classes, base, units = tree
            return _package(
                vals, out_classes, base, cols, origin, X, row_ids, features, "tree", units
            )

    if classes is not None and isinstance(est, PerLabel | CumulativeOrdinal):
        wrapped = _wrapped_tree(shap, est, Z, Zbg, classes, multilabel)
        if wrapped is not None:
            vals, out_classes, base, units = wrapped
            return _package(
                vals, out_classes, base, cols, origin, X, row_ids, features, "tree", units
            )

    def f(arr):
        frame = pd.DataFrame(arr, columns=cols)
        if classes is None:
            pred = np.asarray(est.predict(frame), dtype=float)
            if callable(output):
                return output(pred)
            return pred[:, output] if output is not None else pred
        proba = np.asarray(est.predict_proba(frame), dtype=float)
        return proba[:, 1] if len(classes) == 2 and not multilabel else proba

    max_evals = max(500, 2 * len(cols) + 1)
    if budget is not None:
        _check_budget(f, Zbg, len(Z) * max_evals * len(Zbg), budget)
    masker = shap.maskers.Independent(Zbg.to_numpy(dtype=float), max_samples=len(Zbg))
    explainer = shap.PermutationExplainer(f, masker, seed=seed)
    exp = explainer(Z.to_numpy(dtype=float), max_evals=max_evals, silent=True)
    vals = np.asarray(exp.values)
    base_vals = np.asarray(exp.base_values)
    if vals.ndim == 2:  # one output: regression, or binary P(positive)
        vals = vals[:, :, None]
        base_vals = base_vals.reshape(-1, 1)
    if classes is None:
        out_classes, units = [None], units_reg
    elif multilabel:
        out_classes, units = list(classes), "probability of each label"
    elif len(classes) == 2:
        out_classes, units = [classes[1]], f"probability of {classes[1]}"
    else:
        out_classes, units = list(classes), "probability of each class"
    base = {
        str(c) if c is not None else "prediction": float(base_vals[:, i].mean()) + shift
        for i, c in enumerate(out_classes)
    }
    return _package(
        vals, out_classes, base, cols, origin, X, row_ids, features, "permutation", units
    )


def _tree_probability(shap, est, Z, Zbg, classes):
    """Exact tree SHAP in probability units (interventional, against the background rows).
    Returns None unless the values add up to the model's probabilities."""
    try:
        explainer = shap.TreeExplainer(
            est, data=Zbg, model_output="probability", feature_perturbation="interventional"
        )
        vals = np.asarray(explainer.shap_values(Z, check_additivity=False))
        base = np.ravel(explainer.expected_value)
    except Exception:
        return None
    proba = np.asarray(est.predict_proba(Z), dtype=float)
    if vals.ndim == 2:  # one output: P(positive)
        vals, base, proba = vals[:, :, None], base[-1:], proba[:, -1:]
    elif len(classes) == 2:  # both classes given: keep the positive one
        vals, base, proba = vals[:, :, 1:], base[1:], proba[:, 1:]
    if not np.allclose(vals.sum(axis=1) + base, proba, atol=0.01):  # float32 trees
        return None
    if len(classes) == 2:
        return (
            vals,
            [classes[1]],
            {str(classes[1]): float(base[0])},
            (f"probability of {classes[1]}"),
        )
    out_base = {str(c): float(b) for c, b in zip(classes, base, strict=True)}
    return vals, list(classes), out_base, "probability of each class"


PROBE_ROWS = 2000


def _check_budget(f, Zbg: pd.DataFrame, predictions: int, budget: float) -> None:
    """Raise ShapSkipped when the generic method's predictions would take longer than budget
    seconds, timed on PROBE_ROWS rows (the permutation explainer predicts about rows x
    evaluations x background rows)."""
    probe = np.resize(Zbg.to_numpy(dtype=float), (PROBE_ROWS, Zbg.shape[1]))
    start = time.perf_counter()
    f(probe)
    seconds = (time.perf_counter() - start) / PROBE_ROWS * predictions
    if seconds > budget:
        raise ShapSkipped(
            f"generic SHAP for this model would take about {seconds / 60:.1f} minutes "
            f"({predictions:,} predictions), over explain.shap_budget ({budget:g}s); set "
            "explain.shap: on to run it anyway"
        )


def _wrapped_tree(shap, est, Z, Zbg, classes, multilabel):
    """Exact tree SHAP for one-model-per-label (multi-label) or per-threshold (ordinal) forests:
    each inner forest explained in probability units, then combined the way the wrapper
    combines its probabilities (ordinal: P(class j) = P(> j-1) - P(> j)). None when the inner
    models aren't scikit-learn forests. Raises ShapSkipped when the combination doesn't add up
    (an ordinal forest whose threshold probabilities needed repair), since the generic method
    would take minutes."""
    inner = [m for m in est.models_ if not isinstance(m, float)]
    if not inner or any(type(m).__name__ not in TREE_CLASSIFIERS for m in inner):
        return None
    parts, bases = [], []
    for m in est.models_:
        if isinstance(m, float):  # a label constant in training
            parts.append(np.zeros((len(Z), Z.shape[1])))
            bases.append(m)
            continue
        tree = _tree_probability(shap, m, Z, Zbg, [0, 1])
        if tree is None:
            raise ShapSkipped("tree SHAP did not add up for an inner forest")
        parts.append(tree[0][:, :, 0])
        bases.append(next(iter(tree[2].values())))
    exceed, b = np.stack(parts, axis=2), np.asarray(bases)
    if multilabel:
        vals, base, names = exceed, b, list(classes)
        units = "probability of each label"
    else:
        zero = np.zeros((*exceed.shape[:2], 1))
        vals = np.concatenate([zero, exceed], axis=2) - np.concatenate([exceed, zero], axis=2)
        base = np.r_[1.0, b] - np.r_[b, 0.0]
        names = [classes[int(c)] for c in est.classes_]
        units = "probability of each class"
    if not np.allclose(vals.sum(axis=1) + base, est.predict_proba(Z), atol=0.01):
        raise ShapSkipped(
            "the forest's threshold probabilities needed repair for some rows, so exact tree "
            "SHAP doesn't add up, and the generic method would take minutes"
        )
    return vals, names, {str(c): float(v) for c, v in zip(names, base, strict=True)}, units


def _package(vals, out_classes, base, cols, origin, X, row_ids, features, method, units):
    """(rows x transformed cols x outputs) -> long table by original feature."""
    frames = []
    for k, cls in enumerate(out_classes):
        t = pd.DataFrame(vals[:, :, k], columns=cols)
        agg = t.T.groupby(lambda c: origin.get(c, c)).sum().T
        agg = agg.reindex(columns=[f for f in features if f in agg.columns])
        agg.insert(0, "row_id", row_ids)
        if cls is not None and len(out_classes) > 1:
            agg.insert(1, "class", str(cls))
        frames.append(agg)
    values = pd.concat(frames, ignore_index=True)
    data = X[features].copy()
    data.insert(0, "row_id", row_ids)
    return ShapResult(values, data.reset_index(drop=True), base, method, units)


def shap_importance(values: pd.DataFrame) -> pd.DataFrame:
    """Mean |SHAP| per feature (averaged over classes for multiclass), biggest first."""
    feats = [c for c in values.columns if c not in ("row_id", "class")]
    imp = values[feats].abs().mean()
    return (
        imp.rename("mean_abs_shap")
        .sort_values(ascending=False)
        .rename_axis("feature")
        .reset_index()
    )
