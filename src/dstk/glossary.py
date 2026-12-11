"""Plain-language definitions of every metric, column and term the toolkit shows.

One source for the dashboard's hover text, its Glossary page and the CLI. Each term has:
- label: how it is shown (column header, tile title, axis title),
- short: one or two sentences, the hover text,
- read: how to read it (what's good, typical ranges), where useful,
- group: metric, run, validation, integrity, chart.

Metric definitions come from `dstk.metrics` (each Metric carries its own), so a new metric is
defined in one place. Interval columns (`<metric>_low`, `<metric>_high`) are derived.
A test checks that every term the dashboard shows is defined here.
"""

import re
from dataclasses import dataclass

from dstk.metrics import METRICS


@dataclass(frozen=True)
class Term:
    label: str
    short: str
    read: str = ""
    group: str = "run"


_RUN = {
    "run": Term("Run", "The saved name of one model run: a folder under the runs directory."),
    "kind": Term(
        "Kind",
        "trial = a scored run, counted toward the luck hurdle; check = a reproduction check "
        "of an earlier run (not counted).",
    ),
    "model": Term("Model", "The model's name in the config (its `name`, else the model)."),
    "family": Term(
        "Family",
        "The kind of model: baseline, linear, trees, boosting, neighbors, svm or neural net.",
    ),
    "task": Term("Task", "The problem type: regression, binary, multiclass, and so on."),
    "metric": Term("Primary metric", "The metric that ranks runs and measures skill."),
    "null": Term(
        "Null model",
        "The primary metric of the task's null model on the same rows: the training mean "
        "(regression) or the training class shares (classification).",
        "Every real model should beat this by a clear margin.",
    ),
    "improvement": Term(
        "Improvement",
        "How much better than the null model the run is, in the primary metric's units "
        "(positive = better).",
    ),
    "skill_z": Term(
        "Skill z",
        "Improvement over the null model divided by its bootstrap standard error.",
        "Above about 2 a run is better than the null on these rows; the luck hurdle asks for "
        "more once many runs have been tried.",
    ),
    "p_beats_luck": Term(
        "P(beats luck)",
        "Probability the run's true skill is above the best result that luck alone would "
        "give after all the trials so far.",
        "0.95 or more clears the hurdle.",
    ),
    "beats_luck": Term(
        "Beats luck",
        "Yes when skill z clears the luck hurdle for the current number of trials.",
    ),
    "trials_at_run": Term(
        "Trials at run", "How many scored runs existed when this run finished, itself included."
    ),
    "n_folds": Term("Folds", "Number of cross-validation folds the run was scored on."),
    "seconds": Term("Seconds", "Wall-clock time for cross-validation and the final fit."),
    "run_at": Term("Run at", "When the run finished (UTC)."),
    "n_features": Term("Features", "Number of feature columns the model saw."),
    "validation": Term(
        "Validation",
        "How rows were split into folds: random, stratified, group, walk_forward or backtest.",
    ),
    "seed": Term("Seed", "Random seed for splits, models and the bootstrap."),
    "config_hash": Term("Config hash", "Short fingerprint of the full config the run used."),
    "data_hash": Term(
        "Data hash", "Short fingerprint of the data the run loaded; changes if the data does."
    ),
}

_VALIDATION = {
    "fold": Term(
        "Fold",
        "One cross-validation split: train on some rows, score the rest.",
        group="validation",
    ),
    "n_train": Term("Train rows", "Rows the fold's model was fitted on.", group="validation"),
    "n_valid": Term("Validation rows", "Rows the fold's model was scored on.", group="validation"),
    "train_start": Term("Train start", "Earliest training row's time.", group="validation"),
    "train_end": Term("Train end", "Latest training row's time.", group="validation"),
    "valid_start": Term("Validation start", "Earliest validation row's time.", group="validation"),
    "valid_end": Term("Validation end", "Latest validation row's time.", group="validation"),
    "oof": Term(
        "Out-of-fold",
        "A prediction for a row from a model that never saw that row: every score here is "
        "computed on these.",
        group="validation",
    ),
    "interval": Term(
        "95% interval",
        "Bootstrap interval: the range the score would plausibly take on another sample like "
        "this one. Rows on the same date are resampled together.",
        group="validation",
    ),
}

_INTEGRITY = {
    "n_trials": Term(
        "Trials",
        "Every scored run so far, whatever its result. Reproduction checks don't count.",
        "The more ideas tried, the higher the bar a result must clear.",
        group="integrity",
    ),
    "hurdle_z": Term(
        "Luck hurdle (z)",
        "Skill z a run needs: the best z that the number of trials would give by luck alone, "
        "plus a one-sided 95% margin (the deflated Sharpe ratio's rule).",
        group="integrity",
    ),
    "luck_hurdle": Term(
        "Luck hurdle",
        "The primary-metric value a run must beat to clear the luck hurdle, given its own "
        "uncertainty.",
        group="integrity",
    ),
    "test_set": Term(
        "Sealed test set",
        "Rows held out from every choice and scored once. Opening it is recorded; a second "
        "opening is refused.",
        group="integrity",
    ),
    "opened_at": Term("Opened at", "When the sealed test set was opened (UTC).", group="integrity"),
    "check_of": Term("Check of", "The run a reproduction check reran.", group="integrity"),
    "matches": Term(
        "Matches",
        "Yes when the rerun gave the same predictions (within 1e-8) on the same data.",
        group="integrity",
    ),
    "max_abs_pred_diff": Term(
        "Max prediction difference",
        "Largest absolute difference between the original and rerun predictions.",
        group="integrity",
    ),
    "data_same": Term("Same data", "Yes when the data hash is unchanged.", group="integrity"),
    "was": Term("Was", "The original run's primary metric.", group="integrity"),
    "now": Term("Now", "The rerun's primary metric.", group="integrity"),
    "decision": Term(
        "Pre-registered decision",
        "A comparison and its verdict rule written in docs/decisions.md before the runs, so "
        "the result can't shape the rule.",
        group="integrity",
    ),
    "trial": Term("Trial", "Order in which scored runs finished.", group="integrity"),
}

_FEATURES = {
    "feature": Term("Feature", "An input column the model uses.", group="features"),
    "type": Term("Type", "numeric or categorical.", group="features"),
    "missing": Term(
        "Missing", "Share of training rows where the feature is missing.", group="features"
    ),
    "signal": Term(
        "Signal",
        "One feature's association with the target, on its own: Spearman correlation (numeric "
        "target), 2*AUC - 1 (binary; positive = higher values go with the positive class), or "
        "the share of variance explained (multiclass, categorical features; 0 to 1).",
        "Near 0 = no association by itself (it may still help alongside others).",
        group="features",
    ),
    "signal_mean": Term(
        "Signal (fold mean)", "Average signal over the folds' validation rows.", group="features"
    ),
    "signal_std": Term(
        "Signal spread", "Standard deviation of the signal across folds.", group="features"
    ),
    "sign_consistency": Term(
        "Sign consistency",
        "Share of folds where the signal has the same sign as on all training rows.",
        "1 = the direction never flips; around 0.5 = it is a coin toss.",
        group="features",
    ),
    "t_stat": Term(
        "t-stat", "Fold mean of the signal divided by its standard error.", group="features"
    ),
    "cluster": Term(
        "Cluster",
        "Numeric features with |Spearman| of at least 0.8 share a cluster number; blank = none.",
        "Features in one cluster carry much the same information.",
        group="features",
    ),
    "vif": Term(
        "VIF",
        "Variance inflation factor: 1 / (1 - R²) of the feature regressed on all the others.",
        "Above about 10 the feature is mostly explained by the others.",
        group="features",
    ),
    "period": Term(
        "Period", "A year, quarter or month of the data's time column.", group="features"
    ),
    "feature_a": Term("Feature A", "First feature of a pair.", group="features"),
    "feature_b": Term("Feature B", "Second feature of a pair.", group="features"),
    "correlation": Term(
        "Correlation", "Spearman rank correlation between the two features.", group="features"
    ),
    "importance": Term(
        "Permutation importance",
        "How much worse the primary metric gets, out of fold, when one feature's values are "
        "shuffled (averaged over repeats and folds).",
        "Positive = the model relies on it; about 0 = it doesn't; negative = noise.",
        group="features",
    ),
    "importance_std": Term(
        "Importance spread",
        "Standard deviation of permutation importance across folds.",
        group="features",
    ),
    "folds_positive": Term(
        "Folds positive", "Share of folds where shuffling the feature hurt.", group="features"
    ),
    "mean_abs_shap": Term(
        "Mean |SHAP|",
        "Average size of a feature's SHAP value: how far it typically moves a prediction.",
        group="features",
    ),
    "shap_value": Term(
        "SHAP value",
        "How much a feature moved one row's prediction away from the average prediction; a "
        "row's SHAP values add up to its prediction minus the average.",
        group="features",
    ),
    "feature_value": Term("Feature value", "The feature's value in the row.", group="features"),
    "contribution": Term(
        "Contribution", "The feature's SHAP value for this row.", group="features"
    ),
}

_CHART = {
    "bucket": Term(
        "Score bucket",
        "Rows split by their score within each group into equal buckets: 1 = lowest scores.",
        group="chart",
    ),
    "mean_outcome": Term(
        "Mean outcome", "Average target of the rows in the bucket.", group="chart"
    ),
    "row_id": Term("Row id", "The row's id column from the dataset contract.", group="chart"),
    "level": Term(
        "Quantile level",
        "The probability a quantile prediction targets: at level 0.9, the outcome should be "
        "at or below the prediction 90% of the time.",
        group="chart",
    ),
    "order": Term(
        "Row order", "Position of the row when sorted by its middle prediction.", group="chart"
    ),
    "middle": Term(
        "Middle prediction",
        "The prediction at the level closest to 0.5 (the median for levels 0.1, 0.5, 0.9).",
        group="chart",
    ),
    "interval_low": Term(
        "Interval low", "The row's prediction at the lowest quantile level.", group="chart"
    ),
    "interval_high": Term(
        "Interval high", "The row's prediction at the highest quantile level.", group="chart"
    ),
    "where": Term(
        "Where",
        "Whether the outcome fell inside the row's prediction interval, below it or above it.",
        group="chart",
    ),
    "y_label": Term("Actual label", "The row's true class, as written in the data.", group="chart"),
    "pred_label": Term(
        "Predicted label", "The class with the highest predicted probability.", group="chart"
    ),
    "at": Term("At", "When the trial finished (UTC).", group="chart"),
    "z": Term("Skill z", "The trial's skill z (see Skill z).", group="chart"),
    "rows": Term(
        "Rows", "Rows both runs predicted, used for the paired difference.", group="chart"
    ),
    "greater_is_better": Term(
        "Higher is better", "Whether a higher value of the metric is better.", group="chart"
    ),
    "y": Term("Actual", "The observed target value.", group="chart"),
    "pred": Term(
        "Predicted", "The model's out-of-fold prediction (or P(positive class)).", group="chart"
    ),
    "residual": Term("Residual", "Actual minus predicted.", group="chart"),
    "predicted": Term("Mean predicted", "Average predicted probability in the bin.", group="chart"),
    "observed": Term(
        "Observed rate",
        "Share of rows in the bin where the event happened (or the top class was right). "
        "For quantile calibration: share of outcomes at or below the predicted quantile.",
        group="chart",
    ),
    "count": Term("Rows", "Number of rows.", group="chart"),
    "bin": Term("Bin", "A range of predicted probability.", group="chart"),
    "fpr": Term(
        "False positive rate",
        "Share of negative rows the model flags at a threshold.",
        group="chart",
    ),
    "tpr": Term(
        "True positive rate",
        "Share of positive rows the model flags at a threshold (recall).",
        group="chart",
    ),
    "threshold": Term(
        "Threshold", "Probability at or above which a row is called positive.", group="chart"
    ),
    "actual_class": Term("Actual class", "The row's true class.", group="chart"),
    "predicted_class": Term(
        "Predicted class", "The class with the highest probability.", group="chart"
    ),
    "share": Term(
        "Share of actual",
        "Rows predicted as this class, as a share of the actual class's rows.",
        group="chart",
    ),
    "difference": Term(
        "Difference",
        "First run minus second run on the same rows, in the metric's units, with a paired "
        "bootstrap interval.",
        "If the interval excludes 0, the gap is unlikely to be noise on these rows.",
        group="chart",
    ),
    "value": Term("Value", "The metric computed on all out-of-fold rows.", group="chart"),
    "low": Term("Low", "Lower end of the 95% bootstrap interval.", group="chart"),
    "high": Term("High", "Upper end of the 95% bootstrap interval.", group="chart"),
    "class": Term("Class", "A target class.", group="chart"),
    "label": Term(
        "Label",
        "A target class as written in the data, or (multi-label tasks) one of the 0/1 target "
        "columns.",
        group="chart",
    ),
    "event": Term(
        "Event",
        "1 if the event was seen; 0 if the row was censored (it left before any event, so we "
        "only know the event, if any, came later).",
        group="chart",
    ),
    "time": Term("Time", "Time since the start, in the duration column's units.", group="chart"),
    "target_time": Term(
        "Target time",
        "When the forecast value is observed: the row's time plus the forecast horizon.",
        group="chart",
    ),
    "forecast_time": Term(
        "Forecast time", "When the forecast value will be observed.", group="chart"
    ),
    "survival": Term(
        "Survival", "Share of rows with no event yet by this time (Kaplan-Meier).", group="chart"
    ),
    "group": Term(
        "Group",
        "A group of rows: in survival charts, a third of the rows by predicted risk.",
        group="chart",
    ),
    "cluster": Term(
        "Cluster", "The cluster a row is assigned to (numbers are arbitrary).", group="chart"
    ),
    "baseline_error": Term(
        "Baseline error",
        "A row's reconstruction error with no components (its distance from the training mean).",
        group="chart",
    ),
    "score": Term(
        "Anomaly score",
        "How unusual a row looks to the model; higher = more unusual.",
        group="chart",
    ),
    "reference": Term(
        "Reference label",
        "The dataset's label column, kept only to check unsupervised results (never fitted).",
        group="chart",
    ),
    "map_x": Term(
        "Component 1",
        "The row's position on the first principal component of the "
        "preprocessed features (for plotting).",
        group="chart",
    ),
    "map_y": Term(
        "Component 2", "The row's position on the second principal component.", group="chart"
    ),
    "component": Term(
        "Component", "A principal component: a weighted mix of the features.", group="chart"
    ),
    "prevalence": Term("Prevalence", "Share of rows where the label is on (1).", group="chart"),
}

_METRIC_LABELS = {
    "rmse": "RMSE",
    "mae": "MAE",
    "r2": "R²",
    "spearman": "Spearman",
    "roc_auc": "ROC AUC",
    "pr_auc": "PR AUC",
    "log_loss": "Log loss",
    "brier": "Brier",
    "f1": "F1",
    "ece": "Calibration error",
    "log_loss_mc": "Log loss",
    "accuracy": "Accuracy",
    "f1_macro": "Macro F1",
    "ic": "IC",
    "ic_t": "IC t-stat (Newey-West)",
    "ic_hit": "IC hit rate",
    "ndcg": "NDCG@10",
    "spread": "Top-minus-bottom spread",
    "roc_auc_ovr": "ROC AUC (one-vs-rest)",
    "brier_mc": "Brier",
    "ece_mc": "Calibration error",
    "pinball": "Pinball loss",
    "interval_score": "Interval score",
    "coverage_error": "Coverage error",
    "width": "Interval width",
    "qce": "Quantile calibration error",
    "coverage": "Coverage",
    "rps": "Ranked probability score",
    "mae_ordinal": "MAE (classes)",
    "qwk": "Quadratic weighted kappa",
    "log_loss_ml": "Log loss",
    "roc_auc_ml": "ROC AUC (mean over labels)",
    "pr_auc_ml": "PR AUC (mean over labels)",
    "brier_ml": "Brier",
    "hamming": "Hamming loss",
    "f1_micro": "Micro F1",
    "f1_macro_ml": "Macro F1",
    "subset_accuracy": "Exact match",
    "ibs": "Integrated Brier score",
    "c_index": "C-index",
    "brier_mid": "Brier (middle time)",
    "km_gap": "Calibration gap",
    "smape": "sMAPE (%)",
    "silhouette": "Silhouette",
    "ari": "Adjusted Rand index",
    "nmi": "Normalised mutual information",
    "recon_error": "Reconstruction error",
    "explained": "Variance explained",
    "score_gap": "Score gap",
    "anomaly_auc": "ROC AUC (anomalies)",
    "anomaly_pr_auc": "PR AUC (anomalies)",
}

TERMS: dict[str, Term] = {
    **_RUN,
    **_VALIDATION,
    **_INTEGRITY,
    **_FEATURES,
    **_CHART,
    **{
        name: Term(_METRIC_LABELS.get(name, name), m.definition, group="metric")
        for name, m in METRICS.items()
    },
}


def term(key: str) -> Term | None:
    """The term for a key; `<metric>_low` / `<metric>_high` are derived from the metric."""
    if key in TERMS:
        return TERMS[key]
    if m := re.fullmatch(r"q(\d+(?:\.\d+)?)", key):  # quantile prediction column: q10
        pct = m.group(1)
        return Term(
            f"Quantile {pct}%",
            f"The model's out-of-fold prediction of the {pct}th percentile: the outcome "
            f"should be at or below it {pct}% of the time.",
            group="chart",
        )
    if key.startswith("p_") and len(key) > 2:  # class or label probability column
        return Term(
            f"P({key[2:]})",
            f"The out-of-fold probability of {key[2:]} (a class, or a label being on).",
            group="chart",
        )
    if re.fullmatch(r"pc\d+", key):  # a principal component's value
        return Term(
            f"Component {key[2:]}",
            f"The row's value on principal component {key[2:]}.",
            group="chart",
        )
    if re.fullmatch(r"s_\d+(?:\.\d+)?(?:e[+-]?\d+)?", key):  # survival prediction column
        return Term(
            f"S({key[2:]})",
            f"The predicted chance of no event yet by time {key[2:]} (out of fold).",
            group="chart",
        )
    if key.startswith("y_") and key != "y_label" and len(key) > 2:  # multi-label truth
        return Term(f"Actual {key[2:]}", f"Whether {key[2:]} is on (1) in the row.", group="chart")
    for end, word in (("_low", "Lower"), ("_high", "Upper")):
        base = key.removesuffix(end)
        if key.endswith(end) and base in METRICS:
            label = TERMS[base].label
            return Term(
                f"{label} {'low' if end == '_low' else 'high'}",
                f"{word} end of the 95% bootstrap interval for {label}.",
                group="metric",
            )
    return None


def label(key: str) -> str:
    t = term(key)
    return t.label if t else key


def tip(key: str) -> str:
    t = term(key)
    if not t:
        return ""
    return f"{t.short} {t.read}".strip()


def missing(keys) -> list[str]:
    """Keys with no definition (the dashboard test requires this to be empty)."""
    return [k for k in keys if term(k) is None]
