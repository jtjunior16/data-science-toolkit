"""Use a saved run: score new data, or score the sealed test set (once).

Both use the run's own saved config (features, preprocessing, classes), so a later config
edit can't silently change what a saved model means.

New data: features are built on the rows given. Point-in-time features (lags, rolling means)
need history, so pass the history along with the rows to score (`score_new(..., since=...)`
keeps only rows from that time on). Drift and unknown categories against the training data are
reported, not fixed.

Sealed test: `score_test` opens the test set through the run-once guard (`dstk.sealed`): the
opening is recorded before any test label is read, and a second attempt is refused. The model
is the run's saved pipeline, fitted on train rows only; it is scored on the test rows with
bootstrap intervals and against the null model fitted on the same train rows.
"""

from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from dstk.checks import CheckReport, run_checks
from dstk.config import Config, ModelEntry
from dstk.features import build_features
from dstk.loaders import load_data
from dstk.metrics import metrics_for, primary_metric, score, skill_vs_null
from dstk.models import NULL_MODEL
from dstk.models.quantile import level_column
from dstk.models.survival import survival_column
from dstk.sealed import TEST, TRAIN, SealedGuard, assign_split, open_test_set
from dstk.store import RunStore


def saved_config(cfg: Config, run_id: str) -> Config:
    """The run's own config, with paths resolved against the current project folder."""
    store = RunStore.for_config(cfg)
    saved = Config.model_validate(store.config(run_id))
    saved.base_dir = cfg.base_dir
    return saved


def _outputs(bundle: dict, X: pd.DataFrame) -> pd.DataFrame:
    if bundle.get("task") in ("clustering", "pca", "anomaly"):
        from dstk.unsupervised import new_outputs

        return new_outputs(bundle, X)
    pipe, classes, levels = bundle["pipeline"], bundle.get("classes"), bundle.get("levels")
    times = bundle.get("times")
    if times:  # survival: S(t) at each prediction time
        s = np.asarray(pipe.predict(X), dtype=float)
        return pd.DataFrame(
            {survival_column(t): s[:, i] for i, t in enumerate(times)}, index=X.index
        )
    labels = bundle.get("labels")
    if labels:  # multi-label: P(label = 1) per label, and the labels called on at 0.5
        proba = np.asarray(pipe.predict_proba(X), dtype=float)
        out = pd.DataFrame({f"p_{t}": proba[:, j] for j, t in enumerate(labels)}, index=X.index)
        on = proba >= 0.5
        out["pred_labels"] = [
            ",".join(t for t, hit in zip(labels, row, strict=True) if hit) for row in on
        ]
        return out
    if levels:
        q = np.asarray(pipe.predict(X), dtype=float)
        return pd.DataFrame(
            {level_column(lv): q[:, i] for i, lv in enumerate(levels)}, index=X.index
        )
    if classes is None:
        return pd.DataFrame({"pred": np.asarray(pipe.predict(X), dtype=float)}, index=X.index)
    proba = np.asarray(pipe.predict_proba(X), dtype=float)
    full = np.zeros((len(X), len(classes)))
    full[:, np.asarray(pipe.classes_, dtype=int)] = proba
    out = pd.DataFrame(index=X.index)
    if len(classes) == 2:
        out["pred"] = full[:, 1]
    else:
        for i, c in enumerate(classes):
            out[f"p_{c}"] = full[:, i]
    out["pred_label"] = np.asarray(classes, dtype=object)[full.argmax(axis=1)]
    return out


@dataclass
class Scored:
    predictions: pd.DataFrame
    checks: CheckReport | None


def score_new(
    cfg: Config, run_id: str, df: pd.DataFrame, since: str | None = None, check: bool = True
) -> Scored:
    """Predictions for new rows from a saved run, plus drift and category checks."""
    store = RunStore.for_config(cfg)
    bundle = store.load_model(run_id)
    saved = saved_config(cfg, run_id)
    built, _ = build_features(df, saved)
    if saved.task.value == "forecast":
        from dstk.forecast import forecast_frame

        built, _ = forecast_frame(built, saved)
    missing = [f for f in bundle["features"] if f not in built.columns]
    if missing:
        raise ValueError(f"new data lacks features the model needs: {missing}")
    d = saved.dataset
    if since:
        if not d.time:
            raise ValueError("`since` needs dataset.time")
        built = built[built[d.time] >= pd.Timestamp(since)]
    out = _outputs(bundle, built[bundle["features"]])
    if bundle.get("forecast_now"):  # the predicted change, added to the current value
        out["pred"] = out["pred"] + built[bundle["forecast_now"]].to_numpy(dtype=float)
        from dstk.forecast import TARGET_TIME

        out["forecast_time"] = built[TARGET_TIME].to_numpy()
    keep = [c for c in (d.row_id, d.time, d.group) if c and c in built.columns]
    preds = pd.concat([built[keep], out], axis=1).reset_index(drop=True)
    report = None
    if check:
        try:
            train = load_data(saved)
            labels = assign_split(train, saved)
            report = run_checks(train[(labels == TRAIN).to_numpy()], saved, newer=df)
        except (OSError, ValueError, FileNotFoundError):
            report = None  # training data not reachable: score anyway
    return Scored(preds, report)


def score_test(cfg: Config, run_id: str, note: str = "") -> dict:
    """Score the sealed test set with a saved run, once. Raises if it was opened before."""
    from dstk import run as R

    store = RunStore.for_config(cfg)
    meta = store.meta(run_id)
    if meta["kind"] != "trial":
        raise ValueError(f"{run_id} is a {meta['kind']}, not a scored run")
    bundle = store.load_model(run_id)  # fails before opening if there is no saved model
    saved = saved_config(cfg, run_id)
    df = load_data(saved)
    prep = R.prepare(saved, df)
    if prep.data_hash != meta["data_hash"]:
        raise ValueError(
            "the data changed since this run (data hash differs); rerun the model "
            "on the current data before using the test set"
        )
    with open_test_set(prep.df, saved, note=note or f"dstk test {run_id}") as sealed:
        rows = np.flatnonzero((prep.labels == TEST).to_numpy())
        rows = R._has_target(prep, rows)
        null_rows = R._has_target(prep, np.flatnonzero((prep.labels == TRAIN).to_numpy()))
        null_model = R.fit_pipeline(prep, ModelEntry(model=NULL_MODEL[saved.task]), null_rows)
        if not saved.task.supervised:
            from dstk import unsupervised

            block = unsupervised.test_block(prep, bundle["pipeline"], null_model, rows)
            primary_name = block["primary"]
            result = {
                "run": run_id,
                "model": meta["label"],
                "task": saved.task.value,
                "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "n_test": len(rows),
                "n_train": int(len(sealed.train)),
                "primary": primary_name,
                "cv_value": store.metrics(run_id)["scores"][primary_name]["value"],
                "scores": block["scores"],
                "skill": block["skill"],
            }
            sealed.record(result)
            return result
        X = prep.df.iloc[rows]
        out = R.predict(prep, bundle["pipeline"], X)
        null_out = R.predict(prep, null_model, X)
        y = R._y(prep, rows)
        if prep.classes is not None and len(prep.classes) == 2:
            out, null_out = out[:, 1], null_out[:, 1]
        t = saved.dataset.time or saved.dataset.group
        clusters = prep.df[t].iloc[rows].to_numpy() if t else None
        groups = prep.rank_groups[rows] if prep.rank_groups is not None else None
        if groups is not None:
            clusters = groups
        kw = {"samples": saved.run.bootstrap, "seed": saved.seed, "groups": groups}
        levels = prep.grid  # quantile levels or survival times
        scores = score(
            y, out, metrics_for(saved.task, levels), clusters, alpha=saved.run.alpha, **kw
        )
        primary = primary_metric(saved.task, saved.run.metric, levels)
        skill = skill_vs_null(y, out, null_out, primary, clusters, **kw)
        cv = store.metrics(run_id)["scores"][primary.name]["value"]
        result = {
            "run": run_id,
            "model": meta["label"],
            "task": saved.task.value,
            "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "n_test": len(rows),
            "n_train": int(len(sealed.train)),
            "primary": primary.name,
            "cv_value": cv,
            "scores": {k: vars(v) for k, v in scores.items()},
            "skill": vars(skill),
        }
        if prep.levels is not None:
            result["quantile"] = R.quantile_summary(levels, y, out, clusters, saved.run.alpha, kw)
        sealed.record(result)
    return result


def sealed_test_result(cfg: Config) -> dict | None:
    """The sealed test result, if the test set has been scored."""
    import json

    guard = SealedGuard.for_config(cfg)
    path = guard.root / "result.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
