"""Each check: a clean demo frame passes, and a frame with the problem planted is flagged."""

import numpy as np
import pandas as pd
import pytest

from dstk.checks import run_checks
from dstk.demo import make_tabular
from tests.conftest import make_cfg


def checks_of(report, severity=None):
    return {f.check for f in report.findings if severity is None or f.severity == severity}


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_clean_demo_has_no_warnings(task):
    report = run_checks(make_tabular(task), make_cfg(task))
    assert report.ok
    assert report.warnings == [], report.format()
    assert set(report.drift["status"]) == {"ok"}


def test_missing_column_and_no_features(reg_df):
    report = run_checks(reg_df.drop(columns=["target"]), make_cfg())
    assert not report.ok
    assert any(f.check == "columns" and f.column == "target" for f in report.errors)
    report = run_checks(reg_df[["id", "date", "group", "target", "split"]], make_cfg())
    assert any("no feature columns" in f.message for f in report.errors)


def test_duplicate_and_missing_row_ids(reg_df):
    df = reg_df.copy()
    df.loc[1, "id"] = df.loc[0, "id"]
    df["id"] = df["id"].astype(float)
    df.loc[2, "id"] = np.nan
    report = run_checks(df, make_cfg())
    msgs = [f.message for f in report.errors if f.check == "row_id"]
    assert any("duplicate" in m for m in msgs) and any("missing" in m for m in msgs)


def test_exact_copy_rows(reg_df):
    df = pd.concat([reg_df, reg_df.iloc[[0]].assign(id=10_000)], ignore_index=True)
    assert "duplicates" in checks_of(run_checks(df, make_cfg()), "warning")


def test_forecast_needs_one_row_per_series_and_time(reg_df):
    report = run_checks(reg_df, make_cfg("forecast"))
    assert any("a series needs one row per time" in f.message for f in report.warnings)
    assert "duplicates" not in checks_of(run_checks(reg_df, make_cfg("regression")))


def test_time_must_be_datetime_without_gaps(reg_df):
    report = run_checks(reg_df.assign(date="not a date"), make_cfg())
    assert any(f.check == "time" for f in report.errors)
    df = reg_df.copy()
    df.loc[0, "date"] = pd.NaT
    assert any("missing times" in f.message for f in run_checks(df, make_cfg()).errors)


def test_split_labels(reg_df):
    df = reg_df.copy()
    df.loc[0, "split"] = "holdout"
    assert any("unknown split labels" in f.message for f in run_checks(df, make_cfg()).errors)


@pytest.mark.parametrize(
    "task, target, message",
    [
        ("regression", "abc", "must be numeric"),
        ("binary", 1, "needs 2 classes"),
        ("multiclass", "two", "use task: binary"),
    ],
)
def test_target_type(reg_df, task, target, message):
    df = reg_df.copy()
    if target == "two":
        df["target"] = np.arange(len(df)) % 2
    else:
        df["target"] = target
    report = run_checks(df, make_cfg(task))
    assert any(message in f.message for f in report.errors), report.format()


def test_rare_class_and_missing_target(bin_df):
    df = bin_df.copy()
    df.loc[:4, "target"] = 2
    df.loc[5:7, "target"] = np.nan
    report = run_checks(df, make_cfg("multiclass"))
    msgs = [f.message for f in report.warnings if f.check == "target"]
    assert any("has only 5 rows" in m for m in msgs)
    assert any("3 rows have no target" in m for m in msgs)


def test_survival_durations_and_events(reg_df):
    df = reg_df.assign(target=reg_df["x4"], event=1)
    df.loc[0, "target"] = -1
    df.loc[1, "event"] = 3
    cfg = make_cfg("survival", dataset={"event": "event"})
    msgs = [f.message for f in run_checks(df, cfg).errors]
    assert any("negative durations" in m for m in msgs) and any("must be 0/1" in m for m in msgs)


def test_missing_constant_infinite_and_id_like(reg_df):
    df = reg_df.assign(
        mostly_na=np.where(np.arange(len(reg_df)) % 2, np.nan, 1.0),
        const=5.0,
        inf=np.where(np.arange(len(reg_df)) == 0, np.inf, 0.5),
        code=[f"c{i}" for i in range(len(reg_df))],
        numtext=[str(i % 7) for i in range(len(reg_df))],
    )
    report = run_checks(df, make_cfg())
    flagged = {(f.check, f.column) for f in report.warnings}
    assert ("missing", "mostly_na") in flagged
    assert ("constant", "const") in flagged
    assert ("types", "inf") in flagged
    assert ("id_like", "code") in flagged
    assert ("types", "numtext") in flagged


def test_ranges_and_allowed_categories(reg_df):
    cfg = make_cfg(checks={"ranges": {"x4": [0, 5]}, "allowed_categories": {"plan": ["basic"]}})
    flagged = {(f.check, f.column) for f in run_checks(reg_df, cfg).warnings}
    assert ("ranges", "x4") in flagged and ("categories", "plan") in flagged


def test_unknown_categories_in_test_rows(reg_df):
    df = reg_df.copy()
    df.loc[df["split"] == "test", "plan"] = "enterprise"
    report = run_checks(df, make_cfg())
    assert any(f.check == "unknown_categories" and f.column == "plan" for f in report.warnings)


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_leaky_numeric_feature_is_flagged(task):
    report = run_checks(make_tabular(task, leak=True), make_cfg(task))
    assert [f.column for f in report.by_check("leakage")] == ["leaky"]


def test_leaky_categorical_feature_is_flagged(bin_df):
    df = bin_df.assign(answer=bin_df["target"].map({0: "no", 1: "yes"}))
    assert [f.column for f in run_checks(df, make_cfg("binary")).by_check("leakage")] == ["answer"]
    reg = make_tabular("regression")
    reg["bucket"] = pd.qcut(reg["target"], 50, labels=False).astype(str)
    assert "bucket" in [f.column for f in run_checks(reg, make_cfg()).by_check("leakage")]


def test_leakage_ignores_test_rows(reg_df):
    """A feature that copies the target only on test rows must not be flagged."""
    df = reg_df.assign(leaky=np.where(reg_df["split"] == "test", reg_df["target"], 0.0))
    df["leaky"] += np.random.default_rng(0).normal(size=len(df))
    assert run_checks(df, make_cfg()).by_check("leakage") == []


def test_drift_detected_between_train_and_test(reg_df):
    df = reg_df.copy()
    test = df["split"] == "test"
    df.loc[test, "x1"] += 2.0
    df.loc[test, "plan"] = np.where(np.arange(test.sum()) % 2, "pro", "plus")
    report = run_checks(df, make_cfg())
    drift = report.drift.set_index("column")
    assert drift.loc["x1", "status"] == "alert"
    assert drift.loc["plan", "status"] == "alert"
    assert drift.loc["x2", "status"] == "ok"


def test_drift_uses_recent_rows_without_split(reg_df):
    df = reg_df.drop(columns="split")
    cfg = make_cfg(dataset={"split": None})
    report = run_checks(df, cfg)
    assert any("recent" in f.message for f in report.by_check("drift"))
    newer = make_tabular("regression", seed=9).assign(x2=lambda d: d["x2"] * 4)
    report = run_checks(df, cfg, newer=newer)
    assert report.drift.set_index("column").loc["x2", "status"] == "alert"


def test_drift_correction_keeps_noise_quiet():
    """Same distribution, small samples: raw PSI is positive, but nothing is flagged."""
    for seed in range(5):
        df = make_tabular("regression", n=300, seed=seed)
        report = run_checks(df, make_cfg())
        assert (report.drift["psi_raw"] > 0).all()
        assert (report.drift["psi"] < report.drift["psi_raw"]).all()
        assert set(report.drift["status"]) == {"ok"}, report.drift


def test_report_helpers(reg_df):
    report = run_checks(reg_df.drop(columns=["target"]), make_cfg())
    frame = report.to_frame()
    assert list(frame.columns) == ["severity", "check", "column", "message", "value"]
    assert "ERROR" in report.format()
    with pytest.raises(ValueError, match="data checks failed"):
        report.raise_for_errors()
