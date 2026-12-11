import json

import pandas as pd
import pytest
from pydantic import ValidationError

from dstk.sealed import (
    GAP,
    MARKER,
    RESULT,
    TEST,
    TRAIN,
    SealedGuard,
    SealedTestAlreadyOpened,
    assign_split,
    open_test_set,
    split_summary,
)
from tests.conftest import make_cfg


def guarded(tmp_path, task="regression", **overrides):
    cfg = make_cfg(task, **overrides)
    cfg.base_dir = tmp_path
    return cfg


def test_labels_from_split_column(reg_df):
    labels = assign_split(reg_df, make_cfg())
    assert (labels == TEST).sum() == (reg_df["split"] == "test").sum()
    bad = reg_df.assign(split="holdout")
    with pytest.raises(ValueError, match="unknown split labels"):
        assign_split(bad, make_cfg())


def test_labels_from_start_date(reg_df):
    cfg = make_cfg(dataset={"split": None}, validation={"test": {"start": "2023-06-01"}})
    labels = assign_split(reg_df.drop(columns="split"), cfg)
    assert (reg_df.loc[labels == TEST, "date"] >= "2023-06-01").all()
    assert (reg_df.loc[labels == TRAIN, "date"] < "2023-06-01").all()


def test_gap_rows_have_targets_overlapping_the_test_period(reg_df):
    cfg = make_cfg(
        dataset={"split": None}, validation={"horizon": "4W", "test": {"start": "2023-06-05"}}
    )
    labels = assign_split(reg_df.drop(columns="split"), cfg)
    gap_dates = reg_df.loc[labels == GAP, "date"]
    assert len(gap_dates) and (gap_dates + pd.Timedelta("4W") >= "2023-06-05").all()
    train_dates = reg_df.loc[labels == TRAIN, "date"]
    assert (train_dates + pd.Timedelta("4W") < "2023-06-05").all()
    assert split_summary(labels)["gap"] == len(gap_dates)


def test_fraction_holdout_is_stratified_or_group_aware(bin_df):
    df = bin_df.drop(columns="split")
    strat = make_cfg(
        "binary",
        dataset={"split": None, "group": None, "time": None},
        validation={"test": {"fraction": 0.25}},
    )
    labels = assign_split(df, strat)
    assert (labels == TEST).mean() == pytest.approx(0.25, abs=0.01)
    assert df.loc[labels == TEST, "target"].mean() == pytest.approx(df["target"].mean(), abs=0.02)
    assert assign_split(df, strat).equals(labels)  # seeded
    grouped = make_cfg(
        "binary", dataset={"split": None, "time": None}, validation={"test": {"fraction": 0.25}}
    )
    labels = assign_split(df, grouped)
    assert not set(df.loc[labels == TEST, "group"]) & set(df.loc[labels == TRAIN, "group"])


def test_no_test_set_means_all_train(reg_df):
    labels = assign_split(reg_df.drop(columns="split"), make_cfg(dataset={"split": None}))
    assert (labels == TRAIN).all()


def test_test_config_validation():
    with pytest.raises(ValidationError, match="not both"):
        make_cfg(validation={"test": {"start": "2024-01-01", "fraction": 0.2}})
    with pytest.raises(ValidationError):
        make_cfg(validation={"test": {"fraction": 1.5}})


def test_open_test_set_runs_once(tmp_path, reg_df):
    cfg = guarded(tmp_path)
    with open_test_set(reg_df, cfg, note="final model") as sealed:
        assert len(sealed.test) == (reg_df["split"] == "test").sum()
        assert set(sealed.train["split"]) == {"train"}
        sealed.record({"rmse": 1.23})
    guard = SealedGuard.for_config(cfg)
    assert guard.used and guard.info()["note"] == "final model"
    assert json.loads((guard.root / RESULT).read_text())["rmse"] == 1.23
    with pytest.raises(SealedTestAlreadyOpened, match="meant to be scored once"):
        with open_test_set(reg_df, cfg):
            pass


def test_a_crash_still_counts_as_a_use(tmp_path, reg_df):
    cfg = guarded(tmp_path)
    with pytest.raises(ZeroDivisionError):
        with open_test_set(reg_df, cfg):
            raise ZeroDivisionError
    assert (tmp_path / "runs" / "_test" / MARKER).exists()
    with pytest.raises(SealedTestAlreadyOpened):
        with open_test_set(reg_df, cfg):
            pass


def test_guard_errors(tmp_path, reg_df):
    cfg = guarded(tmp_path, dataset={"split": None})
    with pytest.raises(ValueError, match="no test set"):
        with open_test_set(reg_df.drop(columns="split"), cfg):
            pass
    assert not SealedGuard.for_config(cfg).used  # nothing was opened
    with pytest.raises(RuntimeError, match="inside open_test_set"):
        SealedGuard(tmp_path / "elsewhere").record({"x": 1})


def test_guard_dir_is_relative_to_the_config(tmp_path):
    cfg = guarded(tmp_path, validation={"test": {"guard_dir": "custom/test"}})
    assert SealedGuard.for_config(cfg).root == tmp_path / "custom" / "test"
