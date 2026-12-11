import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from dstk.demo import make_panel, make_tabular
from dstk.sealed import GAP, TEST, assign_split
from dstk.splits import (
    Fold,
    describe_folds,
    horizon_steps,
    inner_splits,
    make_splits,
    resolve_method,
    target_end,
    validate_folds,
)
from tests.conftest import make_cfg


def cfg_with(task="regression", **validation):
    return make_cfg(task, validation=validation)


def folds_for(df, cfg):
    folds = make_splits(df, cfg)
    validate_folds(df, cfg, folds)
    return folds


@pytest.mark.parametrize(
    "task, dataset, expected",
    [
        ("forecast", {}, "walk_forward"),
        ("regression", {}, "walk_forward"),
        ("regression", {"time": None}, "group"),
        ("binary", {"time": None}, "stratified_group"),
        ("binary", {"time": None, "group": None}, "stratified"),
        ("regression", {"time": None, "group": None}, "random"),
    ],
)
def test_auto_method(task, dataset, expected):
    assert resolve_method(make_cfg(task, dataset=dataset)) == expected


@pytest.mark.parametrize("method", ["random", "stratified", "group", "stratified_group"])
def test_kfold_methods_partition_train_rows_only(bin_df, method):
    n = 4 if "group" in method else 5  # the demo has 4 groups
    cfg = cfg_with("binary", method=method, n_splits=n)
    folds = folds_for(bin_df, cfg)
    assert len(folds) == n
    valid = np.concatenate([f.valid for f in folds])
    train_rows = np.flatnonzero(bin_df["split"] == "train")
    assert sorted(valid) == sorted(train_rows)  # every train row validated exactly once
    assert not set(valid) & set(np.flatnonzero(bin_df["split"] == "test"))


def test_stratified_keeps_class_shares(bin_df):
    df = bin_df.copy()
    df["target"] = (np.arange(len(df)) % 10 == 0).astype(int)  # 10% positives
    folds = folds_for(df, cfg_with("binary", method="stratified"))
    shares = [df["target"].iloc[f.valid].mean() for f in folds]
    assert max(shares) - min(shares) < 0.03


def test_stratified_numeric_and_multilabel(reg_df):
    folds = folds_for(reg_df, cfg_with(method="stratified"))
    means = [reg_df["target"].iloc[f.valid].mean() for f in folds]
    assert np.std(means) < 0.15
    df = reg_df.assign(a=reg_df["id"] % 2, b=(reg_df["id"] // 2) % 2)
    cfg = make_cfg(
        "multilabel", dataset={"target": ["a", "b"]}, validation={"method": "stratified"}
    )
    assert len(folds_for(df, cfg)) == 5


def test_group_folds_never_split_a_group(bin_df):
    for method in ("group", "stratified_group"):
        cfg = cfg_with("binary", method=method, n_splits=4)
        for f in folds_for(bin_df, cfg):
            g = bin_df["group"].to_numpy()
            assert not set(g[f.train]) & set(g[f.valid])


def test_walk_forward_blocks_keep_dates_whole_and_move_forward(reg_df):
    cfg = cfg_with(n_splits=4)
    folds = folds_for(reg_df, cfg)
    assert len(folds) == 4
    t = reg_df["date"].to_numpy()
    starts = []
    for f in folds:
        assert t[f.train].max() < t[f.valid].min()
        assert not set(t[f.train]) & set(t[f.valid])
        starts.append(t[f.valid].min())
    assert starts == sorted(starts)
    sizes = [len(f.train) for f in folds]
    assert sizes == sorted(sizes)  # expanding


def test_walk_forward_by_period_with_first_valid(reg_df):
    folds = folds_for(reg_df, cfg_with(period="quarter", first_valid="2023-01-01"))
    assert [f.name for f in folds] == ["2023Q1", "2023Q2", "2023Q3"]
    years = folds_for(reg_df, cfg_with(period="year"))
    assert [f.name for f in years] == ["2023"]  # 2022 has no earlier rows to train on


def test_purge_and_embargo(reg_df):
    cfg = cfg_with(period="quarter", horizon="4W", embargo="1W")
    plain = {f.name: f for f in folds_for(reg_df, cfg_with(period="quarter"))}
    for f in folds_for(reg_df, cfg):
        start = reg_df["date"].iloc[f.valid].min()
        ends = reg_df["date"].iloc[f.train] + pd.Timedelta("4W")
        assert (ends < start - pd.Timedelta("1W")).all()
        assert len(f.train) < len(plain[f.name].train)


def test_purge_with_target_end_column(reg_df):
    df = reg_df.assign(known=reg_df["date"] + pd.Timedelta("8W"))
    cfg = cfg_with(period="quarter", target_end="known")
    pd.testing.assert_series_equal(target_end(df, cfg), df["known"], check_names=False)
    for f in folds_for(df, cfg):
        assert (df["known"].iloc[f.train] < df["date"].iloc[f.valid].min()).all()


def test_rolling_window_limits_training_history(reg_df):
    cfg = cfg_with(n_splits=4, window="rolling", train_window="26W")
    for f in folds_for(reg_df, cfg):
        start = reg_df["date"].iloc[f.valid].min()
        assert (reg_df["date"].iloc[f.train] >= start - pd.Timedelta("26W")).all()


def test_backtest_origins_and_horizon_steps():
    df = make_panel()
    cfg = make_cfg(
        "forecast",
        dataset={"split": None},
        validation={"method": "backtest", "horizon_steps": 4, "n_splits": 3},
    )
    folds = folds_for(df, cfg)
    assert len(folds) == 3
    last_time = df["date"].max()
    assert df["date"].iloc[folds[-1].valid].max() == last_time  # last origin uses the latest data
    for f in folds:
        origin = f.meta["origin"]
        assert df["date"].iloc[f.train].max() == origin
        assert df["date"].iloc[f.valid].nunique() == 4
        steps = horizon_steps(df, cfg, f)
        assert sorted(set(steps)) == [1, 2, 3, 4]
        assert len(f.valid) == 4 * df["group"].nunique()
    with pytest.raises(ValueError, match="backtest fold"):
        horizon_steps(df, cfg, Fold("x", np.array([0]), np.array([1])))


def test_backtest_step_spacing():
    df = make_panel()
    cfg = make_cfg(
        "forecast",
        dataset={"split": None},
        validation={"method": "backtest", "horizon_steps": 2, "step": 5, "n_splits": 3},
    )
    origins = [f.meta["origin"] for f in folds_for(df, cfg)]
    assert all(b - a == pd.Timedelta("5W") for a, b in zip(origins, origins[1:], strict=False))


def test_inner_splits_stay_inside_the_outer_training_rows(reg_df):
    for cfg in (cfg_with(n_splits=3), cfg_with("regression", method="random", n_splits=3)):
        for outer in folds_for(reg_df, cfg):
            inner = inner_splits(reg_df, cfg, outer)
            assert len(inner) == cfg.validation.inner_splits
            for f in inner:
                assert set(f.train) | set(f.valid) <= set(outer.train)
                assert not set(f.valid) & set(outer.valid)
                assert f.name.startswith(f"{outer.name}/")


def test_inner_walk_forward_with_periods(reg_df):
    cfg = cfg_with(period="quarter", first_valid="2023-04-01")
    outer = folds_for(reg_df, cfg)[0]
    inner = inner_splits(reg_df, cfg, outer)
    t = reg_df["date"].to_numpy()
    assert all(t[f.valid].max() < t[outer.valid].min() for f in inner)


def test_folds_never_use_test_or_gap_rows(reg_df):
    cfg = cfg_with(period="quarter", horizon="4W")
    labels = assign_split(reg_df, cfg)
    assert (labels == GAP).sum() > 0
    held = set(np.flatnonzero(labels.isin([TEST, GAP])))
    for f in make_splits(reg_df, cfg, labels):
        assert not held & (set(f.train) | set(f.valid))


def test_validate_folds_catches_broken_folds(reg_df):
    cfg = cfg_with(n_splits=3)
    t = reg_df["date"].to_numpy()
    train_rows = np.flatnonzero(reg_df["split"] == "train")
    late = train_rows[t[train_rows] == t[train_rows].max()]
    early = train_rows[t[train_rows] == t[train_rows].min()]
    with pytest.raises(AssertionError, match="at or after"):
        validate_folds(reg_df, cfg, [Fold("bad", late, early)])
    with pytest.raises(AssertionError, match="both train and validation"):
        validate_folds(reg_df, cfg, [Fold("bad", early, early)])
    test_rows = np.flatnonzero(reg_df["split"] == "test")
    with pytest.raises(AssertionError, match="not labelled train"):
        validate_folds(reg_df, cfg, [Fold("bad", early, test_rows)])


def test_min_train_drops_small_folds(reg_df):
    n_all = len(folds_for(reg_df, cfg_with(n_splits=5)))
    n_min = len(folds_for(reg_df, cfg_with(n_splits=5, min_train=200)))
    assert n_min < n_all


def test_describe_folds(reg_df):
    cfg = cfg_with(n_splits=3)
    table = describe_folds(reg_df, cfg, folds_for(reg_df, cfg))
    assert list(table.columns) == [
        "fold",
        "n_train",
        "n_valid",
        "train_start",
        "train_end",
        "valid_start",
        "valid_end",
    ]
    assert (table["train_end"] < table["valid_start"]).all()


def test_configuration_errors(reg_df):
    with pytest.raises(ValidationError, match="need dataset.time"):
        make_cfg(dataset={"time": None}, validation={"method": "walk_forward"})
    with pytest.raises(ValueError, match="4 groups can't make 5"):
        make_splits(reg_df, cfg_with(method="group"))
    with pytest.raises(ValidationError, match="needs dataset.group"):
        make_cfg(dataset={"group": None}, validation={"method": "group"})
    with pytest.raises(ValidationError, match="train_window"):
        cfg_with(window="rolling")
    with pytest.raises(ValidationError, match="not a time span"):
        cfg_with(horizon="soon")
    with pytest.raises(ValidationError, match="not both"):
        cfg_with(horizon="4W", target_end="known")
    tiny = make_tabular("regression", n=40).assign(date=pd.Timestamp("2024-01-01"))
    with pytest.raises(ValueError, match="distinct times"):
        make_splits(tiny, cfg_with())
