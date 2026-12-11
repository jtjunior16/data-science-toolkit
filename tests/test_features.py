"""Feature registry, builder, and the leakage test that every feature must pass."""

import numpy as np
import pandas as pd
import pytest

from dstk.demo import make_panel, make_tabular
from dstk.features import (
    REGISTRY,
    Registry,
    assert_point_in_time,
    build_features,
    feature,
    leakage_test,
    model_feature_columns,
    plan_features,
)
from tests.conftest import make_cfg

ALL_OPS = [
    (["log"], None),
    (["log1p"], None),
    (["sqrt"], None),
    (["lag_1"], None),
    (["diff_2"], None),
    (["pct_1"], None),
    (["mean_4"], None),
    (["std_4"], None),
    (["ffill"], None),
    (["ffill_2"], None),
    (["zscore"], "date"),
    (["rank"], "date"),
    (["winsorize"], "date"),
    (["winsorize_10"], "date"),
    (["zscore"], "group"),
    (["rank"], "group"),
    (["winsorize_5"], "group"),
    (["ffill", "log", "mean_4", "diff_1"], None),
]


def panel_cfg(**features):
    return make_cfg(features=features)


@pytest.fixture
def panel():
    return make_panel()


@pytest.fixture
def registry():
    """An isolated registry with the built-ins plus test features."""
    reg = Registry()
    for name in ("ratio", "product"):  # built-ins only: other tests may add project features
        reg.register(REGISTRY.get(name).fn, name)

    @feature(registry=reg)
    def momentum(df, ctx, col="x1", k=1):
        return df[col] - ctx.groupby(df[col]).shift(k)

    @feature(registry=reg)
    def next_value(df, ctx, col="x1"):
        return ctx.groupby(df[col]).shift(-1)

    @feature(registry=reg)
    def demeaned(df, ctx, col="x1"):
        return df[col] - df[col].mean()  # full-sample mean: uses the future

    @feature(registry=reg)
    def future_target(df, ctx):
        return ctx.groupby(df["target"]).shift(-2)

    @feature(registry=reg)
    def full_rank(df, ctx, col="x1"):
        return df[col].rank(pct=True)

    return reg


# --- every op is point in time ------------------------------------------------------
@pytest.mark.parametrize("ops, by", ALL_OPS, ids=lambda v: str(v))
def test_every_transform_passes_the_leakage_test(panel, ops, by):
    col = "x3" if any(o.startswith(("log", "sqrt", "ffill")) for o in ops) else "x1"
    t = {"column": col, "ops": ops, **({"by": by} if by else {})}
    results = leakage_test(panel, panel_cfg(transforms=[t]))
    assert [r.passed for r in results] == [True], results


@pytest.mark.parametrize("fn", ["next_value", "demeaned", "future_target", "full_rank"])
def test_leaky_features_fail(panel, registry, fn):
    cfg = panel_cfg(build={"f": {"fn": fn}})
    (result,) = leakage_test(panel, cfg, registry)
    assert result.passed is False and "changes" in result.detail
    with pytest.raises(AssertionError, match="look ahead"):
        assert_point_in_time(panel, cfg, registry)


def test_point_in_time_feature_passes(panel, registry):
    cfg = panel_cfg(build={"mom": {"fn": "momentum", "params": {"k": [1, 3]}}})
    assert all(r.passed for r in leakage_test(panel, cfg, registry))
    assert_point_in_time(panel, cfg, registry)


def test_without_time_nothing_to_test(reg_df):
    cfg = make_cfg(
        dataset={"time": None}, features={"transforms": [{"column": "x4", "ops": ["log"]}]}
    )
    (result,) = leakage_test(reg_df.drop(columns="date"), cfg)
    assert result.passed is None


# --- registry -----------------------------------------------------------------------
def test_registry_rejects_a_second_function_with_the_same_name(registry):
    with pytest.raises(ValueError, match="already registered"):

        @feature("momentum", registry=registry)
        def other(df, ctx):
            return df["x1"]


def test_unknown_function_points_at_modules(panel):
    with pytest.raises(KeyError, match="features.modules"):
        build_features(panel, panel_cfg(build={"f": {"fn": "nope"}}))


def test_function_must_return_an_aligned_series(panel, registry):
    @feature(registry=registry)
    def bad(df, ctx):
        return df["x1"].to_numpy()

    with pytest.raises(TypeError, match="Series on the frame's index"):
        build_features(panel, panel_cfg(build={"b": {"fn": "bad"}}), registry)


def test_load_feature_file_from_config_folder(tmp_path, panel):
    (tmp_path / "my_features.py").write_text(
        "from dstk.features import feature\n\n"
        "@feature()\n"
        "def x1_squared(df, ctx):\n"
        "    return df['x1'] ** 2\n"
    )
    cfg = panel_cfg(modules=["my_features.py"], build={"sq": {"fn": "x1_squared"}})
    cfg.base_dir = tmp_path
    built, new = build_features(panel, cfg)
    assert new == ["sq"]
    np.testing.assert_allclose(built["sq"], panel["x1"] ** 2)
    build_features(panel, cfg)  # importing the file again re-registers the same function


# --- plan and build -------------------------------------------------------------------
def test_plan_expands_list_params_and_names_outputs():
    cfg = panel_cfg(
        build={"r": {"fn": "ratio", "params": {"num": "x1", "den": ["x2", "x3"]}, "ops": ["log"]}},
        transforms=[{"column": "x3", "ops": ["ffill", "mean_4"]}],
    )
    specs = plan_features(cfg)
    assert [s.name for s in specs] == ["r_x2", "r_x3", "x3_ffill_mean_4"]
    assert specs[1].params == {"num": "x1", "den": "x3"}
    assert specs[0].source == "ratio(num='x1', den='x2') -> log"


def test_duplicate_output_names_are_rejected():
    cfg = panel_cfg(transforms=[{"column": "x1", "ops": ["lag_1"]}] * 2)
    with pytest.raises(ValueError, match="same name"):
        plan_features(cfg)


def test_build_is_independent_of_row_order(panel, registry):
    cfg = panel_cfg(
        build={"mom": {"fn": "momentum", "params": {"k": 2}}},
        transforms=[
            {"column": "x1", "ops": ["mean_3"]},
            {"column": "x1", "ops": ["rank"], "by": "date"},
        ],
    )
    a, new = build_features(panel, cfg, registry)
    b, _ = build_features(panel.sample(frac=1, random_state=3), cfg, registry)
    a, b = a.set_index("id").sort_index(), b.set_index("id").sort_index()
    pd.testing.assert_frame_equal(a[new], b[new])
    assert list(a.columns[-3:]) == ["mom", "x1_mean_3", "x1_rank_by_date"]


def test_built_values_match_a_direct_computation(panel):
    cfg = panel_cfg(transforms=[{"column": "x1", "ops": ["lag_1"]}])
    built, _ = build_features(panel, cfg)
    ordered = built.sort_values(["group", "date"])
    expected = ordered.groupby("group")["x1"].shift(1)
    np.testing.assert_allclose(ordered["x1_lag_1"], expected)


def test_time_ops_need_one_row_per_group_and_time(reg_df):
    cfg = make_cfg(features={"transforms": [{"column": "x1", "ops": ["lag_1"]}]})
    with pytest.raises(ValueError, match="pairs repeat"):
        build_features(reg_df, cfg)
    by_date = make_cfg(features={"transforms": [{"column": "x1", "ops": ["rank"], "by": "date"}]})
    built, _ = build_features(reg_df, by_date)  # cross-sectional ops are fine with repeats
    assert built["x1_rank_by_date"].between(0, 1).all()


def test_existing_columns_are_never_overwritten(panel):
    cfg = panel_cfg(transforms=[{"column": "x1", "ops": ["lag_1"], "name": "x2"}])
    with pytest.raises(ValueError, match="overwrite"):
        build_features(panel, cfg)


def test_model_feature_columns_adds_built_features():
    df = make_tabular("regression")
    cfg = make_cfg(features={"transforms": [{"column": "x4", "ops": ["log"]}]})
    built, new = build_features(df, cfg)
    assert model_feature_columns(cfg, built, new)[-1] == "x4_log"
    declared = make_cfg(dataset={"features": ["x1"]}, features=cfg.features.model_dump())
    assert model_feature_columns(declared, built, new) == ["x1", "x4_log"]
