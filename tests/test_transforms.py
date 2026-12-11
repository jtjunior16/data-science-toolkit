import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from dstk.config import TransformSpec
from dstk.transforms import Frame, apply_ops, parse_op, validate_ops


def frame() -> Frame:
    """Two groups, four dates each, already sorted by (group, time)."""
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    df = pd.DataFrame(
        {
            "group": ["a"] * 4 + ["b"] * 4,
            "date": list(dates) * 2,
            "x": [1.0, 2.0, np.nan, 8.0, 10.0, 20.0, 30.0, 40.0],
        }
    )
    return Frame(df, "date", "group")


def run(ops, by=None):
    f = frame()
    return apply_ops(f.df["x"], validate_ops(ops, by), f, by).tolist()


def same(a, b):
    np.testing.assert_allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def test_parse_op():
    assert parse_op("mean_4").name == "mean" and parse_op("mean_4").k == 4
    assert parse_op("ffill").k is None and parse_op("winsorize_5").k == 5
    for bad in ["mean", "mean_0", "lag_x", "cube", "winsorize_50"]:
        with pytest.raises(ValueError):
            parse_op(bad)


def test_relative_ops_need_by_and_time_ops_reject_date():
    with pytest.raises(ValueError, match="need `by`"):
        validate_ops(["rank"], None)
    with pytest.raises(ValueError, match="can't be by: date"):
        validate_ops(["lag_1"], "date")


def test_time_ops_stay_within_groups():
    nan = np.nan
    same(run(["lag_1"]), [nan, 1, 2, nan, nan, 10, 20, 30])
    same(run(["diff_1"]), [nan, 1, nan, nan, nan, 10, 10, 10])
    same(run(["pct_1"]), [nan, 1, nan, nan, nan, 1, 0.5, 1 / 3])
    same(run(["mean_2"]), [nan, 1.5, nan, nan, nan, 15, 25, 35])
    same(run(["ffill"]), [1, 2, 2, 8, 10, 20, 30, 40])
    same(run(["ffill", "mean_2"]), [nan, 1.5, 2, 5, nan, 15, 25, 35])
    std = run(["std_2"])
    assert np.isnan(std[0]) and std[5] == pytest.approx(np.std([10, 20], ddof=1))


def test_elementwise_out_of_domain_is_nan():
    f = frame()
    x = pd.Series([-1.0, 0.0, 4.0])
    small = Frame(f.df.iloc[:3], "date", "group")
    assert np.isnan(apply_ops(x, validate_ops(["log"], None), small, None)[0])
    same(apply_ops(x, validate_ops(["sqrt"], None), small, None)[1:], [0, 2])
    assert np.isnan(apply_ops(pd.Series([-2.0]), [parse_op("log1p")], small, None)[0])


def test_cross_sectional_by_date():
    ranks = run(["rank"], "date")
    same(ranks, [0.5, 0.5, np.nan, 0.5, 1, 1, 1, 1])
    z = run(["zscore"], "date")
    assert z[0] == pytest.approx(-1 / np.sqrt(2))  # (1 - 5.5) / std([1, 10])


def test_expanding_within_group():
    z = run(["zscore"], "group")
    assert np.isnan(z[4])  # one value: no spread yet
    assert z[5] == pytest.approx((20 - 15) / np.std([10, 20], ddof=1))
    same(run(["rank"], "group")[4:], [1, 1, 1, 1])  # rising series: always the highest so far


def test_ops_need_a_time_column():
    f = frame()
    no_time = Frame(f.df, None, "group")
    with pytest.raises(ValueError, match="needs dataset.time"):
        apply_ops(f.df["x"], validate_ops(["lag_1"], None), no_time, None)


def test_transform_spec_names_and_validation():
    assert TransformSpec(column="x", ops=["log1p", "mean_4"]).output == "x_log1p_mean_4"
    assert TransformSpec(column="x", ops=["rank"], by="date").output == "x_rank_by_date"
    assert TransformSpec(column="x", ops=["zscore"], by="group").output == "x_zscore_by_group"
    assert TransformSpec(column="x", ops=["log"], name="lx").output == "lx"
    with pytest.raises(ValidationError, match="need `by`"):
        TransformSpec(column="x", ops=["rank"])
    with pytest.raises(ValidationError, match="unknown transform"):
        TransformSpec(column="x", ops=["cube"])
