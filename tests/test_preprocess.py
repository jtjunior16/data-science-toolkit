"""Fitted preprocessing learns only from the rows it is fitted on."""

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline

from dstk.demo import make_tabular
from dstk.preprocess import Winsorizer, build_preprocessor
from tests.conftest import make_cfg


def split(df):
    return df[df["split"] == "train"], df[df["split"] == "test"].copy()


def fit(cfg, df, train):
    pre = build_preprocessor(cfg, df)
    return pre, pre.fit_transform(train, train["target"])


def test_statistics_come_from_training_rows_only(reg_df):
    df = reg_df.copy()
    test = df["split"] == "test"
    df.loc[test, "x1"] = 1_000.0  # extreme values that only test rows have
    df.loc[df.index[:5], "x1"] = np.nan
    train, test_rows = split(df)
    cfg = make_cfg(preprocess={"numeric": {"scale": "none"}})
    pre, _ = fit(cfg, df, train)
    test_rows.loc[test_rows.index[:2], "x1"] = np.nan
    out = pre.transform(test_rows)
    assert out["x1"].iloc[0] == pytest.approx(train["x1"].median())


def test_missing_flags_are_unscaled_and_only_for_columns_missing_in_training(reg_df):
    train, test_rows = split(reg_df)
    cfg = make_cfg()  # default: median, missing_indicator, standard scaling
    pre, out = fit(cfg, reg_df, train)
    assert "x3_missing" in out and "x1_missing" not in out
    assert set(out["x3_missing"].unique()) == {0.0, 1.0}
    assert out["x1"].mean() == pytest.approx(0, abs=1e-9)
    assert out["x1"].std(ddof=0) == pytest.approx(1)
    test_rows.loc[test_rows.index[0], "x1"] = np.nan  # missing only at prediction time
    assert "x1_missing" not in pre.transform(test_rows)


def test_impute_none_keeps_nan_for_models_that_handle_it(reg_df):
    train, _ = split(reg_df)
    cfg = make_cfg(preprocess={"numeric": {"impute": "none", "scale": "none"}})
    _, out = fit(cfg, reg_df, train)
    assert out["x3"].isna().sum() == train["x3"].isna().sum()
    assert "x3_missing" in out


@pytest.mark.parametrize(
    "scale, check",
    [
        ("rank", lambda s: s.between(0, 1).all()),
        ("minmax", lambda s: s.min() == pytest.approx(0) and s.max() == pytest.approx(1)),
        ("robust", lambda s: s.median() == pytest.approx(0, abs=1e-9)),
        ("none", lambda s: True),
    ],
)
def test_scalers(reg_df, scale, check):
    train, _ = split(reg_df)
    _, out = fit(make_cfg(preprocess={"numeric": {"scale": scale}}), reg_df, train)
    assert check(out["x4"])


def test_winsorize_clips_at_training_quantiles():
    w = Winsorizer(0.1, 0.9).fit(pd.DataFrame({"a": np.arange(11.0)}))
    out = w.transform(pd.DataFrame({"a": [-100.0, 5.0, 100.0, np.nan]}))
    assert out["a"].tolist()[:3] == [1.0, 5.0, 9.0] and np.isnan(out["a"].iloc[3])


@pytest.mark.parametrize("encode", ["onehot", "ordinal", "target"])
def test_unseen_categories_are_handled(bin_df, encode):
    train, test_rows = split(bin_df)
    test_rows.loc[test_rows.index[:3], "plan"] = "enterprise"
    test_rows.loc[test_rows.index[3], "plan"] = np.nan
    cfg = make_cfg("binary", preprocess={"categorical": {"encode": encode}})
    pre, _ = fit(cfg, bin_df, train)
    out = pre.transform(test_rows)
    assert not out.isna().any().any()
    if encode == "onehot":
        assert (out.filter(like="plan_").iloc[0] == 0).all()
    elif encode == "ordinal":
        assert out["plan"].iloc[0] == -1
    else:
        assert out["plan"].iloc[0] == pytest.approx(train["target"].mean())


def test_target_encoding_is_cross_fitted(bin_df):
    """In training, a row's encoding comes from other folds, so it differs from a plain fit."""
    train, _ = split(bin_df)
    cfg = make_cfg("binary", preprocess={"categorical": {"encode": "target"}})
    pre, crossfit = fit(cfg, bin_df, train)
    plain = pre.transform(train)
    assert not np.allclose(crossfit["plan"], plain["plan"])


def test_target_encoding_multiclass():
    df = make_tabular("multiclass")
    train, _ = split(df)
    cfg = make_cfg("multiclass", preprocess={"categorical": {"encode": "target"}})
    _, out = fit(cfg, df, train)
    assert len([c for c in out if c.startswith("plan")]) == 3  # one column per class


def test_target_encoding_needs_a_target():
    with pytest.raises(ValidationError, match="unsupervised"):
        make_cfg(
            "clustering", dataset={"target": None}, preprocess={"categorical": {"encode": "target"}}
        )


def test_column_overrides(reg_df):
    train, _ = split(reg_df)
    cfg = make_cfg(
        preprocess={
            "columns": {
                "x4": {"scale": "none", "winsorize": [0.05, 0.95]},
                "plan": {"encode": "ordinal"},
            }
        }
    )
    _, out = fit(cfg, reg_df, train)
    assert out["x4"].max() <= train["x4"].quantile(0.95) + 1e-9
    assert out["x4"].mean() > 1  # not standardised
    assert "plan" in out and set(out["plan"].unique()) <= {0.0, 1.0, 2.0}


def test_kind_override_and_bad_overrides(reg_df):
    df = reg_df.assign(code=(reg_df["id"] % 4))
    train, _ = split(df)
    cfg = make_cfg(preprocess={"columns": {"code": {"kind": "categorical"}}})
    _, out = fit(cfg, df, train)
    assert {"code_0", "code_3"} <= set(out.columns)
    with pytest.raises(ValueError, match="don't apply to a numeric column"):
        build_preprocessor(make_cfg(preprocess={"columns": {"x1": {"encode": "onehot"}}}), df)
    with pytest.raises(ValueError, match="aren't features"):
        build_preprocessor(make_cfg(preprocess={"columns": {"nope": {"scale": "none"}}}), df)
    with pytest.raises(ValidationError):
        build_preprocessor(make_cfg(preprocess={"columns": {"x1": {"scale": "cube"}}}), df)


def test_refits_inside_each_cross_validation_fold(reg_df):
    """The preprocessor is a normal scikit-learn step, so CV refits it per fold."""
    train, _ = split(reg_df)
    cfg = make_cfg(preprocess={"categorical": {"encode": "target"}})
    model = make_pipeline(build_preprocessor(cfg, reg_df), Ridge())
    scores = cross_val_score(model, train, train["target"], cv=3, scoring="r2")
    assert scores.mean() > 0.5
