"""Forecasting: point-in-time features, the shifted target, purged splits, runs end to end."""

import numpy as np
import pandas as pd
import pytest
import yaml

from dstk.config import load_config
from dstk.demo import make_series, series_config
from dstk.forecast import TARGET_AHEAD, TARGET_TIME, forecast_frame, now_column
from dstk.metrics import METRICS, metrics_for, primary_metric
from dstk.models import NULL_MODEL, default_models
from dstk.problem import ProblemType
from dstk.run import prepare, reproduce, run_models
from dstk.scoring import score_new, score_test

F = ProblemType.FORECAST


@pytest.fixture(scope="module")
def series():
    return make_series(n_series=3, n_weeks=80)


def _cfg(tmp_path, df, **extra):
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = series_config("data.parquet") | {
        "run": {"bootstrap": 50},
        "explain": {"repeats": 1, "shap_rows": 10, "background_rows": 10},
    }
    raw["forecast"]["season"] = None  # 80 weeks: too short for a 52-week season
    raw.update(extra)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    return load_config(tmp_path / "config.yaml")


def test_target_is_the_value_h_steps_ahead(series, tmp_path):
    cfg = _cfg(tmp_path, series)
    out, feats = forecast_frame(series, cfg)
    s0 = out[out["store"] == "s0"].sort_values("date")
    assert np.allclose(s0[TARGET_AHEAD].iloc[:-4], s0["sales"].iloc[4:])
    assert s0[TARGET_AHEAD].iloc[-4:].isna().all()  # the future we forecast
    assert (s0[TARGET_TIME] - s0["date"] == pd.Timedelta("28D")).all()
    assert now_column(cfg) in feats and "sales_lag_4" in feats and "trend" in feats
    assert out.index.equals(series.index)  # input row order kept


def test_forecast_features_never_see_the_future(series, tmp_path):
    cfg = _cfg(tmp_path, series)
    cutoff = series["date"].quantile(0.6)
    base, feats = forecast_frame(series, cfg)
    changed = series.copy()
    future = changed["date"] > cutoff
    changed.loc[future, ["sales", "leading"]] += 1000.0
    after, _ = forecast_frame(changed, cfg)
    past = (series["date"] <= cutoff).to_numpy()
    pd.testing.assert_frame_equal(base.loc[past, feats], after.loc[past, feats])


def test_splits_purge_rows_whose_target_reaches_validation(series, tmp_path):
    prep = prepare(_cfg(tmp_path, series))
    for fold in prep.folds:
        start = prep.df["date"].iloc[fold.valid].min()
        assert (prep.df[TARGET_TIME].iloc[fold.train] < start).all()
    test_start = prep.df.loc[(prep.labels == "test").to_numpy(), "date"].min()
    train = (prep.labels == "train").to_numpy()
    assert (prep.df.loc[train, TARGET_TIME] < test_start).all()
    assert (prep.labels == "gap").sum() == 3 * 4  # 3 stores x 4 weeks held back


def test_metrics_and_registry():
    assert [m.name for m in metrics_for(F)] == ["rmse", "mae", "smape"]
    assert primary_metric(F).name == "mae"
    assert METRICS["smape"](np.array([100.0, 0.0]), np.array([110.0, 0.0])) == pytest.approx(
        200 * 10 / 210
    )
    assert NULL_MODEL[F] == "naive" and default_models(F)[:2] == ["naive", "drift"]


def test_forecast_run_end_to_end(series, tmp_path):
    cfg = _cfg(tmp_path, series, models=["naive", "hist_gb"])
    naive, gb = run_models(cfg)
    # the null forecasts no change: its out-of-fold prediction is the current value
    prep = prepare(cfg)
    now = prep.df.set_index("id")[now_column(cfg)]
    assert np.allclose(naive.oof["pred"], now.loc[naive.oof["row_id"]].to_numpy())
    assert {"target_time", "store", "y", "pred"} <= set(gb.oof.columns)
    assert gb.metrics["primary"] == "mae" and gb.metrics["skill"]["improvement"] > 0
    assert gb.meta["explain"]["shap"]["units"].startswith("predicted change")
    perm = gb.meta["explain"]["permutation"]
    assert perm  # permutation importance ran with the unshuffled current value added back
    assert reproduce(cfg, gb.run_id)["matches"]
    new = score_new(cfg, gb.run_id, series, check=False).predictions
    last = new[new["date"] == new["date"].max()]
    assert len(last) == 3 and last["forecast_time"].notna().all()
    assert score_test(cfg, gb.run_id)["primary"] == "mae"
