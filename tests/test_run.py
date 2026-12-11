"""End to end: run models, store runs, count trials, reproduce, reload."""

import json

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from dstk.config import Config, load_config
from dstk.demo import diabetes_config, make_diabetes, make_panel
from dstk.run import prepare, reproduce, run_models, select_models
from dstk.sealed import TRAIN
from dstk.store import FILES, RunStore
from tests.conftest import make_cfg


def project(tmp_path, raw: dict, df) -> Config:
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = {**raw, "data": {"path": "data.parquet"}}
    raw.setdefault("run", {})["bootstrap"] = 100
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    return load_config(tmp_path / "config.yaml")


@pytest.fixture
def diabetes(tmp_path):
    raw = diabetes_config("data.parquet")
    raw["models"] = ["mean", "ridge", {"model": "random_forest", "params": {"n_estimators": 30}}]
    return project(tmp_path, raw, make_diabetes())


def test_run_saves_every_file_and_counts_trials(diabetes):
    results = run_models(diabetes)
    store = RunStore.for_config(diabetes)
    assert [r.label for r in results] == ["mean", "ridge", "random_forest"]
    assert store.n_trials() == 3
    for r in results:
        for f in (*FILES, "model.joblib"):
            assert (r.path / f).exists(), f
        assert r.meta["trials_at_run"] == results.index(r) + 1
        assert json.loads((r.path / "metrics.json").read_text())["primary"] == "rmse"
    ridge = results[1]
    assert ridge.metrics["skill"]["z"] > 3
    assert ridge.metrics["scores"]["rmse"]["value"] < results[0].metrics["scores"]["rmse"]["value"]
    assert np.isnan(results[0].metrics["skill"]["z"] or np.nan)  # the null model vs itself


def test_oof_covers_train_rows_only(diabetes):
    prep = prepare(diabetes)
    (r,) = run_models(diabetes, ["ridge"])
    train_ids = set(prep.df.loc[prep.labels == TRAIN, "id"])
    assert set(r.oof["row_id"]) == train_ids  # every train row once, no test rows
    assert r.oof["row_id"].is_unique


def test_leaderboard_ranks_runs_and_applies_the_hurdle(diabetes):
    run_models(diabetes)
    board = RunStore.for_config(diabetes).leaderboard()
    assert board["model"].iloc[0] == "ridge"  # lowest rmse first
    assert board["rmse"].is_monotonic_increasing
    assert bool(board.set_index("model").loc["ridge", "beats_luck"])
    assert not bool(board.set_index("model").loc["mean", "beats_luck"])


def test_reproduce_matches_and_is_not_a_trial(diabetes):
    (r,) = run_models(diabetes, ["ridge"])
    store = RunStore.for_config(diabetes)
    check = reproduce(diabetes, r.run_id)
    assert check["matches"] and check["max_abs_pred_diff"] == 0
    assert store.n_trials() == 1
    assert store.meta(check["check"])["kind"] == "check"
    assert len(store.leaderboard()) == 1
    assert len(store.leaderboard(include_checks=True)) == 2


def test_reproduce_notices_changed_data(diabetes, tmp_path):
    (r,) = run_models(diabetes, ["ridge"])
    df = make_diabetes()
    df["target"] = df["target"] * 1.01
    df.to_parquet(tmp_path / "data.parquet", index=False)
    check = reproduce(diabetes, r.run_id)
    assert not check["matches"] and not check["data_same"]


def test_saved_model_reloads_and_scores_new_rows(diabetes):
    (r,) = run_models(diabetes, ["ridge"])
    bundle = RunStore.for_config(diabetes).load_model(r.run_id)
    new = make_diabetes().iloc[:5]
    pred = bundle["pipeline"].predict(new[bundle["features"]])
    assert pred.shape == (5,) and bundle["task"] == "regression"


def test_no_model_saved_when_disabled(tmp_path):
    raw = diabetes_config("data.parquet") | {"run": {"save_model": False}}
    cfg = project(tmp_path, raw, make_diabetes())
    (r,) = run_models(cfg, ["ridge"])
    assert not (r.path / "model.joblib").exists()
    with pytest.raises(FileNotFoundError, match="no saved model"):
        RunStore.for_config(cfg).load_model(r.run_id)


def test_walk_forward_run_with_features_and_preprocess_override(tmp_path):
    raw = {
        "project": {"name": "panel"},
        "task": "regression",
        "dataset": {
            "row_id": "id",
            "time": "date",
            "group": "group",
            "target": "target",
            "split": "split",
        },
        "features": {"transforms": [{"column": "x1", "ops": ["lag_1"]}]},
        "validation": {"period": "quarter", "horizon": "1W"},
        "models": [
            "ridge",
            {
                "model": "hist_gb",
                "name": "hgb_nan",
                "params": {"max_iter": 30},
                "preprocess": {"numeric": {"impute": "none", "scale": "none"}},
            },
        ],
    }
    cfg = project(tmp_path, raw, make_panel())
    ridge, hgb = run_models(cfg)
    assert "x1_lag_1" in ridge.meta["features"]
    assert ridge.meta["validation"] == "walk_forward"
    assert ridge.metrics["bootstrap"]["clusters"] == "date"
    assert set(ridge.oof["fold"]) == {"2023Q2", "2023Q3", "2023Q4"}
    assert ridge.metrics["scores"]["r2"]["value"] > 0.7
    assert hgb.meta["preprocess_override"]["numeric"]["impute"] == "none"
    assert np.isfinite(hgb.oof["pred"]).all()


def test_rows_without_a_target_are_skipped(tmp_path):
    df = make_diabetes()
    df.loc[:9, "target"] = np.nan
    cfg = project(tmp_path, diabetes_config("data.parquet"), df)
    (r,) = run_models(cfg, ["ridge"])
    assert r.oof["y"].notna().all()


def test_model_selection_fails_before_fitting(diabetes):
    with pytest.raises(KeyError, match="unknown model"):
        select_models(diabetes, ["ridge", "magic"])
    assert [e.label for e in select_models(diabetes, ["random_forest"])] == ["random_forest"]
    assert select_models(diabetes, ["random_forest"])[0].params == {"n_estimators": 30}


def test_duplicate_model_names_rejected():
    with pytest.raises(ValidationError, match="same name"):
        make_cfg(models=["ridge", "ridge"])
    cfg = make_cfg(
        models=["ridge", {"model": "ridge", "name": "ridge_strong", "params": {"alpha": 10}}]
    )
    assert [m.label for m in cfg.models] == ["ridge", "ridge_strong"]
