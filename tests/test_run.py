"""End to end: run models, store runs, count trials, reproduce, reload."""

import json

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from dstk.config import Config, ModelEntry, load_config
from dstk.demo import diabetes_config, make_diabetes, make_panel
from dstk.run import prepare, reproduce, run_models, select_models
from dstk.sealed import TRAIN
from dstk.store import FILES, RunStore
from tests.conftest import make_cfg


def project(tmp_path, raw: dict, df) -> Config:
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = {**raw, "data": {"path": "data.parquet"}}
    raw.setdefault("run", {})["bootstrap"] = 100
    raw.setdefault("explain", {"repeats": 1, "shap_rows": 20, "background_rows": 10})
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


# --- classification ----------------------------------------------------------------------------
from dstk.demo import bundled_config, make_breast_cancer, make_wine  # noqa: E402
from dstk.run import class_order, encode  # noqa: E402


@pytest.fixture
def cancer(tmp_path):
    raw = bundled_config("breast_cancer", "data.parquet")
    raw["models"] = [
        "majority",
        "logistic",
        {
            "model": "logistic",
            "name": "logistic_bal_cal",
            "classification": {"class_weight": "balanced", "calibrate": "sigmoid"},
        },
    ]
    return project(tmp_path, raw, make_breast_cancer())


def test_binary_run_with_string_labels(cancer):
    majority, logistic, balanced = run_models(cancer)
    assert logistic.metrics["classes"] == ["benign", "malignant"]  # positive class last
    assert logistic.metrics["primary"] == "log_loss"
    oof = logistic.oof
    assert oof["pred"].between(0, 1).all()
    assert set(oof["y_label"]) == {"benign", "malignant"}
    assert (oof["y"] == (oof["y_label"] == "malignant")).all()
    assert logistic.metrics["scores"]["roc_auc"]["value"] > 0.98
    assert logistic.metrics["skill"]["z"] > 10
    assert majority.metrics["scores"]["roc_auc"]["value"] == pytest.approx(0.5)
    assert sum(r["count"] for r in logistic.metrics["reliability"]) == len(oof)
    assert balanced.meta["classification"]["calibrate"] == "sigmoid"
    board = RunStore.for_config(cancer).leaderboard()
    assert board["log_loss"].is_monotonic_increasing  # lower is better


def test_saved_classifier_maps_codes_back_to_labels(cancer):
    (r,) = run_models(cancer, ["logistic"])
    bundle = RunStore.for_config(cancer).load_model(r.run_id)
    rows = make_breast_cancer().iloc[:20]
    codes = bundle["pipeline"].predict(rows[bundle["features"]])
    labels = [bundle["classes"][c] for c in codes]
    assert (np.array(labels) == rows["target"].to_numpy()).mean() > 0.9


def test_multiclass_run(tmp_path):
    raw = bundled_config("wine", "data.parquet") | {"models": ["majority", "logistic"]}
    cfg = project(tmp_path, raw, make_wine())
    _, logistic = run_models(cfg)
    cols = [f"p_{c}" for c in logistic.metrics["classes"]]
    assert cols == ["p_class_0", "p_class_1", "p_class_2"]
    assert np.allclose(logistic.oof[cols].sum(axis=1), 1)
    assert logistic.metrics["scores"]["accuracy"]["value"] > 0.9
    assert logistic.metrics["primary"] == "log_loss_mc"


def test_boosting_libraries_take_string_labels(tmp_path):
    pytest.importorskip("xgboost")
    raw = bundled_config("wine", "data.parquet") | {
        "models": [{"model": "xgboost", "params": {"n_estimators": 30}}]
    }
    (r,) = run_models(project(tmp_path, raw, make_wine()))
    assert r.metrics["scores"]["accuracy"]["value"] > 0.85


def test_class_order_and_encoding():
    bin_cfg = make_cfg("binary")
    assert class_order(bin_cfg, pd.Series([1, 0, 1])) == [0, 1]
    assert class_order(bin_cfg, pd.Series(["yes", "no"])) == ["no", "yes"]
    pos = make_cfg("binary", classification={"positive_class": "no"})
    assert class_order(pos, pd.Series(["yes", "no"])) == ["yes", "no"]
    with pytest.raises(ValueError, match="not a training label"):
        class_order(
            make_cfg("binary", classification={"positive_class": "maybe"}), pd.Series(["yes", "no"])
        )
    with pytest.raises(ValueError, match="needs 2 classes"):
        class_order(bin_cfg, pd.Series(["a", "b", "c"]))
    codes = encode(pd.Series(["no", "yes", None, "unseen"]), ["no", "yes"])
    assert codes[:2].tolist() == [0, 1] and np.isnan(codes[2:]).all()


def test_class_weights_on_a_model_without_them_fail_clearly(cancer):
    cancer.classification.class_weight = "balanced"
    with pytest.raises(ValueError, match="use classification.resample"):
        run_models(cancer, ["knn"])


# --- explanations and selection -------------------------------------------------------------
def test_runs_save_explanations(diabetes):
    pytest.importorskip("shap")
    (r,) = run_models(diabetes, ["ridge"])
    store = RunStore.for_config(diabetes)
    perm = store.explanation(r.run_id, "permutation")
    assert set(perm["feature"]) == set(r.meta["features"])
    assert perm["feature"].iloc[0] in {"ltg", "bmi"}  # the known strongest predictors
    assert len(store.explanation(r.run_id, "permutation_by_fold")) == 10 * r.meta["n_folds"]
    assert len(store.explanation(r.run_id, "shap_values")) == 20
    assert r.meta["explain"]["shap"]["method"] == "permutation"
    check = reproduce(diabetes, r.run_id)
    assert store.explanation(check["check"], "permutation") is None  # checks don't explain


def test_explanations_can_be_turned_off(tmp_path):
    raw = diabetes_config("data.parquet") | {"explain": {"permutation": False, "shap": "off"}}
    cfg = project(tmp_path, raw, make_diabetes())
    (r,) = run_models(cfg, ["ridge"])
    assert RunStore.for_config(cfg).explanation(r.run_id, "permutation") is None
    assert r.meta["explain"] == {"permutation": False, "shap": None}


def test_selection_happens_inside_folds(tmp_path):
    raw = diabetes_config("data.parquet") | {
        "models": [{"model": "ridge", "name": "ridge_top3", "select": 3}],
        "explain": {"shap": "off", "permutation": False},
    }
    cfg = project(tmp_path, raw, make_diabetes())
    (r,) = run_models(cfg)
    bundle = RunStore.for_config(cfg).load_model(r.run_id)
    assert len(bundle["pipeline"].named_steps["select"].selected_) == 3
    assert r.metrics["scores"]["rmse"]["value"] < 65


# --- ranking -------------------------------------------------------------------------------------
from dstk.demo import make_ranking_panel, ranking_config  # noqa: E402


@pytest.fixture
def ranking(tmp_path):
    raw = ranking_config("data.parquet") | {"explain": {"shap": "off", "repeats": 1}}
    return project(tmp_path, raw, make_ranking_panel(n_entities=30, n_dates=50))


def test_ranking_run(ranking):
    prep = prepare(ranking)
    assert (prep.rank_groups == prep.df["date"].to_numpy()).all()
    assert prep.train_y.min() > 0 and prep.train_y.max() == 1  # within-date percentiles
    mean, ridge = run_models(ranking, ["mean", "ridge"])
    assert ridge.metrics["primary"] == "ic"
    assert set(ridge.metrics["scores"]) == {"ic", "ic_t", "ic_hit", "ndcg", "spread"}
    assert ridge.metrics["scores"]["ic"]["value"] > 0.15
    assert mean.metrics["scores"]["ic"]["value"] == 0  # constant scores: no information
    assert ridge.metrics["skill"]["null_value"] == 0 and ridge.metrics["skill"]["z"] > 3
    assert ridge.metrics["bootstrap"]["clusters"] == "date"
    board = RunStore.for_config(ranking).leaderboard()
    assert board["model"].iloc[0] == "ridge"  # higher IC first
    perm = RunStore.for_config(ranking).explanation(ridge.run_id, "permutation")
    assert perm["feature"].iloc[0] == "signal"


def test_ranking_raw_target_and_ensembles(ranking):
    ranking.ranking.train_target = "raw"
    assert prepare(ranking).train_y is None
    ranking.models = [
        ModelEntry(model="ridge"),
        ModelEntry(model="knn"),
        ModelEntry(model="ensemble", name="stack", members=["ridge", "knn"], method="stack"),
    ]
    *_, stack = run_models(ranking)
    assert sum(stack.meta["chosen_final"]["weights"].values()) == pytest.approx(1)


def test_ranking_within_must_exist():
    with pytest.raises(ValidationError, match="ranking.within: group needs dataset.group"):
        make_cfg("ranking", dataset={"group": None}, ranking={"within": "group"})
