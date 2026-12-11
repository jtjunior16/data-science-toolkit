"""Tuning and ensembles: nested inside folds, recorded in the run, reloadable."""

import numpy as np
import pytest
from pydantic import ValidationError

from dstk.combine import FittedEnsemble, stack_weights
from dstk.config import ModelEntry
from dstk.demo import bundled_config, make_breast_cancer, make_diabetes, make_panel
from dstk.run import prepare, run_models
from dstk.store import RunStore
from tests.conftest import make_cfg
from tests.test_run import project

QUIET = {"shap": "off", "permutation": False}


def _diabetes(tmp_path, models):
    raw = bundled_config("diabetes", "data.parquet") | {"models": models, "explain": QUIET}
    return project(tmp_path, raw, make_diabetes())


def test_tuning_picks_the_better_setting_inside_each_fold(tmp_path):
    cfg = _diabetes(tmp_path, [{"model": "ridge", "name": "tuned", "tune": {"alpha": [1e6, 1.0]}}])
    (r,) = run_models(cfg)
    assert {c["params"]["alpha"] for c in r.meta["chosen_by_fold"]} == {1.0}
    assert r.meta["chosen_final"] == {"params": {"alpha": 1.0}}
    assert len(r.meta["chosen_by_fold"]) == r.meta["n_folds"]


def test_tuning_works_with_walk_forward_inner_folds(tmp_path):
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
        "validation": {"period": "quarter", "inner_splits": 2},
        "explain": QUIET,
        "models": [{"model": "ridge", "tune": True}],
    }
    cfg = project(tmp_path, raw, make_panel())
    (r,) = run_models(cfg)
    assert all("alpha" in c["params"] for c in r.meta["chosen_by_fold"])


def test_mean_ensemble_averages_its_members(tmp_path):
    cfg = _diabetes(
        tmp_path,
        ["ridge", "knn", {"model": "ensemble", "name": "avg", "members": ["ridge", "knn"]}],
    )
    ridge, knn, avg = run_models(cfg)
    expected = (ridge.oof["pred"].to_numpy() + knn.oof["pred"].to_numpy()) / 2
    np.testing.assert_allclose(avg.oof["pred"], expected, rtol=1e-9)
    assert avg.meta["family"] == "ensemble" and avg.meta["members"] == ["ridge", "knn"]
    bundle = RunStore.for_config(cfg).load_model(avg.run_id)
    assert isinstance(bundle["pipeline"], FittedEnsemble)
    pred = bundle["pipeline"].predict(make_diabetes().iloc[:5][bundle["features"]])
    assert pred.shape == (5,)


def test_stack_weights_are_convex_and_ignore_noise():
    cfg = make_cfg(dataset={"time": None, "group": None, "split": None})
    prep = prepare(cfg, make_diabetes().assign(split="train"))
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    w = stack_weights(
        prep, y, {"good": y + rng.normal(scale=0.1, size=500), "noise": rng.normal(size=500)}
    )
    assert sum(w.values()) == pytest.approx(1) and min(w.values()) >= 0
    assert w["good"] > 0.95


def test_stacked_classifier_gives_probabilities(tmp_path):
    raw = bundled_config("breast_cancer", "data.parquet") | {
        "explain": {"shap": "off"},
        "models": [
            {
                "model": "ensemble",
                "name": "stack",
                "method": "stack",
                "members": ["logistic", "knn"],
            }
        ],
    }
    cfg = project(tmp_path, raw, make_breast_cancer())
    (r,) = run_models(cfg)
    assert r.oof["pred"].between(0, 1).all()
    weights = r.meta["chosen_final"]["weights"]
    assert set(weights) == {"logistic", "knn"} and sum(weights.values()) == pytest.approx(1)
    assert r.metrics["scores"]["roc_auc"]["value"] > 0.98
    store = RunStore.for_config(cfg)
    assert store.explanation(r.run_id, "permutation") is not None  # works for ensembles
    assert store.explanation(r.run_id, "shap_values") is None  # SHAP skipped for ensembles


def test_ensemble_and_tune_config_errors(tmp_path):
    with pytest.raises(ValidationError, match="two or more"):
        ModelEntry(model="ensemble", members=["ridge"])
    with pytest.raises(ValidationError, match="go on the members"):
        ModelEntry(model="ensemble", members=["ridge", "knn"], tune=True)
    with pytest.raises(ValidationError, match="only for model: ensemble"):
        ModelEntry(model="ridge", members=["knn"])
    cfg = _diabetes(tmp_path, [{"model": "ensemble", "members": ["ridge", "magic"]}])
    with pytest.raises(KeyError, match="unknown model"):
        run_models(cfg)
    cfg.models = [ModelEntry(model="ols", tune=True)]
    with pytest.raises(ValueError, match="no built-in grid"):
        run_models(cfg)
