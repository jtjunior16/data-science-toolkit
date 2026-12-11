"""Ordinal and multi-label tasks: metrics, models, config, and runs end to end."""

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from dstk.config import load_config
from dstk.demo import demo_config, make_multilabel, make_tabular, multilabel_config
from dstk.metrics import METRICS, metrics_for, per_label, primary_metric
from dstk.models import NULL_MODEL, default_models, make_estimator, models_for
from dstk.models.multilabel import PerLabel
from dstk.models.ordinal import CumulativeOrdinal, RegressionOrdinal, _from_exceed
from dstk.problem import ProblemType
from dstk.run import class_order, prepare, reproduce, run_models
from dstk.scoring import score_new, score_test
from dstk.splits import resolve_method
from dstk.store import RunStore
from tests.conftest import make_cfg

ORD, ML = ProblemType.ORDINAL, ProblemType.MULTILABEL


# --- ordinal metrics ---------------------------------------------------------------------------
def test_rps_by_hand():
    y = np.array([0, 2])
    p = np.array([[0.5, 0.5, 0.0], [0.0, 0.5, 0.5]])
    # row 1: cdf (0.5, 1.0) vs observed (1, 1): (0.25 + 0) / 2; row 2: (0, 0.5) vs (0, 0): 0.25/2
    assert METRICS["rps"](y, p) == pytest.approx((0.125 + 0.125) / 2)
    perfect = np.eye(3)[[0, 1, 2]]
    assert METRICS["rps"](np.array([0, 1, 2]), perfect) == 0


def test_rps_charges_far_misses_more():
    y = np.array([0])
    near, far = np.array([[0.0, 1.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0, 1.0]])
    assert METRICS["rps"](y, far) > METRICS["rps"](y, near)
    assert METRICS["mae_ordinal"](y, far) == 3 and METRICS["mae_ordinal"](y, near) == 1


def test_qwk():
    y = np.array([0, 1, 2, 3, 0, 1, 2, 3])
    assert METRICS["qwk"](y, np.eye(4)[y]) == pytest.approx(1)
    reverse = np.eye(4)[3 - y]
    assert METRICS["qwk"](y, reverse) < 0


def test_ordinal_metric_set_and_primary():
    names = [m.name for m in metrics_for(ORD)]
    assert names[:3] == ["rps", "mae_ordinal", "qwk"] and "log_loss_mc" in names
    assert "roc_auc_ovr" not in names  # one-vs-rest ignores the order
    assert primary_metric(ORD).name == "rps"


# --- multi-label metrics -----------------------------------------------------------------------
def test_multilabel_metrics_by_hand():
    y = np.array([[1, 0], [0, 1], [1, 1]])
    p = np.array([[0.9, 0.2], [0.4, 0.6], [0.6, 0.3]])
    m = {k: METRICS[k](y, p) for k in ("hamming", "subset_accuracy", "f1_micro", "brier_ml")}
    # calls at 0.5: [1,0], [0,1], [1,0] -> one wrong pair of six; two rows exactly right
    assert m["hamming"] == pytest.approx(1 / 6)
    assert m["subset_accuracy"] == pytest.approx(2 / 3)
    assert m["f1_micro"] == pytest.approx(2 * 3 / (3 + 4))
    assert m["brier_ml"] == pytest.approx(np.mean((p - y) ** 2))
    rows = per_label(y, p, ["a", "b"])
    assert [r["label"] for r in rows] == ["a", "b"] and rows[0]["prevalence"] == pytest.approx(
        2 / 3
    )
    assert primary_metric(ML).name == "log_loss_ml"


# --- models ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ordinal_xy():
    df = make_tabular("ordinal", n=600, seed=2)
    X = df[["x1", "x2", "x4"]]
    return X, df["target"].to_numpy() - 1  # codes 0..4


def test_from_exceed_repairs_and_sums_to_one():
    exceed = np.array([[0.8, 0.9, 0.2], [0.5, 0.3, 0.1]])  # row 1 not decreasing
    p = _from_exceed(exceed)
    assert np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
    assert np.allclose(p[1], [0.5, 0.2, 0.2, 0.1])


@pytest.mark.parametrize("name", ["logistic", "ridge", "random_forest"])
def test_ordinal_models_give_ordered_probabilities(ordinal_xy, name):
    X, y = ordinal_xy
    params = {"n_estimators": 30} if name == "random_forest" else {}
    m = make_estimator(name, ORD, params)
    assert isinstance(m, RegressionOrdinal if name == "ridge" else CumulativeOrdinal)
    p = m.fit(X.iloc[:450], y[:450]).predict_proba(X.iloc[450:])
    assert p.shape == (150, 5) and np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
    expected = p @ np.arange(5)
    assert np.corrcoef(expected, y[450:])[0, 1] > 0.6


def test_multilabel_model_one_column_per_label():
    df = make_multilabel(n=300)
    X, Y = df[[f"f{i}" for i in range(1, 11)]], df.filter(like="tag_").to_numpy()
    Y[:, 3] = 1  # a label constant in training predicts its constant
    m = make_estimator("logistic", ML)
    assert isinstance(m, PerLabel)
    p = m.fit(X, Y).predict_proba(X)
    assert p.shape == (300, 4) and np.allclose(p[:, 3], 1)
    assert (m.predict(X) == (p >= 0.5)).all()


def test_registry_for_ordinal_and_multilabel():
    assert NULL_MODEL[ORD] == NULL_MODEL[ML] == "majority"
    assert default_models(ORD)[0] == default_models(ML)[0] == "majority"
    assert "ridge" in models_for(ORD) and "ridge" not in models_for(ML)  # regressor-only


# --- config, classes and splits ------------------------------------------------------------------
def test_ordinal_order_from_config_and_default():
    cfg = make_cfg("ordinal")
    assert class_order(cfg, pd.Series([3, 1, 10, 2])) == [1, 2, 3, 10]  # numeric, not text
    cfg = make_cfg("ordinal", ordinal={"order": ["low", "mid", "high"]})
    assert class_order(cfg, pd.Series(["mid", "high", "low"])) == ["low", "mid", "high"]
    with pytest.raises(ValueError, match="lacks training labels"):
        class_order(cfg, pd.Series(["low", "extreme", "mid"]))
    with pytest.raises(ValueError, match="3\\+ classes"):
        class_order(make_cfg("ordinal"), pd.Series([1, 2]))


def test_default_validation_for_the_new_tasks():
    assert resolve_method(make_cfg("ordinal", dataset={"time": None, "group": None})) == (
        "stratified"
    )
    ml = multilabel_config("data.parquet")
    from dstk.config import Config

    assert resolve_method(Config.model_validate(ml)) == "random"


def test_imbalance_settings_are_refused_for_ordinal(tmp_path):
    cfg = _project(tmp_path, demo_config("ordinal", "data.parquet"), make_tabular("ordinal"))
    cfg.classification.class_weight = "balanced"
    with pytest.raises(ValueError, match="binary and multiclass"):
        run_models(cfg, ["logistic"])


def test_multilabel_targets_must_be_listed():
    with pytest.raises(ValidationError, match="only a multilabel task"):
        make_cfg("binary", dataset={"target": ["a", "b"]})


# --- runs ----------------------------------------------------------------------------------------
def _project(tmp_path, raw, df):
    df.to_parquet(tmp_path / "data.parquet", index=False)
    raw = {**raw, "data": {"path": "data.parquet"}, "run": {"bootstrap": 100}}
    raw.setdefault("explain", {"repeats": 1, "shap_rows": 20, "background_rows": 10})
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    return load_config(tmp_path / "config.yaml")


def test_ordinal_run_end_to_end(tmp_path):
    raw = demo_config("ordinal", "data.parquet") | {
        "models": ["majority", "ridge", {"model": "random_forest", "params": {"n_estimators": 30}}]
    }
    cfg = _project(tmp_path, raw, make_tabular("ordinal"))
    majority, ridge, forest = run_models(cfg)
    assert ridge.metrics["classes"] == [1, 2, 3, 4, 5]
    assert {f"p_{c}" for c in range(1, 6)} <= set(ridge.oof.columns)
    assert ridge.metrics["primary"] == "rps" and ridge.metrics["skill"]["z"] > 3
    assert ridge.metrics["scores"]["qwk"]["value"] > 0.6
    assert majority.metrics["scores"]["qwk"]["value"] == pytest.approx(0, abs=0.05)
    assert ridge.meta["explain"]["shap"]["units"] == "probability of each class"
    # the forest either gets exact tree SHAP or a recorded reason, never minutes of SHAP
    ex = forest.meta["explain"]
    assert ex["shap"] is not None or "shap_skipped" in ex
    assert reproduce(cfg, ridge.run_id)["matches"]
    pred = score_new(cfg, ridge.run_id, make_tabular("ordinal").head(5), check=False).predictions
    assert set(pred["pred_label"]) <= {1, 2, 3, 4, 5}
    assert score_test(cfg, ridge.run_id)["primary"] == "rps"


def test_multilabel_run_end_to_end(tmp_path):
    raw = multilabel_config("data.parquet") | {
        "models": [
            "majority",
            "logistic",
            # enough trees that float32 split rounding can't break tree SHAP's additivity check
            {"model": "random_forest", "params": {"n_estimators": 200}},
            {"model": "ensemble", "name": "avg", "members": ["logistic", "random_forest"]},
            {"model": "logistic", "name": "picked", "select": 5},
        ]
    }
    cfg = _project(tmp_path, raw, make_multilabel(n=300))
    prep = prepare(cfg)
    assert prep.multilabel == ["tag_a", "tag_b", "tag_c", "tag_d"]
    majority, logistic, forest, avg, picked = run_models(cfg)
    cols = set(logistic.oof.columns)
    assert {"y_tag_a", "p_tag_a", "y_tag_d", "p_tag_d"} <= cols and "y" not in cols
    assert logistic.metrics["primary"] == "log_loss_ml" and logistic.metrics["skill"]["z"] > 3
    assert [r["label"] for r in logistic.metrics["per_label"]] == prep.multilabel
    assert all(r["roc_auc"] > 0.6 for r in logistic.metrics["per_label"])
    assert sum(avg.meta["chosen_final"]["weights"].values()) == pytest.approx(1)
    assert forest.meta["explain"]["shap"]["method"] == "tree"  # exact, one forest per tag
    store = RunStore.for_config(cfg)
    values = store.explanation(forest.run_id, "shap_values")
    assert set(values["class"]) == set(prep.multilabel)
    bundle = store.load_model(picked.run_id)
    assert len(bundle["pipeline"].named_steps["select"].selected_) == 5
    assert reproduce(cfg, logistic.run_id)["matches"]
    pred = score_new(cfg, logistic.run_id, make_multilabel(n=300).head(4), check=False)
    assert {"p_tag_a", "p_tag_d", "pred_labels"} <= set(pred.predictions.columns)
    result = score_test(cfg, logistic.run_id)
    assert result["primary"] == "log_loss_ml"


def test_screening_multilabel(tmp_path):
    from dstk.screen import screen

    cfg = _project(tmp_path, multilabel_config("data.parquet"), make_multilabel(n=300))
    res = screen(prepare(cfg))
    assert res.meta["signal_kinds"]["numeric"].startswith("mean |2*AUC - 1|")
    assert res.summary["signal"].notna().all()
