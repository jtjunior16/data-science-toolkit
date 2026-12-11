"""Saved runs score new data, and the sealed test set exactly once."""

import json

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from dstk.demo import bundled_config, make_breast_cancer, make_diabetes, make_panel
from dstk.run import run_models
from dstk.scoring import score_new, score_test, sealed_test_result
from dstk.sealed import SealedTestAlreadyOpened
from tests.test_run import project


@pytest.fixture
def cancer(tmp_path):
    raw = bundled_config("breast_cancer", "data.parquet") | {
        "models": ["logistic"],
        "explain": {"shap": "off", "permutation": False},
    }
    cfg = project(tmp_path, raw, make_breast_cancer())
    (r,) = run_models(cfg)
    return cfg, r


def test_score_new_rows(cancer):
    cfg, r = cancer
    new = make_breast_cancer().drop(columns="target").iloc[:30]
    res = score_new(cfg, r.run_id, new)
    p = res.predictions
    assert list(p.columns) == ["id", "pred", "pred_label"] and len(p) == 30
    assert p["pred"].between(0, 1).all()
    assert set(p["pred_label"]) <= {"benign", "malignant"}
    assert res.checks is not None and not res.checks.by_check("unknown_categories")


def test_score_new_reports_drift(cancer):
    cfg, r = cancer
    new = make_breast_cancer().drop(columns="target")
    new["worst_area"] *= 3
    res = score_new(cfg, r.run_id, new)
    assert any(f.column == "worst_area" for f in res.checks.by_check("drift"))


def test_score_new_needs_the_model_features(cancer):
    cfg, r = cancer
    with pytest.raises(ValueError, match="lacks features"):
        score_new(cfg, r.run_id, make_breast_cancer().drop(columns=["target", "worst_area"]))


def test_point_in_time_features_use_history_with_since(tmp_path):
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
        "validation": {"period": "quarter"},
        "explain": {"shap": "off", "permutation": False},
        "models": ["ridge"],
    }
    df = make_panel()
    cfg = project(tmp_path, raw, df)
    (r,) = run_models(cfg)
    since = "2024-01-01"
    res = score_new(cfg, r.run_id, df.drop(columns="target"), since=since, check=False)
    p = res.predictions
    assert (p["date"] >= since).all() and len(p) == (df["date"] >= since).sum()
    assert p["pred"].notna().all()  # lags came from the history before `since`


def test_sealed_test_is_scored_once(cancer):
    cfg, r = cancer
    assert sealed_test_result(cfg) is None
    result = score_test(cfg, r.run_id, note="best cross-validated log loss")
    assert result["n_test"] == round(569 * 0.2) and result["primary"] == "log_loss"
    assert result["scores"]["roc_auc"]["value"] > 0.95
    assert result["skill"]["z"] > 3
    assert sealed_test_result(cfg)["run"] == r.run_id
    with pytest.raises(SealedTestAlreadyOpened):
        score_test(cfg, r.run_id)


def test_sealed_test_refuses_changed_data_before_opening(tmp_path):
    raw = bundled_config("diabetes", "data.parquet") | {
        "models": ["ridge"],
        "explain": {"shap": "off", "permutation": False},
    }
    cfg = project(tmp_path, raw, make_diabetes())
    (r,) = run_models(cfg)
    changed = make_diabetes()
    changed["bmi"] = changed["bmi"] * 1.01
    changed.to_parquet(tmp_path / "data.parquet", index=False)
    with pytest.raises(ValueError, match="data changed"):
        score_test(cfg, r.run_id)
    assert (
        sealed_test_result(cfg) is None
        and not (tmp_path / "runs" / "_test" / "opened.json").exists()
    )


def _integrity_script():
    import os

    os.environ["DSTK_PAGE"] = "integrity"
    from dstk.dashboard.app import run_page

    run_page("integrity")


def test_integrity_page_shows_the_test_result(cancer, monkeypatch):
    cfg, r = cancer
    score_test(cfg, r.run_id)
    monkeypatch.setenv("DSTK_CONFIG", str(cfg.base_dir / "config.yaml"))
    at = AppTest.from_function(_integrity_script, default_timeout=120).run()
    assert not at.exception
    assert any("Sealed test result" in s.value for s in at.subheader)
    saved = json.loads((cfg.base_dir / "runs" / "_test" / "result.json").read_text())
    assert np.isfinite(saved["scores"]["log_loss"]["value"])
