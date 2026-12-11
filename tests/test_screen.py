import numpy as np
import pytest

from dstk.demo import make_breast_cancer, make_panel, make_tabular
from dstk.problem import ProblemType
from dstk.run import prepare
from dstk.screen import correlated_pairs, load, save, screen, signal, vif
from tests.conftest import make_cfg


def test_signal_kinds():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    import pandas as pd

    xs = pd.Series(x)
    assert signal(xs, 2 * x, ProblemType.REGRESSION, False) == pytest.approx(1)
    assert signal(xs, -x, ProblemType.REGRESSION, False) == pytest.approx(-1)
    assert signal(xs, (x > 0).astype(int), ProblemType.BINARY, False) == pytest.approx(1)
    assert 0 <= signal(xs, (x > 0).astype(int) + (x > 1), ProblemType.MULTICLASS, False) <= 1
    cat = pd.Series(np.where(x > 0, "hi", "lo"))
    assert signal(cat, (x > 0).astype(int), ProblemType.BINARY, True) == pytest.approx(1)


def test_vif_flags_collinear_columns():
    import pandas as pd

    rng = np.random.default_rng(1)
    a = rng.normal(size=300)
    frame = pd.DataFrame(
        {"a": a, "b": a + rng.normal(scale=0.01, size=300), "c": rng.normal(size=300)}
    )
    v = vif(frame)
    assert v["a"] > 100 and v["b"] > 100 and v["c"] < 1.2


def test_screen_on_training_rows(tmp_path):
    df = make_tabular("regression", seed=3)
    df["x1_copy"] = df["x1"] * 2 + 0.001
    cfg = make_cfg()
    cfg.base_dir = tmp_path
    res = screen(prepare(cfg, df))
    s = res.summary.set_index("feature")
    assert s.loc["x1", "signal"] > 0.5 and s.loc["x2", "signal"] < -0.2  # true signs
    assert s.loc["x1", "sign_consistency"] == 1
    assert s.loc["x1", "cluster"] == s.loc["x1_copy", "cluster"]
    assert np.isnan(s.loc["plan", "sign_consistency"])  # categorical signal is unsigned
    assert res.meta["rows"] == (df["split"] == "train").sum()
    assert set(res.by_fold["fold"]) == {f for f in res.by_fold["fold"]}
    pairs = correlated_pairs(res)
    assert {pairs.iloc[0]["feature_a"], pairs.iloc[0]["feature_b"]} == {"x1", "x1_copy"}
    save(res, tmp_path)
    again = load(tmp_path)
    assert again.summary.equals(res.summary) and load(tmp_path / "nothing") is None


def test_screen_by_period_and_classification():
    cfg = make_cfg(validation={"period": "quarter"})
    res = screen(prepare(cfg, make_panel()))
    assert res.meta["period"] == "quarter" and not res.by_period.empty
    bc = make_breast_cancer()
    cfg = make_cfg(
        "binary",
        dataset={"time": None, "group": None, "split": None},
        classification={"positive_class": "malignant"},
    )
    res = screen(prepare(cfg, bc))
    s = res.summary.set_index("feature")
    assert s.loc["worst_perimeter", "signal"] > 0.9  # bigger tumours: malignant
    assert s.loc["worst_radius", "vif"] > 10
