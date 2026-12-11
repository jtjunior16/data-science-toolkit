"""End to end: write a demo dataset with the CLI, then check it with the CLI."""

import pytest

from dstk.cli import main


@pytest.mark.parametrize("task", ["regression", "binary", "multiclass"])
def test_demo_then_check_passes(tmp_path, capsys, task):
    out = tmp_path / f"{task}.parquet"
    assert main(["demo", task, str(out)]) == 0
    assert main(["check", str(out.with_suffix(".yaml")), "--strict"]) == 0
    assert "0 error(s), 0 warning(s)" in capsys.readouterr().out


def test_check_with_leak_warns_and_strict_fails(tmp_path, capsys):
    out = tmp_path / "leak.csv"
    main(["demo", "regression", str(out), "--leak"])
    cfg = str(out.with_suffix(".yaml"))
    assert main(["check", cfg]) == 0
    assert "leakage [leaky]" in capsys.readouterr().out
    assert main(["check", cfg, "--strict"]) == 1


def test_check_fails_on_errors_and_bad_config(tmp_path, capsys):
    out = tmp_path / "d.parquet"
    main(["demo", "binary", str(out)])
    cfg = out.with_suffix(".yaml")
    cfg.write_text(cfg.read_text().replace("task: binary", "task: multiclass"))
    assert main(["check", str(cfg)]) == 1
    cfg.write_text(cfg.read_text().replace("row_id", "rowid"))
    assert main(["check", str(cfg)]) == 2
    assert "error:" in capsys.readouterr().err


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.startswith("dstk ")


FEATURES = """
features:
  modules: [feats.py]
  build:
    mom: {fn: momentum, params: {k: [1, 4]}}
  transforms:
    - {column: x3, ops: [ffill, log, mean_4]}
    - {column: x1, ops: [rank], by: date}
"""
FEATS = """
from dstk.features import feature

@feature()
def momentum(df, ctx, col="x1", k=1):
    return df[col] - ctx.groupby(df[col]).shift(k)

@feature()
def peek(df, ctx):
    return ctx.groupby(df["x1"]).shift(-1)
"""


def test_features_builds_and_passes_leakage_test(tmp_path, capsys):
    import pandas as pd

    data = tmp_path / "panel.parquet"
    assert main(["demo", "panel", str(data)]) == 0
    cfg = data.with_suffix(".yaml")
    cfg.write_text(cfg.read_text() + FEATURES)
    (tmp_path / "feats.py").write_text(FEATS)
    out = tmp_path / "built.parquet"
    assert main(["features", str(cfg), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "4 feature(s) built" in text and "LEAK" not in text
    assert {"mom_1", "mom_4", "x3_ffill_log_mean_4", "x1_rank_by_date"} <= set(
        pd.read_parquet(out).columns
    )


def test_features_exits_1_on_a_leak(tmp_path, capsys):
    data = tmp_path / "panel.parquet"
    main(["demo", "panel", str(data)])
    cfg = data.with_suffix(".yaml")
    cfg.write_text(
        cfg.read_text() + "features:\n  modules: [feats.py]\n  build:\n    p: {fn: peek}\n"
    )
    (tmp_path / "feats.py").write_text(FEATS.replace("def momentum", "def momentum2"))
    assert main(["features", str(cfg)]) == 1
    assert "LEAK p" in capsys.readouterr().out


def test_folds_shows_test_set_and_folds(tmp_path, capsys):
    data = tmp_path / "r.parquet"
    main(["demo", "regression", str(data)])
    cfg = data.with_suffix(".yaml")
    cfg.write_text(cfg.read_text() + "validation:\n  period: quarter\n  horizon: 4W\n")
    assert main(["folds", str(cfg)]) == 0
    out = capsys.readouterr().out
    assert "walk_forward validation, 6 fold(s)" in out
    assert "126 test (sealed)" in out and "gap" in out and "2023Q1" in out


def test_folds_reports_bad_settings(tmp_path, capsys):
    data = tmp_path / "r.parquet"
    main(["demo", "regression", str(data)])
    cfg = data.with_suffix(".yaml")
    cfg.write_text(cfg.read_text() + "validation:\n  method: group\n")
    assert main(["folds", str(cfg)]) == 2
    assert "4 groups can't make 5" in capsys.readouterr().err


def test_run_runs_and_reproduce(tmp_path, capsys):
    import yaml

    data = tmp_path / "diabetes.parquet"
    assert main(["demo", "diabetes", str(data)]) == 0
    cfg = data.with_suffix(".yaml")
    raw = yaml.safe_load(cfg.read_text())
    raw["run"] = {"bootstrap": 50}
    cfg.write_text(yaml.safe_dump(raw))
    assert main(["run", str(cfg), "--models", "mean,ridge"]) == 0
    out = capsys.readouterr().out
    assert "2 run(s)" in out and "2 trial(s) so far" in out
    assert main(["runs", str(cfg)]) == 0
    board = capsys.readouterr().out
    assert board.index("ridge") < board.index("mean") and "yes" in board
    run_id = next(p.name for p in (tmp_path / "runs").iterdir() if p.name.endswith("-ridge"))
    assert main(["run", str(cfg), "--reproduce", run_id]) == 0
    assert "MATCHES" in capsys.readouterr().out
    assert main(["run", str(cfg), "--models", "magic"]) == 2


def test_classification_demo_runs(tmp_path, capsys):
    import yaml

    for name in ("breast_cancer", "wine"):
        data = tmp_path / name / f"{name}.parquet"
        assert main(["demo", name, str(data)]) == 0
        cfg = data.with_suffix(".yaml")
        raw = yaml.safe_load(cfg.read_text())
        raw["run"] = {"bootstrap": 50}
        cfg.write_text(yaml.safe_dump(raw))
        assert main(["check", str(cfg), "--strict"]) == 0
        assert main(["run", str(cfg), "--models", "majority,logistic"]) == 0
    out = capsys.readouterr().out
    assert "log_loss" in out and "log_loss_mc" in out


def test_screen_saves_and_warns_about_lookahead(tmp_path, capsys):
    data = tmp_path / "bc.parquet"
    main(["demo", "breast_cancer", str(data)])
    assert main(["screen", str(data.with_suffix(".yaml")), "--top", "5"]) == 0
    out = capsys.readouterr().out
    assert "30 features screened" in out and "worst_perimeter" in out
    assert "mild lookahead" in out and (tmp_path / "runs" / "_screen" / "screen.json").exists()


def test_score_and_test_commands(tmp_path, capsys):
    import yaml

    data = tmp_path / "bc.parquet"
    main(["demo", "breast_cancer", str(data)])
    cfg = data.with_suffix(".yaml")
    raw = yaml.safe_load(cfg.read_text()) | {"explain": {"shap": "off"}, "run": {"bootstrap": 50}}
    cfg.write_text(yaml.safe_dump(raw))
    main(["run", str(cfg), "--models", "logistic"])
    run_id = next(p.name for p in (tmp_path / "runs").iterdir() if p.name.endswith("logistic"))
    out = tmp_path / "preds.csv"
    assert main(["score", str(cfg), run_id, "--out", str(out)]) == 0 and out.exists()
    capsys.readouterr()
    assert main(["test", str(cfg), run_id]) == 1  # needs --yes
    assert "can be done once" in capsys.readouterr().out
    assert main(["test", str(cfg), run_id, "--yes"]) == 0
    assert "now opened for good" in capsys.readouterr().out
    assert main(["test", str(cfg), run_id, "--yes"]) == 1
