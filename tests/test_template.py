"""`data-science-toolkit new`: generated projects load, and demo projects run end to end."""

import pytest
import yaml

from dstk.cli import main
from dstk.config import load_config
from dstk.problem import ProblemType
from dstk.run import run_models
from dstk.template import new_project

FILES = {
    "config.yaml",
    "features.py",
    "docs/decisions.md",
    "README.md",
    ".gitignore",
    "pyproject.toml",
}


@pytest.mark.parametrize("task", [t.value for t in ProblemType])
def test_every_task_gets_a_loadable_skeleton(tmp_path, task):
    written = new_project(tmp_path / f"p_{task}", task)
    rel = {p.relative_to(tmp_path / f"p_{task}").as_posix() for p in written}
    assert rel == FILES
    cfg = load_config(tmp_path / f"p_{task}" / "config.yaml")
    assert cfg.task.value == task and cfg.features.modules == ["features.py"]


def _fast(root):
    path = root / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["run"] = {"bootstrap": 30}
    cfg["explain"] = {"shap": "off", "repeats": 1}
    path.write_text(yaml.safe_dump(cfg))
    return load_config(path)


@pytest.mark.parametrize("task", ["regression", "multilabel", "forecast", "survival", "clustering"])
def test_demo_projects_run_end_to_end(tmp_path, task):
    root = tmp_path / task
    new_project(root, task, demo=True)
    cfg = _fast(root)
    results = run_models(cfg)
    assert len(results) >= 2
    best = results[1:]  # the null model comes first; the real models should beat it
    assert any(r.metrics["skill"]["improvement"] > 0 for r in best)


def test_feature_stub_registers_and_builds(tmp_path):
    root = tmp_path / "proj"
    new_project(root, "regression", demo=True)
    path = root / "config.yaml"
    cfg = yaml.safe_load(path.read_text())
    cfg["features"]["build"] = {
        "bmi_per_age": {"fn": "per_unit", "params": {"num": "bmi", "den": "age"}}
    }
    path.write_text(yaml.safe_dump(cfg))
    from dstk.features import build_features
    from dstk.loaders import load_data

    c = load_config(path)
    built, new = build_features(load_data(c), c)
    assert new == ["bmi_per_age"] and built["bmi_per_age"].notna().any()


def test_refuses_a_folder_that_isnt_empty(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "keep.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="isn't empty"):
        new_project(tmp_path / "x", "binary")
    assert new_project(tmp_path / "x", "binary", force=True)


def test_cli_new(tmp_path, capsys):
    assert main(["new", str(tmp_path / "cli_proj"), "--task", "anomaly", "--demo"]) == 0
    out = capsys.readouterr().out
    assert "created" in out and "data/demo.parquet" in out
    assert (tmp_path / "cli_proj" / "pyproject.toml").read_text().count("data-science-toolkit")
