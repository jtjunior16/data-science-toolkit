import pytest
import yaml
from pydantic import ValidationError

from dstk.config import Config, load_config
from dstk.problem import ProblemType
from tests.conftest import make_cfg


def test_load_config_resolves_paths_against_its_folder(tmp_path):
    raw = make_cfg().model_dump(exclude={"base_dir"}, mode="json")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(raw))
    cfg = load_config(tmp_path / "cfg.yaml")
    assert cfg.task is ProblemType.REGRESSION
    assert cfg.resolve("data.parquet") == tmp_path.resolve() / "data.parquet"


def test_task_is_case_insensitive():
    assert make_cfg(task="regression", dataset={"target": "target"}).task == "regression"
    raw = make_cfg().model_dump(exclude={"base_dir"})
    raw["task"] = "BINARY"
    assert Config.model_validate(raw).task is ProblemType.BINARY


def test_unknown_keys_are_rejected():
    with pytest.raises(ValidationError, match="extra"):
        make_cfg(dataset={"targt": "y"})


@pytest.mark.parametrize(
    "task, dataset, message",
    [
        ("regression", {"target": None}, "needs dataset.target"),
        ("binary", {"target": ["a", "b"]}, "only a multilabel"),
        ("survival", {"event": None}, "needs dataset.event"),
        ("forecast", {"time": None}, "needs dataset.time"),
        ("ranking", {"time": None, "group": None}, "rank within"),
        ("regression", {"features": ["x1", "target"]}, "both features and roles"),
    ],
)
def test_task_requirements(task, dataset, message):
    with pytest.raises(ValidationError, match=message):
        make_cfg(task=task, dataset=dataset)


def test_unsupervised_needs_no_target():
    cfg = make_cfg(task="clustering", dataset={"target": None})
    assert not cfg.task.supervised and cfg.dataset.targets == []


def test_data_source_needs_exactly_one():
    with pytest.raises(ValidationError, match="exactly one of path or sql"):
        make_cfg(data={"path": "a.csv", "sql": {"query": "select 1"}})
    with pytest.raises(ValidationError, match="must be .parquet or .csv"):
        make_cfg(data={"path": "a.xlsx"})
    with pytest.raises(ValidationError, match="exactly one of query or query_file"):
        make_cfg(data={"path": None, "sql": {}})


def test_feature_and_categorical_inference(reg_df):
    spec = make_cfg().dataset
    assert spec.feature_columns(reg_df) == ["plan", "x1", "x2", "x3", "x4"]
    assert spec.categorical_columns(reg_df) == ["plan"]
    spec = make_cfg(dataset={"features": ["x1", "x4"], "categorical": ["x4"]}).dataset
    assert spec.feature_columns(reg_df) == ["x1", "x4"]
    assert spec.categorical_columns(reg_df) == ["x4"]


def test_yaml_on_off_for_shap(tmp_path):
    """YAML reads a bare off as false; the config still means "off"."""
    raw = make_cfg().model_dump(exclude={"base_dir", "explain"}, mode="json")
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(raw) + "explain:\n  shap: off\n")
    assert load_config(tmp_path / "c.yaml").explain.shap == "off"
