"""The worked examples run."""

import importlib.util
from pathlib import Path

import pytest
import yaml

from dstk.config import load_config
from dstk.demo import bundled_config, make_diabetes
from dstk.store import RunStore

ROOT = Path(__file__).resolve().parents[1]


def test_optuna_example_counts_every_trial(tmp_path):
    pytest.importorskip("optuna")
    make_diabetes().to_parquet(tmp_path / "data.parquet", index=False)
    raw = bundled_config("diabetes", "data.parquet") | {"run": {"bootstrap": 20}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(raw))
    spec = importlib.util.spec_from_file_location(
        "optuna_search", ROOT / "examples" / "optuna_search.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    study = mod.main([str(tmp_path / "config.yaml"), "--trials", "3"])
    assert len(study.trials) == 3
    store = RunStore.for_config(load_config(tmp_path / "config.yaml"))
    assert store.n_trials() == 3
