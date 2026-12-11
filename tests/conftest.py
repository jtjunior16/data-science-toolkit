import pandas as pd
import pytest

from dstk.config import Config
from dstk.demo import demo_config, make_tabular


def make_cfg(task="regression", path="data.parquet", **overrides) -> Config:
    raw = demo_config(task, path)
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(raw.get(section), dict):
            raw[section] = {**raw[section], **values}
        else:
            raw[section] = values
    return Config.model_validate(raw)


@pytest.fixture
def reg_df() -> pd.DataFrame:
    return make_tabular("regression", seed=1)


@pytest.fixture
def bin_df() -> pd.DataFrame:
    return make_tabular("binary", seed=2)
