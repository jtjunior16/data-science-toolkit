import builtins

import pandas as pd
import pytest
import sqlalchemy as sa

from dstk._optional import require
from dstk.loaders import load_data
from tests.conftest import make_cfg


def _cfg_at(tmp_path, **data):
    cfg = make_cfg(data=data)
    cfg.base_dir = tmp_path
    return cfg


@pytest.mark.parametrize("name", ["d.parquet", "d.csv"])
def test_load_file_parses_time(tmp_path, reg_df, name):
    path = tmp_path / name
    if name.endswith(".csv"):
        reg_df.to_csv(path, index=False)
    else:
        reg_df.to_parquet(path, index=False)
    df = load_data(_cfg_at(tmp_path, path=name))
    assert len(df) == len(reg_df)
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_missing_file_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.parquet"):
        load_data(_cfg_at(tmp_path, path="nope.parquet"))


def test_load_sql_from_env_url(tmp_path, reg_df, monkeypatch):
    url = f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"
    engine = sa.create_engine(url)
    reg_df.to_sql("rows", engine, index=False)
    engine.dispose()
    monkeypatch.setenv("DEMO_DB_URL", url)
    (tmp_path / "q.sql").write_text("select * from rows where plan = :plan")
    cfg = _cfg_at(
        tmp_path,
        path=None,
        sql={"query_file": "q.sql", "url_env": "DEMO_DB_URL", "params": {"plan": "pro"}},
    )
    df = load_data(cfg)
    assert len(df) == (reg_df["plan"] == "pro").sum()
    assert pd.api.types.is_datetime64_any_dtype(df["date"])


def test_sql_without_env_var_says_which(tmp_path, monkeypatch):
    monkeypatch.delenv("NOT_SET_URL", raising=False)
    cfg = _cfg_at(tmp_path, path=None, sql={"query": "select 1", "url_env": "NOT_SET_URL"})
    with pytest.raises(OSError, match="NOT_SET_URL"):
        load_data(cfg)


def test_missing_optional_dependency_names_the_extra(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "not_installed_pkg":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match=r"data-science-toolkit\[sql\]"):
        require("not_installed_pkg", extra="sql")
