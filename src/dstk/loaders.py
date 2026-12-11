"""Load a dataset into pandas from Parquet, CSV or a SQL query (any SQLAlchemy database).

The time column, if the contract has one, is parsed to datetime. Nothing else is
cleaned: checks flag problems, and cleaning stays the project's job.
"""

import os
from pathlib import Path
from typing import Any

import pandas as pd

from dstk._optional import require
from dstk.config import Config


def load_parquet(path: str | Path, **options: Any) -> pd.DataFrame:
    return pd.read_parquet(path, **options)


def load_csv(path: str | Path, **options: Any) -> pd.DataFrame:
    return pd.read_csv(path, **options)


def load_sql(
    query: str, url: str, params: dict[str, Any] | None = None, **options: Any
) -> pd.DataFrame:
    """Run a query against any database SQLAlchemy can reach. Needs the `sql` extra."""
    sa = require("sqlalchemy", extra="sql")
    engine = sa.create_engine(url)
    try:
        with engine.connect() as conn:
            return pd.read_sql_query(sa.text(query), conn, params=params or {}, **options)
    finally:
        engine.dispose()


def load_data(cfg: Config) -> pd.DataFrame:
    """Load the dataset the config describes."""
    src = cfg.data
    if src.path is not None:
        path = cfg.resolve(src.path)
        if not path.exists():
            raise FileNotFoundError(f"data file not found: {path}")
        loader = load_csv if path.suffix.lower() == ".csv" else load_parquet
        df = loader(path, **src.read_options)
    else:
        sql = src.sql
        assert sql is not None  # the config guarantees one source
        url = os.environ.get(sql.url_env)
        if not url:
            raise OSError(
                f"environment variable {sql.url_env} is not set; put the connection URL in .env"
            )
        query = sql.query
        if sql.query_file is not None:
            query = cfg.resolve(sql.query_file).read_text(encoding="utf-8")
        assert query is not None
        df = load_sql(query, url, sql.params, **src.read_options)

    time = cfg.dataset.time
    if time and time in df.columns and not pd.api.types.is_datetime64_any_dtype(df[time]):
        try:
            df[time] = pd.to_datetime(df[time])
        except (ValueError, TypeError):
            pass  # left as is: the checks report it as an error
    return df
