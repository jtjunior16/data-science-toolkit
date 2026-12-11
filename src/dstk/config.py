"""The project config: one YAML file declares the data source, dataset contract and checks.

Example::

    project: {name: churn}
    task: binary
    data:
      path: data/raw/customers.parquet        # .parquet or .csv, relative to this file
      # or: sql: {query: "select * from customers", url_env: DATABASE_URL}
    dataset:
      row_id: customer_id
      time: signup_date                        # optional
      group: region                            # optional
      target: churned
      features: [age, plan, monthly_spend]     # optional: default is every other column
      categorical: [plan]                      # optional: default is text/category/bool columns
      split: split                             # optional column holding train/test labels
    checks:
      max_missing: 0.3

Secrets never go here: a SQL source names the environment variable that holds the
connection URL (`url_env`), never the URL itself.
"""

from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dstk.problem import ProblemType


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SqlSource(_Strict):
    query: str | None = None
    query_file: str | None = None
    url_env: str = "DATABASE_URL"
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_query(self) -> "SqlSource":
        if (self.query is None) == (self.query_file is None):
            raise ValueError("sql needs exactly one of query or query_file")
        return self


class DataSource(_Strict):
    path: str | None = None
    sql: SqlSource | None = None
    read_options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_source(self) -> "DataSource":
        if (self.path is None) == (self.sql is None):
            raise ValueError("data needs exactly one of path or sql")
        if self.path and Path(self.path).suffix.lower() not in (".parquet", ".pq", ".csv"):
            raise ValueError(f"data.path must be .parquet or .csv, got {self.path!r}")
        return self


class SplitLabels(_Strict):
    train: str = "train"
    test: str = "test"


class DatasetSpec(_Strict):
    """The dataset contract: which column plays which role."""

    row_id: str
    time: str | None = None
    group: str | None = None
    event: str | None = None
    target: str | list[str] | None = None
    features: list[str] | None = None
    categorical: list[str] | None = None
    split: str | None = None
    split_labels: SplitLabels = Field(default_factory=SplitLabels)

    @property
    def targets(self) -> list[str]:
        if self.target is None:
            return []
        return [self.target] if isinstance(self.target, str) else list(self.target)

    @property
    def role_columns(self) -> list[str]:
        """Every non-feature column the contract names."""
        cols = [self.row_id, self.time, self.group, self.event, self.split, *self.targets]
        return [c for c in cols if c]

    def required_columns(self) -> list[str]:
        return list(dict.fromkeys([*self.role_columns, *(self.features or [])]))

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        """The declared features, or every column that has no other role."""
        if self.features is not None:
            return list(self.features)
        roles = set(self.role_columns)
        return [c for c in df.columns if c not in roles]

    def categorical_columns(self, df: pd.DataFrame) -> list[str]:
        """Declared categoricals, or features stored as text, category or bool."""
        features = self.feature_columns(df)
        if self.categorical is not None:
            return [c for c in self.categorical if c in features]
        return [
            c
            for c in features
            if c in df.columns
            and (
                isinstance(df[c].dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(df[c])
                or pd.api.types.is_string_dtype(df[c])
                or pd.api.types.is_bool_dtype(df[c])
            )
        ]


class ChecksConfig(_Strict):
    max_missing: float = Field(0.3, ge=0, le=1)
    leakage_threshold: float = Field(0.95, gt=0, le=1)
    id_like_ratio: float = Field(0.95, gt=0, le=1)
    min_class_rows: int = Field(10, ge=1)
    drift_psi_warn: float = Field(0.1, gt=0)
    drift_psi_alert: float = Field(0.25, gt=0)
    drift_recent_fraction: float = Field(0.2, gt=0, lt=1)
    ranges: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    allowed_categories: dict[str, list[Any]] = Field(default_factory=dict)


class ProjectInfo(_Strict):
    name: str
    description: str = ""


class Config(_Strict):
    project: ProjectInfo
    task: ProblemType
    data: DataSource
    dataset: DatasetSpec
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    base_dir: Path = Field(default=Path("."), exclude=True)

    @field_validator("task", mode="before")
    @classmethod
    def _task_lower(cls, v: Any) -> Any:
        return v.lower() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _task_needs(self) -> "Config":
        d, task = self.dataset, self.task
        if task.supervised and not d.targets:
            raise ValueError(f"task {task.value!r} needs dataset.target")
        if len(d.targets) > 1 and task is not ProblemType.MULTILABEL:
            raise ValueError("only a multilabel task can have several targets")
        if task is ProblemType.SURVIVAL and not d.event:
            raise ValueError("a survival task needs dataset.event (1 = event seen, 0 = censored)")
        if task is ProblemType.FORECAST and not d.time:
            raise ValueError("a forecast task needs dataset.time")
        if task is ProblemType.RANKING and not (d.group or d.time):
            raise ValueError("a ranking task needs dataset.group or dataset.time to rank within")
        overlap = set(d.features or []) & set(d.role_columns)
        if overlap:
            raise ValueError(f"columns can't be both features and roles: {sorted(overlap)}")
        return self

    def resolve(self, path: str) -> Path:
        """A path from the config, relative to the config file's folder."""
        p = Path(path)
        return p if p.is_absolute() else self.base_dir / p


def load_config(path: str | Path) -> Config:
    """Read and validate a YAML config. Paths inside it are relative to its folder."""
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must hold a YAML mapping")
    cfg = Config.model_validate(raw)
    cfg.base_dir = path.resolve().parent
    return cfg
