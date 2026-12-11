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
from typing import Any, Literal

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from dstk.problem import ProblemType
from dstk.transforms import validate_ops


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
    leakage_threshold: float = Field(0.98, gt=0, le=1)
    id_like_ratio: float = Field(0.95, gt=0, le=1)
    min_class_rows: int = Field(10, ge=1)
    drift_psi_warn: float = Field(0.1, gt=0)
    drift_psi_alert: float = Field(0.25, gt=0)
    drift_recent_fraction: float = Field(0.2, gt=0, lt=1)
    ranges: dict[str, tuple[float | None, float | None]] = Field(default_factory=dict)
    allowed_categories: dict[str, list[Any]] = Field(default_factory=dict)


By = Literal["group", "date"]


class TransformSpec(_Strict):
    """A raw column through point-in-time ops: {column: x, ops: [log1p, mean_4]}."""

    column: str
    ops: list[str] = Field(min_length=1)
    by: By | None = None
    name: str | None = None

    @model_validator(mode="after")
    def _ops_fit(self) -> "TransformSpec":
        validate_ops(self.ops, self.by)
        return self

    @property
    def output(self) -> str:
        if self.name:
            return self.name
        # relative ops always have `by` (validated), and by: date only allows relative ops
        suffix = f"_by_{self.by}" if self._relative() else ""
        return f"{self.column}_{'_'.join(self.ops)}{suffix}"

    def _relative(self) -> bool:
        return any(op in ("zscore", "rank") or op.startswith("winsorize") for op in self.ops)


class BuildSpec(_Strict):
    """A registered feature function: {fn: ratio, params: {num: a, den: [b, c]}, ops: [log]}.

    A list-valued param expands into one feature per value (name_b, name_c).
    """

    fn: str
    params: dict[str, Any] = Field(default_factory=dict)
    ops: list[str] = Field(default_factory=list)
    by: By | None = None

    @model_validator(mode="after")
    def _ops_fit(self) -> "BuildSpec":
        validate_ops(self.ops, self.by)
        return self


class FeaturesConfig(_Strict):
    """Point-in-time features built before splitting (see dstk.features)."""

    modules: list[str] = Field(default_factory=list)
    build: dict[str, BuildSpec] = Field(default_factory=dict)
    transforms: list[TransformSpec] = Field(default_factory=list)


class NumericPrep(_Strict):
    impute: Literal["median", "mean", "constant", "none"] = "median"
    fill_value: float = 0.0
    missing_indicator: bool = True
    winsorize: tuple[float, float] | None = None
    scale: Literal["none", "standard", "zscore", "robust", "minmax", "rank"] = "standard"

    @field_validator("winsorize")
    @classmethod
    def _quantiles(cls, v):
        if v is not None and not 0 <= v[0] < v[1] <= 1:
            raise ValueError("winsorize needs [lower, upper] with 0 <= lower < upper <= 1")
        return v


class CategoricalPrep(_Strict):
    impute: Literal["constant", "most_frequent", "none"] = "constant"
    encode: Literal["onehot", "ordinal", "target", "none"] = "onehot"
    min_frequency: float | int | None = None
    max_categories: int | None = None


class ColumnPrep(_Strict):
    """Per-column override. `kind` forces numeric or categorical handling."""

    kind: Literal["numeric", "categorical"] | None = None
    impute: str | None = None
    fill_value: float | None = None
    missing_indicator: bool | None = None
    winsorize: tuple[float, float] | None = None
    scale: str | None = None
    encode: str | None = None
    min_frequency: float | int | None = None
    max_categories: int | None = None


class PreprocessConfig(_Strict):
    """Fitted preprocessing: learned from training rows inside each fold (see dstk.preprocess)."""

    numeric: NumericPrep = Field(default_factory=NumericPrep)
    categorical: CategoricalPrep = Field(default_factory=CategoricalPrep)
    columns: dict[str, ColumnPrep] = Field(default_factory=dict)


def _timedelta(v: str | None) -> str | None:
    if v is not None:
        try:
            pd.Timedelta(v)
        except ValueError as e:
            raise ValueError(f"{v!r} is not a time span; use e.g. '28D', '4W', '12h'") from e
    return v


class TestConfig(_Strict):
    """The sealed test set, when the data has no split column."""

    start: str | None = None  # rows at or after this time are test
    fraction: float | None = Field(None, gt=0, lt=1)  # or a seeded holdout share
    guard_dir: str = "runs/_test"

    @model_validator(mode="after")
    def _one(self) -> "TestConfig":
        if self.start and self.fraction:
            raise ValueError("validation.test takes start or fraction, not both")
        if self.start:
            pd.Timestamp(self.start)
        return self


class ValidationConfig(_Strict):
    """How rows labelled train are split into folds (see dstk.splits)."""

    method: Literal[
        "auto", "random", "stratified", "group", "stratified_group", "walk_forward", "backtest"
    ] = "auto"
    n_splits: int = Field(5, ge=2)
    inner_splits: int = Field(3, ge=2)
    min_train: int = Field(1, ge=1)
    # walk-forward
    period: Literal["year", "quarter", "month", "week", "day"] | None = None
    first_valid: str | None = None
    window: Literal["expanding", "rolling"] = "expanding"
    train_window: str | None = None  # rolling: how far back training rows reach, e.g. "104W"
    # overlapping targets
    horizon: str | None = None  # the target spans this long after the row's time
    target_end: str | None = None  # or a column holding when each target is known
    embargo: str | None = None
    # backtest
    horizon_steps: int = Field(1, ge=1)
    step: int | None = Field(None, ge=1)
    test: TestConfig = Field(default_factory=TestConfig)

    @field_validator("train_window", "horizon", "embargo")
    @classmethod
    def _spans(cls, v: str | None) -> str | None:
        return _timedelta(v)

    @model_validator(mode="after")
    def _consistent(self) -> "ValidationConfig":
        if self.window == "rolling" and not self.train_window:
            raise ValueError("a rolling window needs validation.train_window, e.g. '104W'")
        if self.horizon and self.target_end:
            raise ValueError("give validation.horizon or validation.target_end, not both")
        if self.first_valid:
            pd.Timestamp(self.first_valid)
        return self


class ClassificationConfig(_Strict):
    """Binary and multiclass settings; a model entry can override any of them."""

    positive_class: Any = None  # binary: default is the larger label (1, True, "yes" > "no")
    class_weight: Literal["none", "balanced"] = "none"
    resample: Literal["none", "over", "under"] = "none"
    calibrate: Literal["none", "sigmoid", "isotonic"] = "none"


class RankingConfig(_Strict):
    """Ranking tasks: what rows are ranked within, and how models are trained."""

    within: Literal["auto", "time", "group"] = "auto"  # auto: the time column, else the group
    train_target: Literal["rank", "raw"] = "rank"  # rank: train on the target's percentile
    # within each group (drops group-wide shocks and tails); scoring always uses the raw target


class OrdinalConfig(_Strict):
    """Ordinal tasks: the classes from lowest to highest. Default: the training values sorted
    (numbers numerically); give `order` for labels such as [low, medium, high]."""

    order: list[Any] | None = None


class ForecastConfig(_Strict):
    """Forecast tasks (see dstk.forecast): how far ahead, and which features of the series'
    own past to build. Steps are rows of a series (regularly spaced)."""

    horizon: int = Field(1, ge=1)  # predict the value this many steps ahead
    lags: list[int] = Field(default_factory=lambda: [1, 2, 3])  # y[t-k], besides y[t]
    rolling: list[int] = Field(default_factory=lambda: [4])  # rolling means ending at t
    season: int | None = Field(None, ge=2)  # steps per season: adds y one season before t+h
    calendar: list[Literal["month", "quarter", "dayofweek", "dayofyear", "weekofyear"]] = Field(
        default_factory=lambda: ["month"]
    )  # fields of the target's time (known in advance)
    trend: bool = True  # a step counter per series

    @field_validator("lags", "rolling")
    @classmethod
    def _positive(cls, v: list[int]) -> list[int]:
        if any(k < 1 for k in v):
            raise ValueError("forecast lags and rolling windows must be at least 1")
        return sorted(set(v))


class SurvivalConfig(_Strict):
    """Survival tasks: the times at which every model predicts the chance of no event yet.
    Default: n_times evenly spaced quantiles of the training rows' event times."""

    times: list[float] | None = None
    n_times: int = Field(9, ge=1, le=50)

    @field_validator("times")
    @classmethod
    def _times(cls, v: list[float] | None) -> list[float] | None:
        if v is None:
            return v
        if not v or any(t <= 0 for t in v):
            raise ValueError("survival.times must be positive durations")
        return sorted(set(float(t) for t in v))


class QuantileConfig(_Strict):
    """Quantile tasks: which quantiles each model predicts. The lowest and highest levels
    bound the prediction interval (0.1 and 0.9: an 80% interval)."""

    levels: list[float] = Field(default_factory=lambda: [0.1, 0.5, 0.9])

    @field_validator("levels")
    @classmethod
    def _levels(cls, v: list[float]) -> list[float]:
        if len(v) < 2:
            raise ValueError("quantile.levels needs at least two levels (an interval)")
        if any(not 0 < q < 1 for q in v):
            raise ValueError("quantile.levels must be between 0 and 1")
        if len(set(v)) != len(v):
            raise ValueError("quantile.levels has a repeated level")
        return sorted(float(q) for q in v)


class ModelEntry(_Strict):
    """One model to run: a registered model, its settings and an optional preprocess override."""

    model: str
    name: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    preprocess: dict[str, Any] | None = None
    classification: dict[str, Any] | None = None
    select: int | None = Field(None, ge=1)  # keep the k features most associated with the
    # target, chosen on each fold's training rows (after preprocessing)
    tune: bool | dict[str, list[Any]] = False  # true: the model's built-in grid; or your own
    members: list[str] | None = None  # model: ensemble only: labels of other model entries
    method: Literal["mean", "stack"] = "mean"  # ensemble: equal weights, or stacked weights

    @property
    def label(self) -> str:
        return self.name or self.model

    @model_validator(mode="after")
    def _ensemble(self) -> "ModelEntry":
        if self.model == "ensemble":
            if not self.members or len(self.members) < 2:
                raise ValueError("an ensemble needs `members`: two or more model names")
            if self.tune or self.select or self.preprocess:
                raise ValueError("tune, select and preprocess go on the members, not the ensemble")
        elif self.members:
            raise ValueError("`members` is only for model: ensemble")
        if isinstance(self.tune, dict) and not self.tune:
            raise ValueError("tune: {} is empty; use true for the built-in grid")
        return self


class RunConfig(_Strict):
    dir: str = "runs"
    metric: str | None = None  # primary metric; default depends on the task
    bootstrap: int = Field(1000, ge=0)
    alpha: float = Field(0.05, gt=0, lt=1)
    save_model: bool = True
    decisions: str = "docs/decisions.md"  # pre-registered comparisons, shown on Integrity


class ExplainConfig(_Strict):
    """Explanations saved with every run (see dstk.explain)."""

    permutation: bool = True
    repeats: int = Field(3, ge=1)  # shuffles per feature per fold
    # SHAP is the slow part of a run. auto: run it if the `explain` extra is installed, skip it
    # if not; on: always run it (stop with an install hint if missing); off: never run it.
    shap: Literal["auto", "on", "off"] = "auto"

    @field_validator("shap", mode="before")
    @classmethod
    def _yaml_booleans(cls, v: Any) -> Any:
        """YAML reads a bare on / off as true / false."""
        return {True: "on", False: "off"}.get(v, v) if isinstance(v, bool) else v

    shap_rows: int = Field(100, ge=10)  # training rows explained
    background_rows: int = Field(50, ge=10)  # rows SHAP averages over
    # auto only: skip SHAP for a model whose generic (permutation) SHAP is estimated to take
    # longer than this many seconds (timed on a sample first); `on` ignores it.
    shap_budget: float = Field(30.0, gt=0)


class ProjectInfo(_Strict):
    name: str
    description: str = ""


class Config(_Strict):
    project: ProjectInfo
    task: ProblemType
    data: DataSource
    dataset: DatasetSpec
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    features: FeaturesConfig = Field(default_factory=FeaturesConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    validation: ValidationConfig = Field(default_factory=ValidationConfig)
    classification: ClassificationConfig = Field(default_factory=ClassificationConfig)
    ranking: RankingConfig = Field(default_factory=RankingConfig)
    quantile: QuantileConfig = Field(default_factory=QuantileConfig)
    ordinal: OrdinalConfig = Field(default_factory=OrdinalConfig)
    survival: SurvivalConfig = Field(default_factory=SurvivalConfig)
    forecast: ForecastConfig = Field(default_factory=ForecastConfig)
    models: list[ModelEntry] | None = None
    run: RunConfig = Field(default_factory=RunConfig)
    explain: ExplainConfig = Field(default_factory=ExplainConfig)
    seed: int = 0
    base_dir: Path = Field(default=Path("."), exclude=True)

    @field_validator("models", mode="before")
    @classmethod
    def _model_names(cls, v: Any) -> Any:
        """`- ridge` is shorthand for `- {model: ridge}`."""
        if isinstance(v, list):
            return [{"model": m} if isinstance(m, str) else m for m in v]
        return v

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
        within = self.ranking.within
        if task is ProblemType.RANKING and within != "auto" and not getattr(d, within):
            raise ValueError(f"ranking.within: {within} needs dataset.{within}")
        overlap = set(d.features or []) & set(d.role_columns)
        if overlap:
            raise ValueError(f"columns can't be both features and roles: {sorted(overlap)}")
        v = self.validation
        if v.method in ("walk_forward", "backtest") or v.horizon or v.target_end or v.test.start:
            if not d.time:
                raise ValueError("time-based validation and test settings need dataset.time")
        if v.method in ("group", "stratified_group") and not d.group:
            raise ValueError(f"validation.method {v.method} needs dataset.group")
        labels = [m.label for m in self.models or []]
        if len(labels) != len(set(labels)):
            raise ValueError("two models have the same name; give one a `name`")
        if self.preprocess.categorical.encode == "target" and not task.supervised:
            raise ValueError("target encoding needs a target; this task is unsupervised")
        return self

    def levels(self) -> tuple[float, ...] | None:
        """The quantile levels for a quantile task (None for other tasks)."""
        return tuple(self.quantile.levels) if self.task is ProblemType.QUANTILE else None

    def rank_column(self) -> str | None:
        """The column a ranking task ranks within (None for other tasks)."""
        if self.task is not ProblemType.RANKING:
            return None
        within = self.ranking.within
        if within == "auto":
            within = "time" if self.dataset.time else "group"
        return getattr(self.dataset, within)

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
