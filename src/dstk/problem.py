"""Problem types the toolkit supports, and what each one needs from a dataset."""

from enum import StrEnum


class ProblemType(StrEnum):
    REGRESSION = "regression"
    BINARY = "binary"
    MULTICLASS = "multiclass"
    MULTILABEL = "multilabel"
    ORDINAL = "ordinal"
    RANKING = "ranking"
    QUANTILE = "quantile"
    SURVIVAL = "survival"
    FORECAST = "forecast"
    CLUSTERING = "clustering"
    PCA = "pca"
    ANOMALY = "anomaly"

    @property
    def supervised(self) -> bool:
        """Needs a target. Anomaly detection may have labels, but doesn't need them."""
        return self not in UNSUPERVISED

    @property
    def classification(self) -> bool:
        return self in (ProblemType.BINARY, ProblemType.MULTICLASS, ProblemType.MULTILABEL)

    @property
    def class_target(self) -> bool:
        """One target column whose values are classes (coded 0..K-1 by the run engine)."""
        return self in (ProblemType.BINARY, ProblemType.MULTICLASS, ProblemType.ORDINAL)

    @property
    def numeric_target(self) -> bool:
        """The target must be a number (durations count for survival)."""
        return self in NUMERIC_TARGET


UNSUPERVISED = frozenset({ProblemType.CLUSTERING, ProblemType.PCA, ProblemType.ANOMALY})
NUMERIC_TARGET = frozenset(
    {
        ProblemType.REGRESSION,
        ProblemType.ORDINAL,
        ProblemType.RANKING,
        ProblemType.QUANTILE,
        ProblemType.SURVIVAL,
        ProblemType.FORECAST,
    }
)
