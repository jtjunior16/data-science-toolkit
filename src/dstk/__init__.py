"""dstk: a domain-free data-science toolkit.

Declare a dataset and a task in YAML, load the data, check it, and (in later
steps) run leakage-safe cross-validated models and compare them.
"""

from importlib.metadata import PackageNotFoundError, version

from dstk.checks import CheckReport, Finding, run_checks
from dstk.config import Config, load_config
from dstk.loaders import load_data
from dstk.problem import ProblemType
from dstk.sealed import assign_split, open_test_set
from dstk.splits import Fold, inner_splits, make_splits

try:
    __version__ = version("data-science-toolkit")
except PackageNotFoundError:  # running from a source tree that isn't installed
    __version__ = "0.0.0"

__all__ = [
    "CheckReport",
    "Config",
    "Finding",
    "Fold",
    "ProblemType",
    "__version__",
    "assign_split",
    "inner_splits",
    "load_config",
    "load_data",
    "make_splits",
    "open_test_set",
    "run_checks",
]
