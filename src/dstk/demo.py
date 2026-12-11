"""Small synthetic demo datasets: generated locally, so tests and CI never download data.

Each frame follows a full dataset contract: `id`, `date`, `group`, a categorical
`plan`, numeric features `x1`..`x4` (`x3` has missing values), `target` and a
`split` column whose last fifth of dates is labelled "test". Later build steps add
more problem types.
"""

import numpy as np
import pandas as pd

from dstk.problem import ProblemType

SUPPORTED = (ProblemType.REGRESSION, ProblemType.BINARY, ProblemType.MULTICLASS)


def make_tabular(
    task: str | ProblemType = "regression",
    n: int = 600,
    seed: int = 0,
    leak: bool = False,
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """A demo frame for `task`. leak=True adds `leaky`, a near-copy of the target."""
    task = ProblemType(task)
    if task not in SUPPORTED:
        raise NotImplementedError(f"no demo for {task.value} yet; supported: {list(SUPPORTED)}")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=104, freq="W-MON")
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "date": np.sort(rng.choice(dates, size=n)),
            "group": rng.choice(["north", "south", "east", "west"], size=n),
            "plan": rng.choice(["basic", "plus", "pro"], size=n, p=[0.5, 0.3, 0.2]),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "x4": rng.uniform(0, 10, size=n),
        }
    )
    plan_effect = df["plan"].map({"basic": 0.0, "plus": 0.5, "pro": 1.0}).to_numpy()
    signal = 1.5 * df["x1"] - 0.8 * df["x2"] + 0.3 * df["x4"] / 10 + plan_effect
    noise = rng.normal(scale=1.0, size=n)
    if task is ProblemType.REGRESSION:
        df["target"] = signal + noise
    elif task is ProblemType.BINARY:
        df["target"] = (signal + noise > np.median(signal)).astype(int)
    else:
        score = signal + noise
        df["target"] = pd.cut(
            score, np.quantile(score, [0, 1 / 3, 2 / 3, 1]), labels=False, include_lowest=True
        ).astype(int)
    df.loc[rng.random(n) < 0.1, "x3"] = np.nan
    if leak:
        df["leaky"] = df["target"] + rng.normal(scale=1e-3, size=n)
    cutoff = df["date"].quantile(1 - test_fraction)
    df["split"] = np.where(df["date"] >= cutoff, "test", "train")
    return df


def demo_config(task: str | ProblemType, path: str) -> dict:
    """A config mapping for a demo frame saved at `path` (handy for tests and examples)."""
    return {
        "project": {"name": f"demo-{ProblemType(task).value}"},
        "task": ProblemType(task).value,
        "data": {"path": path},
        "dataset": {
            "row_id": "id",
            "time": "date",
            "group": "group",
            "target": "target",
            "split": "split",
        },
    }
