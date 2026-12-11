"""Small synthetic demo datasets: generated locally, so tests and CI never download data.

Each frame follows a full dataset contract: `id`, `date`, `group`, a categorical
`plan`, numeric features `x1`..`x4` (`x3` has missing values), `target` and a
`split` column whose last fifth of dates is labelled "test". Later build steps add
more problem types.
"""

import numpy as np
import pandas as pd

from dstk.problem import ProblemType

SUPPORTED = (
    ProblemType.REGRESSION,
    ProblemType.BINARY,
    ProblemType.MULTICLASS,
    ProblemType.QUANTILE,
    ProblemType.ORDINAL,
    ProblemType.SURVIVAL,
)


def make_tabular(
    task: str | ProblemType = "regression",
    n: int = 600,
    seed: int = 0,
    leak: bool = False,
    test_fraction: float = 0.2,
) -> pd.DataFrame:
    """A demo frame for `task`. leak=True adds `leaky`, a near-copy of the target.

    quantile: the noise grows with `x4` (from 0.5 to 2.5 times), so good intervals widen
    with it; a constant-width interval is too wide for some rows and too narrow for others.
    """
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
    elif task is ProblemType.QUANTILE:
        df["target"] = signal + noise * (0.5 + 0.2 * df["x4"].to_numpy())
    elif task is ProblemType.SURVIVAL:
        # Weibull times whose hazard rises with the signal; about 30% censored at random
        hazard = np.exp(0.6 * (signal - signal.mean()))
        event_time = 10 * (-np.log(rng.uniform(size=n)) / hazard) ** (1 / 1.5)
        censor_time = rng.exponential(scale=25, size=n)
        df["target"] = np.round(np.minimum(event_time, censor_time), 3)
        df["event"] = (event_time <= censor_time).astype(int)
    elif task is ProblemType.ORDINAL:  # ratings 1 to 5, from equal-width bands of the score
        score = signal + noise
        cuts = np.quantile(score, [0.15, 0.4, 0.7, 0.9])
        df["target"] = (np.searchsorted(cuts, score) + 1).astype(int)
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


def demo_config(task: str | ProblemType, path: str, name: str | None = None) -> dict:
    """A config mapping for a demo frame saved at `path` (handy for tests and examples)."""
    return {
        "project": {"name": name or f"demo-{ProblemType(task).value}"},
        "task": ProblemType(task).value,
        "data": {"path": path},
        "dataset": {
            "row_id": "id",
            "time": "date",
            "group": "group",
            "target": "target",
            "split": "split",
        }
        | ({"event": "event"} if ProblemType(task) is ProblemType.SURVIVAL else {}),
    }


def make_panel(n_groups: int = 12, n_periods: int = 60, seed: int = 0) -> pd.DataFrame:
    """A regression panel: one row per (group, date), for time-ordered features.

    `x1` is autocorrelated within each group, `x3` has gaps (for ffill), `segment` is
    fixed per group, and `target` depends on this and last period's `x1`.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n_periods, freq="W-MON")
    frames = []
    for g in range(n_groups):
        x1 = np.zeros(n_periods)
        for t in range(1, n_periods):
            x1[t] = 0.8 * x1[t - 1] + rng.normal()
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "group": f"g{g:02d}",
                    "segment": ["small", "medium", "large"][g % 3],
                    "x1": x1,
                    "x2": rng.normal(size=n_periods),
                    "x3": rng.lognormal(size=n_periods),
                }
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df.loc[rng.random(len(df)) < 0.15, "x3"] = np.nan
    lag1 = df.groupby("group")["x1"].shift(1).fillna(0)
    df["target"] = 0.6 * df["x1"] + 0.3 * lag1 + rng.normal(scale=0.5, size=len(df))
    df.insert(0, "id", np.arange(len(df)))
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # order must not matter
    cutoff = df["date"].quantile(0.8)
    df["split"] = np.where(df["date"] >= cutoff, "test", "train")
    return df


def make_diabetes() -> pd.DataFrame:
    """scikit-learn's diabetes data (442 patients, bundled, no download): regression demo.

    Ten baseline measurements (age, sex, BMI, blood pressure, six blood serum values),
    already centred and scaled; target = disease progression one year later.
    """
    from sklearn.datasets import load_diabetes

    raw = load_diabetes(as_frame=True).frame
    df = raw.rename(
        columns={"s1": "tc", "s2": "ldl", "s3": "hdl", "s4": "tch", "s5": "ltg", "s6": "glu"}
    )
    df.insert(0, "id", np.arange(len(df)))
    return df


def diabetes_config(path: str) -> dict:
    return bundled_config("diabetes", path)


def make_breast_cancer() -> pd.DataFrame:
    """scikit-learn's breast cancer data (569 tumours, bundled): binary demo.

    30 measurements of cell nuclei from a biopsy image; target "malignant" (37%) or
    "benign".
    """
    from sklearn.datasets import load_breast_cancer

    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    df.columns = [c.replace(" ", "_") for c in df.columns]
    df["target"] = np.where(raw.target == 0, "malignant", "benign")
    df.insert(0, "id", np.arange(len(df)))
    return df


def make_wine() -> pd.DataFrame:
    """scikit-learn's wine data (178 wines, bundled): multiclass demo.

    13 chemical measurements; target = which of three cultivars the wine came from.
    """
    from sklearn.datasets import load_wine

    raw = load_wine(as_frame=True)
    df = raw.frame.copy()
    df.columns = [c.replace("/", "_") for c in df.columns]
    df["target"] = np.asarray(raw.target_names)[raw.target]
    df.insert(0, "id", np.arange(len(df)))
    return df


def bundled_config(name: str, path: str) -> dict:
    """Config for a bundled scikit-learn demo: 20% sealed test set, task defaults otherwise."""
    task = {"diabetes": "regression", "breast_cancer": "binary", "wine": "multiclass"}[name]
    cfg = {
        "project": {"name": f"demo-{name.replace('_', '-')}"},
        "task": task,
        "data": {"path": path},
        "dataset": {"row_id": "id", "target": "target"},
        "validation": {"test": {"fraction": 0.2}},
    }
    if name == "breast_cancer":
        cfg["classification"] = {"positive_class": "malignant"}
    return cfg


def make_multilabel(n: int = 600, n_labels: int = 4, seed: int = 0) -> pd.DataFrame:
    """Multi-label demo from scikit-learn's make_multilabel_classification (generated, no
    download): 10 count features `f1`..`f10` and 0/1 tags `tag_a`, `tag_b`, ... (on average 2
    per row). A random fifth of the rows is the sealed test set (see multilabel_config)."""
    from sklearn.datasets import make_multilabel_classification

    X, Y = make_multilabel_classification(
        n_samples=n, n_features=10, n_classes=n_labels, n_labels=2, random_state=seed
    )
    df = pd.DataFrame(X, columns=[f"f{i + 1}" for i in range(X.shape[1])])
    for j in range(n_labels):
        df[f"tag_{chr(97 + j)}"] = Y[:, j]
    df.insert(0, "id", np.arange(n))
    return df


def multilabel_config(path: str, n_labels: int = 4) -> dict:
    return {
        "project": {"name": "demo-multilabel"},
        "task": "multilabel",
        "data": {"path": path},
        "dataset": {"row_id": "id", "target": [f"tag_{chr(97 + j)}" for j in range(n_labels)]},
        "validation": {"test": {"fraction": 0.2}},
    }


def make_series(n_series: int = 6, n_weeks: int = 156, seed: int = 0) -> pd.DataFrame:
    """Forecasting demo: weekly `sales` for several stores (`store`), each a level with a
    trend, yearly seasonality and noise, plus `leading`, a covariate that moves before sales
    do (a demand signal four weeks ahead). The last fifth of weeks is the sealed test set."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=n_weeks, freq="W-MON")
    week = np.arange(n_weeks)
    frames = []
    for i in range(n_series):
        level = rng.uniform(80, 200)
        trend = rng.normal(0.15, 0.1)
        season = rng.uniform(5, 20) * np.sin(2 * np.pi * (week / 52 + rng.uniform()))
        leading = rng.normal(size=n_weeks + 4)
        demand = 6 * leading[:-4]  # today's sales follow the signal from four weeks ago
        sales = level + trend * week + season + demand + rng.normal(scale=4, size=n_weeks)
        frames.append(
            pd.DataFrame(
                {"date": dates, "store": f"s{i}", "leading": leading[4:], "sales": sales.round(1)}
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df.insert(0, "id", np.arange(len(df)))
    cutoff = df["date"].quantile(0.8)
    df["split"] = np.where(df["date"] >= cutoff, "test", "train")
    return df


def series_config(path: str) -> dict:
    return {
        "project": {"name": "demo-forecast"},
        "task": "forecast",
        "data": {"path": path},
        "dataset": {
            "row_id": "id",
            "time": "date",
            "group": "store",
            "target": "sales",
            "split": "split",
        },
        "forecast": {
            "horizon": 4,
            "lags": [1, 2, 4],
            "rolling": [4, 13],
            "season": 52,
            "calendar": ["weekofyear"],
        },
    }


def make_iris() -> pd.DataFrame:
    """scikit-learn's iris data (150 flowers, bundled): clustering and PCA demo. Four
    measurements; `species` is kept as reference labels (never used for fitting)."""
    from sklearn.datasets import load_iris

    raw = load_iris(as_frame=True)
    df = raw.data.copy()
    df.columns = [c.replace(" (cm)", "").replace(" ", "_") for c in df.columns]
    df["species"] = np.asarray(raw.target_names)[raw.target]
    df.insert(0, "id", np.arange(len(df)))
    return df


def iris_config(path: str, task: str = "clustering") -> dict:
    return {
        "project": {"name": f"demo-{task}"},
        "task": task,
        "data": {"path": path},
        "dataset": {"row_id": "id", "target": "species"},
        "validation": {"test": {"fraction": 0.2}},
    }


def make_anomalies(n: int = 600, share: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Anomaly demo: three Gaussian blobs in 4 features plus a `share` of rows scattered
    uniformly around them; `is_anomaly` (1 = scattered) is kept as reference labels."""
    from sklearn.datasets import make_blobs

    rng = np.random.default_rng(seed)
    n_out = int(round(share * n))
    X, _ = make_blobs(n_samples=n - n_out, n_features=4, centers=3, random_state=seed)
    lo, hi = X.min(axis=0) - 3, X.max(axis=0) + 3
    outliers = rng.uniform(lo, hi, size=(n_out, 4))
    df = pd.DataFrame(np.vstack([X, outliers]), columns=[f"f{i + 1}" for i in range(4)])
    df["is_anomaly"] = np.r_[np.zeros(n - n_out, int), np.ones(n_out, int)]
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "id", np.arange(n))
    return df


def anomaly_config(path: str) -> dict:
    return {
        "project": {"name": "demo-anomaly"},
        "task": "anomaly",
        "data": {"path": path},
        "dataset": {"row_id": "id", "target": "is_anomaly"},
        "validation": {"test": {"fraction": 0.2}},
    }


def quantile_config(path: str) -> dict:
    """The diabetes data as a quantile task: an 80% prediction interval and the median."""
    cfg = bundled_config("diabetes", path)
    cfg["project"]["name"] = "demo-quantile"
    cfg["task"] = "quantile"
    cfg["quantile"] = {"levels": [0.1, 0.5, 0.9]}
    return cfg


BUNDLED = {"diabetes": make_diabetes, "breast_cancer": make_breast_cancer, "wine": make_wine}


def make_ranking_panel(n_entities: int = 50, n_dates: int = 80, seed: int = 0) -> pd.DataFrame:
    """A ranking panel: many entities per date, ranked within each date (like stock selection).

    Features: `signal` (informative), `weak` (a little), `noise`, `sector` (categorical). The
    outcome is heavy-tailed (like returns): a small cross-sectional effect of the features
    plus a big date-wide shock that ranking ignores. The last fifth of dates is the test set.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n_dates, freq="W-MON")
    sectors = rng.choice(["a", "b", "c", "d"], size=n_entities)
    rows = []
    for d in dates:
        signal = rng.normal(size=n_entities)
        weak = rng.normal(size=n_entities)
        shock = rng.normal(scale=2.0)  # same for everyone on the date
        outcome = 0.3 * signal + 0.1 * weak + rng.standard_t(4, size=n_entities) + shock
        rows.append(
            pd.DataFrame(
                {
                    "date": d,
                    "entity": [f"e{i:03d}" for i in range(n_entities)],
                    "sector": sectors,
                    "signal": signal,
                    "weak": weak,
                    "noise": rng.normal(size=n_entities),
                    "outcome": outcome,
                }
            )
        )
    df = pd.concat(rows, ignore_index=True)
    df.insert(0, "id", np.arange(len(df)))
    cutoff = df["date"].quantile(0.8)
    df["split"] = np.where(df["date"] >= cutoff, "test", "train")
    return df


def ranking_config(path: str) -> dict:
    return {
        "project": {"name": "demo-ranking"},
        "task": "ranking",
        "data": {"path": path},
        "dataset": {
            "row_id": "id",
            "time": "date",
            "group": "entity",
            "target": "outcome",
            "split": "split",
        },
    }


def demo_for_task(task: str | ProblemType, path: str = "data.parquet") -> tuple[pd.DataFrame, dict]:
    """A small demo dataset and a matching config for any problem type."""
    task = ProblemType(task)
    t = task.value
    makers = {
        "regression": lambda: (make_diabetes(), bundled_config("diabetes", path)),
        "binary": lambda: (make_breast_cancer(), bundled_config("breast_cancer", path)),
        "multiclass": lambda: (make_wine(), bundled_config("wine", path)),
        "ordinal": lambda: (make_tabular("ordinal"), demo_config("ordinal", path)),
        "multilabel": lambda: (make_multilabel(), multilabel_config(path)),
        "ranking": lambda: (make_ranking_panel(), ranking_config(path)),
        "quantile": lambda: (make_diabetes(), quantile_config(path)),
        "survival": lambda: (make_tabular("survival"), demo_config("survival", path)),
        "forecast": lambda: (make_series(), series_config(path)),
        "clustering": lambda: (make_iris(), iris_config(path, "clustering")),
        "pca": lambda: (make_iris(), iris_config(path, "pca")),
        "anomaly": lambda: (make_anomalies(), anomaly_config(path)),
    }
    return makers[t]()
