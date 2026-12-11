"""Data for the dashboard: pure functions from the run store to tables (no Streamlit here,
so every table the pages show can be tested)."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dstk.config import Config, load_config
from dstk.metrics import METRICS, hurdle_z, metrics_for, primary_metric
from dstk.models.quantile import level_column, middle_level
from dstk.problem import ProblemType
from dstk.sealed import SealedGuard
from dstk.store import CHECKS, REPRODUCTION, TRIALS, RunStore

LEADERBOARD_COLUMNS = [
    "model",
    "family",
    "skill_z",
    "p_beats_luck",
    "beats_luck",
    "trials_at_run",
    "n_folds",
    "seconds",
    "run",
]


@dataclass
class Project:
    cfg: Config
    store: RunStore
    guard: SealedGuard
    decisions_path: Path

    @classmethod
    def load(cls, config_path: str | Path) -> "Project":
        cfg = load_config(config_path)
        return cls(
            cfg,
            RunStore.for_config(cfg),
            SealedGuard.for_config(cfg),
            cfg.resolve(cfg.run.decisions),
        )

    @property
    def task(self) -> ProblemType:
        return self.cfg.task

    @property
    def primary(self) -> str:
        return primary_metric(self.cfg.task, self.cfg.run.metric).name

    def metric_names(self) -> list[str]:
        return [m.name for m in metrics_for(self.cfg.task)]


# --- leaderboard ---------------------------------------------------------------------------
def leaderboard(project: Project, include_checks: bool = False) -> pd.DataFrame:
    board = project.store.leaderboard(include_checks)
    if board.empty:
        return board
    return board[board["task"] == project.task.value].reset_index(drop=True)


def leaderboard_table(board: pd.DataFrame, project: Project) -> pd.DataFrame:
    """Leaderboard columns in display order: primary metric and interval first."""
    p = project.primary
    others = [m for m in project.metric_names() if m != p]
    cols = ["model", p, f"{p}_low", f"{p}_high", *others, *LEADERBOARD_COLUMNS[1:]]
    return board[[c for c in cols if c in board.columns]]


# --- one run --------------------------------------------------------------------------------
@dataclass
class RunDetail:
    meta: dict
    metrics: dict
    oof: pd.DataFrame
    folds: pd.DataFrame


def run_detail(project: Project, run_id: str) -> RunDetail:
    s = project.store
    path = s.path(run_id)
    folds = pd.DataFrame(json.loads((path / "folds.json").read_text(encoding="utf-8")))
    return RunDetail(s.meta(run_id), s.metrics(run_id), s.oof(run_id), folds)


def scores_table(metrics: dict) -> pd.DataFrame:
    rows = [
        {"metric": k, "value": v["value"], "low": v["low"], "high": v["high"]}
        for k, v in metrics["scores"].items()
    ]
    return pd.DataFrame(rows)


def fold_scores(metrics: dict) -> pd.DataFrame:
    """One row per fold, one column per metric."""
    df = pd.DataFrame(metrics["by_fold"]).T
    df.index.name = "fold"
    return df.reset_index()


def residuals(oof: pd.DataFrame) -> pd.DataFrame:
    out = oof[["row_id", "fold", "y", "pred"]].copy()
    out["residual"] = out["y"] - out["pred"]
    return out


def roc_points(oof: pd.DataFrame) -> pd.DataFrame:
    """ROC curve of a binary run's out-of-fold P(positive)."""
    y, p = oof["y"].to_numpy(), oof["pred"].to_numpy()
    order = np.argsort(-p, kind="mergesort")
    y, p = y[order], p[order]
    distinct = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp = np.cumsum(y)[distinct]
    fp = (distinct + 1) - tp
    n_pos, n_neg = max(y.sum(), 1), max(len(y) - y.sum(), 1)
    return pd.DataFrame(
        {
            "threshold": np.r_[1.0, p[distinct]],
            "fpr": np.r_[0.0, fp / n_neg],
            "tpr": np.r_[0.0, tp / n_pos],
        }
    )


def confusion(oof: pd.DataFrame, classes: list | None = None) -> pd.DataFrame:
    """Rows: actual class; columns: predicted class; values: share of the actual class.
    classes: the class order (ordinal tasks: lowest to highest); default sorted."""
    actual = oof["y_label"].astype(str)
    predicted = oof["pred_label"].astype(str)
    counts = pd.crosstab(actual, predicted)
    seen = set(counts.index) | set(counts.columns)
    if classes is not None:
        labels = [str(c) for c in classes if str(c) in seen]
    else:
        labels = sorted(seen)
    counts = counts.reindex(index=labels, columns=labels, fill_value=0)
    long = counts.stack().rename("count").reset_index()
    long.columns = ["actual_class", "predicted_class", "count"]
    totals = long.groupby("actual_class")["count"].transform("sum")
    long["share"] = long["count"] / totals.where(totals > 0, 1)
    return long


def truth(oof: pd.DataFrame) -> np.ndarray:
    """The target from OOF rows: `y`; [`y`, `event`] for survival; or the rows x labels
    matrix of `y_<label>` columns (multi-label)."""
    if "event" in oof.columns:
        return oof[["y", "event"]].to_numpy(dtype=float)
    if "baseline_error" in oof.columns:  # PCA: the null's per-row error
        return oof["baseline_error"].to_numpy(dtype=float)
    if "y" in oof.columns:
        return oof["y"].to_numpy()
    return oof[[c for c in oof.columns if c.startswith("y_") and c != "y_label"]].to_numpy()


def prediction_columns(oof: pd.DataFrame, levels=None) -> list[str]:
    """The OOF columns a metric scores: quantile levels, class probabilities, or `pred`."""
    if levels:
        return [level_column(q) for q in levels]
    survival = [c for c in oof.columns if c.startswith("s_")]
    if survival:
        return survival
    for cols in (["cluster", "silhouette"], ["recon_error"], ["score"]):  # unsupervised
        if cols[0] in oof.columns:
            return cols
    return [c for c in oof.columns if c.startswith("p_")] or ["pred"]


def metric_grid(project: Project, run_id: str):
    """What a run's metrics are bound to: quantile levels, or the survival times it used."""
    levels = project.cfg.levels()
    if levels is not None:
        return levels
    times = project.store.metrics(run_id).get("survival", {}).get("times")
    return tuple(times) if times else None


def metric_over_time(
    oof: pd.DataFrame, time_col: str | None, metric: str, grid=None
) -> pd.DataFrame:
    """The primary metric per validation date (time-indexed data only). grid: quantile levels
    or survival times, for the metrics that need them."""
    if not time_col or time_col not in oof.columns:
        return pd.DataFrame()
    m = METRICS[metric].bind(grid)
    is_levels = grid is not None and not any(c.startswith("s_") for c in oof.columns)
    p_cols = prediction_columns(oof, grid if is_levels else None)
    p_cols = p_cols if len(p_cols) > 1 else []
    rows = []
    for t, g in oof.groupby(time_col):
        p = g[p_cols].to_numpy() if p_cols else g["pred"].to_numpy()
        groups = g[time_col].to_numpy() if m.grouped else None
        rows.append({time_col: t, metric: m(truth(g), p, groups), "count": len(g)})
    return pd.DataFrame(rows)


# --- compare ---------------------------------------------------------------------------------
def compare_scores(project: Project, run_ids: list[str]) -> pd.DataFrame:
    """Long table: run, model, metric, value, low, high."""
    rows = []
    for r in run_ids:
        meta, m = project.store.meta(r), project.store.metrics(r)
        for k, v in m["scores"].items():
            rows.append({"run": r, "model": meta["label"], "metric": k, **v})
    return pd.DataFrame(rows)


def compare_folds(project: Project, run_ids: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for r in run_ids:
        label = project.store.meta(r)["label"]
        for fold, vals in project.store.metrics(r)["by_fold"].items():
            rows.append({"run": r, "model": label, "fold": fold, metric: vals.get(metric)})
    return pd.DataFrame(rows)


def paired_difference(
    project: Project, a: str, b: str, metric: str, samples: int = 1000, seed: int = 0
) -> dict:
    """Metric(a) - metric(b) on the rows both runs predicted, with a paired bootstrap interval
    (whole dates resampled together when the data has a time column)."""
    oa, ob = project.store.oof(a), project.store.oof(b)
    keys = ["row_id", "fold"]
    levels = project.cfg.levels()
    grid = metric_grid(project, a)
    p_cols = prediction_columns(oa, levels)
    merged = oa.merge(ob[[*keys, *p_cols]], on=keys, suffixes=("_a", "_b"))
    if merged.empty:
        raise ValueError("the two runs share no out-of-fold rows")
    y = truth(merged)

    def pick(suffix):
        cols = [f"{c}_{suffix}" for c in p_cols]
        return merged[cols[0]].to_numpy() if len(cols) == 1 else merged[cols].to_numpy()

    pa, pb = pick("a"), pick("b")
    m = METRICS[metric].bind(grid)
    time_col = project.cfg.dataset.time
    clusters = merged[time_col].to_numpy() if time_col and time_col in merged else None
    rank_col = project.cfg.rank_column()
    g = merged[rank_col].to_numpy() if rank_col and rank_col in merged else None
    if g is not None:
        clusters = g
    if not project.task.supervised:  # label-based metrics are computed within folds
        g = merged["fold"].to_numpy()
    from dstk.metrics import _boot_index  # same resampling scheme as the run scores

    def gi(i):
        return None if g is None else g[i]

    diff = m(y, pa, g) - m(y, pb, g)
    boot = np.array(
        [
            m(y[i], pa[i], gi(i)) - m(y[i], pb[i], gi(i))
            for i in _boot_index(clusters, len(y), samples, seed)
        ]
    )
    lo, hi = np.nanquantile(boot, [0.025, 0.975])
    return {
        "metric": metric,
        "difference": float(diff),
        "low": float(lo),
        "high": float(hi),
        "rows": len(y),
        "greater_is_better": m.greater_is_better,
    }


# --- integrity ---------------------------------------------------------------------------------
def trials(project: Project) -> pd.DataFrame:
    """The trials ledger in order, with the hurdle as it stood after each trial."""
    path = project.store.root / TRIALS
    if not path.exists():
        return pd.DataFrame(columns=["trial", "run", "model", "metric", "value", "z", "hurdle_z"])
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    df = pd.DataFrame(rows)
    df.insert(0, "trial", np.arange(1, len(df) + 1))
    df["hurdle_z"] = [hurdle_z(n) for n in df["trial"]]
    return df


def checks(project: Project) -> pd.DataFrame:
    root = project.store.root / CHECKS
    rows = []
    if root.exists():
        for p in sorted(root.iterdir()):
            if (p / REPRODUCTION).exists():
                v = json.loads((p / REPRODUCTION).read_text(encoding="utf-8"))
                rows.append(
                    {
                        "check_of": v["run"],
                        "matches": v["matches"],
                        "max_abs_pred_diff": v["max_abs_pred_diff"],
                        "data_same": v["data_same"],
                        "was": v["was"],
                        "now": v["now"],
                        "run": v["check"],
                    }
                )
    return pd.DataFrame(
        rows, columns=["check_of", "matches", "max_abs_pred_diff", "data_same", "was", "now", "run"]
    )


@dataclass(frozen=True)
class Decision:
    date: str
    title: str
    body: str


def decisions(project: Project) -> list[Decision]:
    """Entries of docs/decisions.md (`## YYYY-MM-DD: title` headings), newest first."""
    path = project.decisions_path
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    out = []
    for block in re.split(r"^## ", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        m = re.match(r"(\d{4}-\d{2}-\d{2}):?\s*(.*)", head.strip())
        date, title = (m.group(1), m.group(2)) if m else ("", head.strip())
        out.append(Decision(date, title, body.strip()))
    return out


# --- features and explanations ------------------------------------------------------------------
def screen_result(project: Project):
    from dstk.screen import load

    return load(project.store.root)


def explanation(project: Project, run_id: str, name: str) -> pd.DataFrame | None:
    return project.store.explanation(run_id, name)


def shap_info(project: Project, run_id: str) -> dict | None:
    return (project.store.meta(run_id).get("explain") or {}).get("shap")


def shap_skipped(project: Project, run_id: str) -> str | None:
    """Why SHAP was skipped for this run (slow models under explain.shap: auto), if it was."""
    return (project.store.meta(run_id).get("explain") or {}).get("shap_skipped")


def importance_across_runs(project: Project, run_ids: list[str], top: int = 15) -> pd.DataFrame:
    """Permutation importance of each feature in each run (features x runs, top by mean)."""
    cols = {}
    for r in run_ids:
        perm = project.store.explanation(r, "permutation")
        if perm is not None:
            cols[project.store.meta(r)["label"]] = perm.set_index("feature")["importance"]
    if not cols:
        return pd.DataFrame()
    wide = pd.DataFrame(cols)
    wide = wide.loc[wide.mean(axis=1).sort_values(ascending=False).index[:top]]
    return wide.rename_axis("feature").reset_index()


def row_contributions(
    values: pd.DataFrame, data: pd.DataFrame, row_id, cls: str | None = None, top: int = 12
) -> pd.DataFrame:
    """One explained row: feature, feature_value, contribution (biggest |contribution| first),
    with the rest summed into 'other features'."""
    v = values[values["row_id"] == row_id]
    if cls is not None and "class" in v:
        v = v[v["class"] == cls]
    feats = [c for c in values.columns if c not in ("row_id", "class")]
    contrib = v[feats].iloc[0]
    raw = data[data["row_id"] == row_id][feats].iloc[0]
    df = pd.DataFrame(
        {
            "feature": feats,
            "feature_value": raw.astype(str).to_numpy(),
            "contribution": contrib.to_numpy(dtype=float),
        }
    )
    df = df.reindex(df["contribution"].abs().sort_values(ascending=False).index)
    head, rest = df.iloc[:top], df.iloc[top:]
    if len(rest):
        other = pd.DataFrame(
            [
                {
                    "feature": f"other features ({len(rest)})",
                    "feature_value": "",
                    "contribution": rest["contribution"].sum(),
                }
            ]
        )
        head = pd.concat([head, other], ignore_index=True)
    return head.reset_index(drop=True)


# --- ranking ------------------------------------------------------------------------------------
def ic_by_group(oof: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """IC of each group (date or query), in group order."""
    from dstk.metrics import ic_series

    s = ic_series(oof["y"].to_numpy(), oof["pred"].to_numpy(), oof[group_col].to_numpy())
    return s.rename("ic").rename_axis(group_col).reset_index()


def bucket_means(oof: pd.DataFrame, group_col: str, n: int = 5) -> pd.DataFrame:
    """Mean outcome by score bucket within each group (1 = lowest scores), over all groups."""
    df = oof[[group_col, "y", "pred"]].copy()
    pct = df.groupby(group_col)["pred"].rank(pct=True, method="first")
    df["bucket"] = np.minimum((pct * n).apply(np.ceil).astype(int), n).clip(lower=1)
    out = df.groupby("bucket")["y"].agg(mean_outcome="mean", count="size").reset_index()
    return out


# --- quantile ----------------------------------------------------------------------------------
def quantile_calibration_table(metrics: dict) -> pd.DataFrame:
    """Per level: the share of outcomes at or below the predicted quantile."""
    return pd.DataFrame(metrics["quantile"]["calibration"])


def interval_rows(oof: pd.DataFrame, levels) -> pd.DataFrame:
    """Each row's outer interval and middle prediction, sorted by the middle prediction, with
    whether the outcome fell inside, below or above the interval."""
    cols = [level_column(q) for q in levels]
    mid = cols[middle_level(levels)]
    df = oof[["row_id", "fold", "y"]].copy()
    df["interval_low"], df["middle"], df["interval_high"] = (
        oof[cols[0]],
        oof[mid],
        oof[cols[-1]],
    )
    df["where"] = np.select(
        [df["y"] < df["interval_low"], df["y"] > df["interval_high"]],
        ["below", "above"],
        default="inside",
    )
    df = df.sort_values(["middle", "row_id"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "order", np.arange(1, len(df) + 1))
    return df


# --- multi-label -------------------------------------------------------------------------------
def label_scores(metrics: dict) -> pd.DataFrame:
    """One row per label: prevalence and its own binary scores."""
    return pd.DataFrame(metrics["per_label"])


# --- survival ----------------------------------------------------------------------------------
def survival_calibration_table(metrics: dict) -> pd.DataFrame:
    """Per prediction time: mean predicted survival and the observed (Kaplan-Meier) survival."""
    return pd.DataFrame(metrics["survival"]["calibration"])


RISK_GROUPS = ("low risk", "middle", "high risk")


def risk_groups(oof: pd.DataFrame, n_points: int = 60) -> pd.DataFrame:
    """Observed (Kaplan-Meier) survival of the rows in each third of predicted risk (risk = 1 -
    mean predicted survival), on a common time axis: long table of group, time, survival."""
    from dstk.models.survival import km_curve

    cols = [c for c in oof.columns if c.startswith("s_")]
    risk = 1 - oof[cols].to_numpy(dtype=float).mean(axis=1)
    third = pd.qcut(pd.Series(risk).rank(method="first"), 3, labels=list(RISK_GROUPS))
    t, e = oof["y"].to_numpy(dtype=float), oof["event"].to_numpy().astype(bool)
    grid = np.linspace(0, float(np.quantile(t, 0.95)), n_points)
    rows = []
    for g in RISK_GROUPS:
        m = (third == g).to_numpy()
        for x, s in zip(grid, km_curve(t[m], e[m], grid), strict=True):
            rows.append({"group": g, "time": float(x), "survival": float(s), "count": int(m.sum())})
    return pd.DataFrame(rows)


# --- forecasting -------------------------------------------------------------------------------
def forecast_series(oof: pd.DataFrame, group_col: str | None, series=None) -> pd.DataFrame:
    """One series' out-of-fold forecasts against what happened, by target time."""
    rows = oof if not group_col or series is None else oof[oof[group_col] == series]
    out = rows[["row_id", "fold", "target_time", "y", "pred"]].sort_values("target_time")
    return out.reset_index(drop=True)


def error_by_series(oof: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Mean absolute forecast error per series, largest first."""
    err = (oof["y"] - oof["pred"]).abs()
    out = err.groupby(oof[group_col]).agg(mae="mean", count="size")
    return out.sort_values("mae", ascending=False).rename_axis(group_col).reset_index()


# --- unsupervised ------------------------------------------------------------------------------
def cluster_sizes(emb: pd.DataFrame) -> pd.DataFrame:
    """Rows per cluster of the final model, largest first."""
    out = emb["cluster"].value_counts().rename_axis("cluster").reset_index(name="count")
    out["cluster"] = out["cluster"].astype(str)
    return out


def score_distribution(oof: pd.DataFrame) -> pd.DataFrame:
    """Out-of-fold anomaly scores, labelled by the reference labels when there are any."""
    out = oof[["row_id", "fold", "score"]].copy()
    if "y" in oof.columns and oof["y"].notna().any():
        out["reference"] = np.where(oof["y"] == 1, "anomaly", "normal")
    return out
