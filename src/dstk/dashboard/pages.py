"""The dashboard pages. Each takes the Project and renders with Streamlit."""

import pandas as pd
import streamlit as st

from dstk.dashboard import charts
from dstk.dashboard import data as d
from dstk.dashboard.ui import chart, is_dark, run_label, table, tile
from dstk.glossary import TERMS, label, tip
from dstk.metrics import METRICS, hurdle_z
from dstk.problem import ProblemType

NO_RUNS = "No runs yet. Score some models first: `dstk run config.yaml`."


def _board(project: d.Project, include_checks: bool = False) -> pd.DataFrame:
    return d.leaderboard(project, include_checks)


# --- Leaderboard -----------------------------------------------------------------------------
def leaderboard(project: d.Project) -> None:
    st.title("Leaderboard")
    st.caption(
        f"{project.cfg.project.name} · {project.task.value} · every score is out-of-fold. "
        "Hover a column header or tile for its definition."
    )
    checks = st.toggle("Include reproduction checks", value=False)
    board = _board(project, checks)
    if board.empty:
        st.info(NO_RUNS)
        return
    p = project.primary
    n = project.store.n_trials()
    c1, c2, c3, c4 = st.columns(4)
    tile(c1, "n_trials", n, "{:,.0f}")
    tile(c2, "hurdle_z", hurdle_z(max(n, 1)), "{:.2f}")
    beats = board[board["beats_luck"] & (board["kind"] == "trial")]
    c3.metric("Runs beating luck", f"{len(beats)} of {len(board)}", help=tip("beats_luck"))
    best = board.iloc[0]
    c4.metric(f"Best {label(p)}", f"{best[p]:.4g}", help=f"{best['model']}: {tip(p)}")
    chart(
        charts.leaderboard_chart(board, p, METRICS[p].greater_is_better, is_dark()),
        board[["model", p, f"{p}_low", f"{p}_high", "null", "skill_z", "beats_luck"]],
    )
    st.subheader("All runs")
    table(d.leaderboard_table(board, project), width="stretch")


# --- Model detail ----------------------------------------------------------------------------
def detail(project: d.Project) -> None:
    st.title("Model detail")
    board = _board(project, include_checks=True)
    if board.empty:
        st.info(NO_RUNS)
        return
    runs = list(board["run"])
    run_id = st.selectbox("Run", runs, format_func=lambda r: run_label(project, r))
    det = d.run_detail(project, run_id)
    m, meta = det.metrics, det.meta
    p = m["primary"]
    st.caption(
        f"{meta['model']} ({meta['family']}) · {meta['validation']} validation, "
        f"{meta['n_folds']} folds · {m['n_rows']:,} out-of-fold rows · "
        f"{meta['n_features']} features · {meta['kind']}"
    )
    scores = m["scores"]
    cols = st.columns(len(scores))
    for col, (name, s) in zip(cols, scores.items(), strict=True):
        tile(col, name, s["value"])
    c1, c2, c3 = st.columns(3)
    tile(c1, "null", m["skill"]["null_value"])
    tile(c2, "skill_z", m["skill"]["z"], "{:.2f}")
    tile(c3, "improvement", m["skill"]["improvement"])
    with st.expander("Scores with 95% intervals"):
        table(
            d.scores_table(m).rename(columns={"metric": "metric"}),
            {"metric": "Which metric; hover the Glossary page for each definition."},
        )

    folds = d.fold_scores(m)
    chart(charts.fold_chart(folds, p, is_dark()), folds)
    _task_charts(project, det)
    over_time = d.metric_over_time(det.oof, project.cfg.dataset.time, p)
    if not over_time.empty:
        chart(
            charts.metric_time_chart(over_time, project.cfg.dataset.time, p, is_dark()), over_time
        )
    st.subheader("Folds")
    table(det.folds, width="stretch")
    with st.expander("Run settings"):
        st.json(
            {
                k: meta[k]
                for k in (
                    "model",
                    "params",
                    "preprocess_override",
                    "classification",
                    "seed",
                    "config_hash",
                    "data_hash",
                    "dstk_version",
                    "finished_at",
                )
                if k in meta
            }
        )
        st.write("Features:", ", ".join(meta["features"]))


def _task_charts(project: d.Project, det: d.RunDetail) -> None:
    task, m, oof, dark = project.task, det.metrics, det.oof, is_dark()
    if task is ProblemType.REGRESSION:
        res = d.residuals(oof)
        left, right = st.columns(2)
        with left:
            chart(charts.pred_vs_actual(res, dark), res)
        with right:
            chart(charts.residual_hist(res, dark), res[["row_id", "fold", "residual"]])
        return
    rel = pd.DataFrame(m["reliability"])
    if task is ProblemType.BINARY:
        roc = d.roc_points(oof)
        left, right = st.columns(2)
        with left:
            chart(charts.roc_chart(roc, m["scores"]["roc_auc"]["value"], dark), roc)
        with right:
            chart(charts.reliability_chart(rel, False, dark), rel)
        dist = oof[["row_id", "y_label", "pred"]]
        chart(charts.score_distribution(oof, m["classes"], dark), dist)
    else:
        conf = d.confusion(oof)
        left, right = st.columns(2)
        with left:
            chart(charts.confusion_chart(conf, dark), conf)
        with right:
            chart(charts.reliability_chart(rel, True, dark), rel)


# --- Compare ------------------------------------------------------------------------------------
def compare(project: d.Project) -> None:
    st.title("Compare")
    board = _board(project)
    if len(board) < 2:
        st.info("Compare needs at least two runs. " + NO_RUNS)
        return
    runs = list(board["run"])
    picked = st.multiselect(
        f"Runs (2 to {charts.MAX_COMPARE}, colours follow the order you pick)",
        runs,
        default=runs[:2],
        max_selections=charts.MAX_COMPARE,
        format_func=lambda r: run_label(project, r),
    )
    if len(picked) < 2:
        st.info("Pick at least two runs.")
        return
    metrics = project.metric_names()
    metric = st.selectbox(
        "Metric",
        metrics,
        index=metrics.index(project.primary),
        format_func=label,
        help="Hover the Glossary page for definitions.",
    )
    st.caption(tip(metric))
    long = d.compare_scores(project, picked)
    dark = is_dark()
    chart(
        charts.compare_dots(long, metric, picked, dark),
        long[long["metric"] == metric][["model", "value", "low", "high", "run"]],
    )
    folds = d.compare_folds(project, picked, metric)
    chart(charts.compare_folds_chart(folds, metric, picked, dark), folds)

    st.subheader("Paired difference")
    st.caption(tip("difference"))
    c1, c2 = st.columns(2)
    a = c1.selectbox("First run", picked, index=0, format_func=lambda r: run_label(project, r))
    b = c2.selectbox("Second run", picked, index=1, format_func=lambda r: run_label(project, r))
    if a == b:
        st.info("Pick two different runs.")
    else:
        diff = d.paired_difference(project, a, b, metric, samples=project.cfg.run.bootstrap or 500)
        name_a, name_b = (project.store.meta(r)["label"] for r in (a, b))
        chart(charts.difference_chart(diff, name_a, name_b, dark), pd.DataFrame([diff]))

    st.subheader("All metrics")
    wide = long.pivot(index="metric", columns="model", values="value").reset_index()
    table(
        wide,
        {c: f"{c}: the metric on all out-of-fold rows." for c in wide.columns if c != "metric"}
        | {"metric": "Which metric (see the Glossary page)."},
    )


# --- Integrity ----------------------------------------------------------------------------------
def integrity(project: d.Project) -> None:
    st.title("Integrity")
    st.caption(
        "How much searching has happened, what a result must clear to beat luck, whether the "
        "sealed test set is still unseen, whether runs reproduce, and what was decided in advance."
    )
    trials = d.trials(project)
    n = len(trials)
    board = _board(project)
    c1, c2, c3, c4 = st.columns(4)
    tile(c1, "n_trials", n, "{:,.0f}")
    tile(c2, "hurdle_z", hurdle_z(max(n, 1)), "{:.2f}")
    beating = int(board["beats_luck"].sum()) if not board.empty else 0
    c3.metric("Runs beating luck", f"{beating}", help=tip("beats_luck"))
    info = project.guard.info()
    c4.metric(label("test_set"), "opened" if info else "sealed", help=tip("test_set"))
    if info:
        st.warning(
            f"The sealed test set was opened at {info.get('opened_at')} "
            f"({info.get('note') or 'no note'}). Results on it are final; a rerun would no "
            "longer be an unbiased test."
        )
    if n:
        chart(charts.trials_chart(trials, is_dark()), trials)
    else:
        st.info(NO_RUNS)

    st.subheader("Reproduction checks")
    checks = d.checks(project)
    if checks.empty:
        st.caption("None yet. Rerun a saved run with `dstk run config.yaml --reproduce RUN`.")
    else:
        failed = checks[~checks["matches"]]
        if len(failed):
            st.error(f"{len(failed)} check(s) did not reproduce.")
        table(checks, width="stretch")

    st.subheader("Pre-registered decisions")
    st.caption(tip("decision"))
    decisions = d.decisions(project)
    if not decisions:
        st.info(f"No decisions recorded in {project.decisions_path}.")
    for dec in decisions:
        with st.expander(f"{dec.date}  {dec.title}"):
            st.markdown(dec.body)


# --- Glossary -----------------------------------------------------------------------------------
GROUPS = {
    "metric": "Metrics",
    "run": "Run fields",
    "validation": "Validation",
    "integrity": "Integrity",
    "chart": "Chart terms",
}


def glossary(project: d.Project) -> None:
    st.title("Glossary")
    st.caption(
        "Every metric, column and term the dashboard shows. The same text appears when "
        "you hover a column header or tile."
    )
    query = st.text_input("Search", placeholder="e.g. calibration, hurdle, fold").lower()
    for group, title in GROUPS.items():
        rows = [
            {"term": t.label, "key": k, "definition": t.short, "how to read": t.read}
            for k, t in TERMS.items()
            if t.group == group and (not query or query in f"{k} {t.label} {t.short}".lower())
        ]
        if rows:
            st.subheader(title)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


PAGES = {
    "leaderboard": ("Leaderboard", leaderboard),
    "detail": ("Model detail", detail),
    "compare": ("Compare", compare),
    "integrity": ("Integrity", integrity),
    "glossary": ("Glossary", glossary),
}
