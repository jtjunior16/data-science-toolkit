"""The dashboard pages. Each takes the Project and renders with Streamlit."""

import pandas as pd
import streamlit as st

from dstk.dashboard import charts
from dstk.dashboard import data as d
from dstk.dashboard.ui import chart, is_dark, run_label, table, tile
from dstk.glossary import TERMS, label, tip
from dstk.metrics import METRICS, hurdle_z
from dstk.models.quantile import middle_level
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
    grid = d.metric_grid(project, run_id)
    over_time = d.metric_over_time(det.oof, project.cfg.dataset.time, p, grid)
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
                    "members",
                    "ensemble_method",
                    "chosen_final",
                    "chosen_by_fold",
                    "seed",
                    "config_hash",
                    "data_hash",
                    "dstk_version",
                    "finished_at",
                )
                if meta.get(k) is not None
            }
        )
        st.write("Features:", ", ".join(meta["features"]))


def _unsupervised_charts(project: d.Project, det: d.RunDetail) -> None:
    task, oof, dark = project.task, det.oof, is_dark()
    run_id = det.meta["run_id"]
    emb = d.explanation(project, run_id, "embedding")
    ref = "reference" if emb is not None and "reference" in emb.columns else None
    if task is ProblemType.CLUSTERING and emb is not None:
        sizes = d.cluster_sizes(emb)
        left, right = st.columns(2)
        with left:
            title = "Training rows on two principal components, by cluster"
            chart(charts.embedding_chart(emb, "cluster", title, dark), emb)
        with right:
            chart(charts.cluster_size_chart(sizes, dark), sizes)
        if ref:
            title = "The same rows by reference label"
            chart(charts.embedding_chart(emb, ref, title, dark), emb)
    elif task is ProblemType.PCA:
        explained = d.explanation(project, run_id, "explained")
        loadings = d.explanation(project, run_id, "loadings")
        if explained is not None:
            left, right = st.columns(2)
            with left:
                chart(charts.explained_chart(explained, dark), explained)
            with right:
                chart(charts.loadings_chart(loadings, dark), loadings)
        if emb is not None:
            title = "Training rows on the first two components" + (
                ", by reference label" if ref else ""
            )
            chart(charts.embedding_chart(emb, ref, title, dark), emb)
    elif task is ProblemType.ANOMALY:
        dist = d.score_distribution(oof)
        left, right = st.columns(2)
        with left:
            chart(charts.anomaly_score_chart(dist, dark), dist)
        if emb is not None:
            with right:
                title = "Training rows on two principal components, by anomaly score"
                chart(charts.embedding_chart(emb, "score", title, dark), emb)


def _task_charts(project: d.Project, det: d.RunDetail) -> None:
    task, m, oof, dark = project.task, det.metrics, det.oof, is_dark()
    if not task.supervised:
        _unsupervised_charts(project, det)
        return
    if task is ProblemType.RANKING:
        col = project.cfg.rank_column()
        ics = d.ic_by_group(oof, col)
        buckets = d.bucket_means(oof, col)
        chart(charts.ic_chart(ics, col, dark), ics)
        left, right = st.columns(2)
        with left:
            chart(charts.bucket_chart(buckets, dark), buckets)
        with right:
            res = d.residuals(oof)
            chart(charts.pred_vs_actual(res, dark), res)
        return
    if task is ProblemType.FORECAST:
        group = project.cfg.dataset.group
        series = None
        if group:
            options = list(dict.fromkeys(oof[group]))
            series = st.selectbox("Series", options)
        rows = d.forecast_series(oof, group, series)
        chart(charts.forecast_chart(rows, str(series) if group else "all rows", dark), rows)
        if group:
            errors = d.error_by_series(oof, group)
            chart(charts.series_error_chart(errors, group, dark), errors)
        return
    if task is ProblemType.SURVIVAL:
        groups = d.risk_groups(oof)
        cal = d.survival_calibration_table(m)
        left, right = st.columns(2)
        with left:
            chart(charts.risk_group_chart(groups, dark), groups)
        with right:
            chart(charts.survival_calibration_chart(cal, dark), cal)
        return
    if task is ProblemType.QUANTILE:
        q = m["quantile"]
        cov = q["coverage"]
        st.caption(
            f"The {q['nominal']:.0%} interval ({q['columns'][0]} to {q['columns'][-1]}) held "
            f"{cov['value']:.1%} of outcomes (95% interval {cov['low']:.1%} to "
            f"{cov['high']:.1%}). {tip('coverage')}"
        )
        rows = d.interval_rows(oof, q["levels"])
        mid = q["columns"][middle_level(q["levels"])]
        chart(charts.interval_chart(rows, q["nominal"], mid, dark), rows)
        cal = d.quantile_calibration_table(m)
        chart(charts.quantile_calibration_chart(cal, dark), cal)
        return
    if task is ProblemType.REGRESSION:
        res = d.residuals(oof)
        left, right = st.columns(2)
        with left:
            chart(charts.pred_vs_actual(res, dark), res)
        with right:
            chart(charts.residual_hist(res, dark), res[["row_id", "fold", "residual"]])
        return
    rel = pd.DataFrame(m["reliability"])
    if task is ProblemType.MULTILABEL:
        scores = d.label_scores(m)
        left, right = st.columns(2)
        with left:
            chart(charts.label_chart(scores, dark), scores)
        with right:
            chart(charts.reliability_chart(rel, False, dark), rel)
        return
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
        conf = d.confusion(oof, m.get("classes"))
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


# --- Features -----------------------------------------------------------------------------------
def features(project: d.Project) -> None:
    st.title("Features")
    res = d.screen_result(project)
    if res is None:
        st.info("No feature screen yet. Run `dstk screen config.yaml`.")
    else:
        _screen_section(project, res)
    st.subheader("Importance across runs")
    st.caption(tip("importance"))
    board = _board(project)
    wide = d.importance_across_runs(project, list(board["run"])) if not board.empty else None
    if wide is None or wide.empty:
        st.caption("No runs with permutation importance yet.")
    else:
        table(
            wide,
            {c: f"Permutation importance in {c}." for c in wide.columns if c != "feature"},
            width="stretch",
        )


def _screen_section(project, res) -> None:
    from dstk.screen import correlated_pairs, signed

    m = res.meta
    st.caption(
        f"Training rows only ({m['rows']:,}), {m['folds']} folds. Signal: "
        f"{m['signal_kinds']['numeric']} for numeric features, "
        f"{m['signal_kinds']['categorical']} for categorical ones. Picking features from this "
        "and scoring on the same rows is mild lookahead: prefer `select:` on a model."
    )
    summary = res.summary
    any_signed = any(signed(project.task, t == "categorical") for t in summary["type"])
    dark = is_dark()
    chart(
        charts.importance_bars(
            summary,
            "signal",
            "Each feature's signal on all training rows (error bars: spread across folds)",
            error="signal_std",
            signed=any_signed,
            dark=dark,
        ),
        summary[["feature", "type", "signal", "signal_std"]],
    )
    top = list(summary["feature"].head(25))
    chart(
        charts.signal_heatmap(
            res.by_fold, "fold", top, any_signed, "Signal in each fold's validation rows", dark
        ),
        res.by_fold,
    )
    if not res.by_period.empty:
        picked = st.multiselect(
            f"Features to follow by {m['period']} (up to 4)",
            list(summary["feature"]),
            default=top[:2],
            max_selections=4,
        )
        if picked:
            data = res.by_period[res.by_period["feature"].isin(picked)]
            chart(charts.period_lines(res.by_period, picked, dark), data)
    st.subheader("Screen")
    table(summary, width="stretch")
    if not res.correlation.empty:
        chart(charts.correlation_heatmap(res.correlation, dark), res.correlation)
        pairs = correlated_pairs(res)
        if len(pairs):
            st.caption(f"{len(pairs)} pair(s) with |Spearman| >= 0.8:")
            table(pairs, width="stretch")


# --- Explainability ------------------------------------------------------------------------------
def explain(project: d.Project) -> None:
    st.title("Explainability")
    board = _board(project)
    if board.empty:
        st.info(NO_RUNS)
        return
    if not project.task.supervised:
        st.info(
            "Unsupervised runs have no target to explain. Model detail shows each run's map of "
            "the rows, cluster sizes, components or anomaly scores."
        )
        return
    runs = list(board["run"])
    run_id = st.selectbox("Run", runs, format_func=lambda r: run_label(project, r))
    dark = is_dark()
    perm = d.explanation(project, run_id, "permutation")
    st.subheader("Permutation importance")
    st.caption(tip("importance"))
    if perm is None:
        st.caption("This run has no permutation importance (explain.permutation: false).")
    else:
        chart(
            charts.importance_bars(
                perm,
                "importance",
                "How much worse the model gets when "
                "each feature is shuffled (error bars: spread across "
                "folds)",
                error="importance_std",
                signed=True,
                dark=dark,
            ),
            perm,
        )
    info = d.shap_info(project, run_id)
    st.subheader("SHAP")
    skipped = d.shap_skipped(project, run_id)
    if not info and skipped:
        st.caption(f"SHAP was skipped for this run: {skipped}")
        return
    if not info:
        st.caption(
            "This run has no SHAP values: install the `explain` extra "
            "(`data-science-toolkit[explain]`) and rerun."
        )
        return
    st.caption(
        f"{tip('shap_value')} Computed with {info['method']} SHAP on {info['rows']} "
        f"training rows, in {info['units']}."
    )
    values = d.explanation(project, run_id, "shap_values")
    data = d.explanation(project, run_id, "shap_data")
    imp = d.explanation(project, run_id, "shap_importance")
    chart(
        charts.importance_bars(
            imp,
            "mean_abs_shap",
            "Average size of each feature's effect on the prediction (mean |SHAP|)",
            dark=dark,
        ),
        imp,
    )
    classes = sorted(values["class"].unique()) if "class" in values else [None]
    cls = st.selectbox("Class", classes) if len(classes) > 1 else classes[0]
    v = values[values["class"] == cls] if cls is not None else values
    feats = list(imp["feature"])
    c1, c2 = st.columns(2)
    feature = c1.selectbox(
        "Feature", feats, help="Dependence: SHAP value against the feature's value."
    )
    merged = v[["row_id", feature]].merge(
        data[["row_id", feature]], on="row_id", suffixes=("_shap", "")
    )
    chart(
        charts.dependence_chart(
            merged[f"{feature}_shap"], merged[feature], feature, info["units"], dark
        ),
        merged.rename(columns={f"{feature}_shap": "shap_value", feature: "feature_value"}),
    )
    row = c2.selectbox("Row", list(v["row_id"]), help="Explain one row's prediction.")
    rows = d.row_contributions(values, data, row, cls)
    key = str(cls) if cls is not None else next(iter(info["base"]))
    base = info["base"].get(key, next(iter(info["base"].values())))
    pred = base + v[v["row_id"] == row][feats].iloc[0].sum()
    chart(charts.contributions_chart(rows, base, pred, info["units"], dark), rows)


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

    from dstk.scoring import sealed_test_result

    result = sealed_test_result(project.cfg)
    if result:
        st.subheader("Sealed test result")
        p = result["primary"]
        s = result["scores"][p]
        st.caption(
            f"{result['model']} ({result['run']}), scored on {result['n_test']:,} test "
            f"rows at {result['scored_at']}. This number is final."
        )
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Test {label(p)}", f"{s['value']:.4g}", help=tip(p))
        c2.metric(f"Cross-validated {label(p)}", f"{result['cv_value']:.4g}", help=tip("oof"))
        tile(c3, "skill_z", result["skill"]["z"], "{:.2f}")
        scores = pd.DataFrame([{"metric": k, **v} for k, v in result["scores"].items()])
        table(scores, {"metric": "Which metric (see the Glossary page)."}, width="stretch")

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
    "features": "Features and explanations",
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
    "features": ("Features", features),
    "explain": ("Explainability", explain),
    "integrity": ("Integrity", integrity),
    "glossary": ("Glossary", glossary),
}
