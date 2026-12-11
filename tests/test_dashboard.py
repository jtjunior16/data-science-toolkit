"""Dashboard: every page renders for every task, and every term it shows is defined."""

import os

import numpy as np
import pandas as pd
import pytest
import yaml

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

from dstk.dashboard import charts  # noqa: E402
from dstk.dashboard import data as d  # noqa: E402
from dstk.demo import (  # noqa: E402
    BUNDLED,
    anomaly_config,
    bundled_config,
    demo_config,
    iris_config,
    make_anomalies,
    make_iris,
    make_multilabel,
    make_panel,
    make_ranking_panel,
    make_series,
    make_tabular,
    multilabel_config,
    quantile_config,
    ranking_config,
    series_config,
)
from dstk.glossary import TERMS, missing, tip  # noqa: E402
from dstk.metrics import METRICS  # noqa: E402
from dstk.run import reproduce, run_models  # noqa: E402

PAGES = ["leaderboard", "detail", "compare", "features", "explain", "integrity", "glossary"]
FAST = {"bootstrap": 50}
FAST_EXPLAIN = {"repeats": 1, "shap_rows": 20, "background_rows": 10}


def _project(root, raw, df, models):
    root.mkdir()
    df.to_parquet(root / "data.parquet", index=False)
    raw = {
        **raw,
        "data": {"path": "data.parquet"},
        "run": FAST,
        "models": models,
        "explain": FAST_EXPLAIN,
    }
    (root / "config.yaml").write_text(yaml.safe_dump(raw))
    return root / "config.yaml"


@pytest.fixture(scope="module")
def projects(tmp_path_factory):
    base = tmp_path_factory.mktemp("dash")
    out = {}
    small_rf = {"model": "random_forest", "params": {"n_estimators": 30}}
    for name, models in (
        ("diabetes", ["mean", "ridge", small_rf]),
        ("breast_cancer", ["majority", "logistic", small_rf]),
        ("wine", ["majority", "logistic"]),
    ):
        out[name] = _project(
            base / name, bundled_config(name, "data.parquet"), BUNDLED[name](), models
        )
    panel = {
        "project": {"name": "panel"},
        "task": "regression",
        "dataset": {
            "row_id": "id",
            "time": "date",
            "group": "group",
            "target": "target",
            "split": "split",
        },
        "validation": {"period": "quarter"},
    }
    out["panel"] = _project(base / "panel", panel, make_panel(), ["mean", "ridge"])
    out["ranking"] = _project(
        base / "ranking",
        ranking_config("data.parquet"),
        make_ranking_panel(n_entities=30, n_dates=40),
        ["mean", "ridge"],
    )
    out["quantile"] = _project(
        base / "quantile",
        quantile_config("data.parquet"),
        BUNDLED["diabetes"](),
        ["marginal", "ridge", "linear_quantile"],
    )
    out["ordinal"] = _project(
        base / "ordinal",
        demo_config("ordinal", "data.parquet"),
        make_tabular("ordinal", n=400),
        ["majority", "ridge", "logistic"],
    )
    out["multilabel"] = _project(
        base / "multilabel",
        multilabel_config("data.parquet"),
        make_multilabel(n=300),
        ["majority", "logistic", {"model": "random_forest", "params": {"n_estimators": 200}}],
    )
    out["survival"] = _project(
        base / "survival",
        demo_config("survival", "data.parquet"),
        make_tabular("survival", n=400),
        ["kaplan_meier", "cox", "weibull"],
    )
    fc = series_config("data.parquet")
    fc["forecast"]["season"] = None
    out["forecast"] = _project(
        base / "forecast", fc, make_series(n_series=3, n_weeks=80), ["naive", "ridge", "hist_gb"]
    )
    for task in ("clustering", "pca"):
        out[task] = _project(
            base / task,
            iris_config("data.parquet", task),
            make_iris(),
            ["one_cluster", "kmeans"] if task == "clustering" else ["no_components", "pca"],
        )
    out["anomaly"] = _project(
        base / "anomaly",
        anomaly_config("data.parquet"),
        make_anomalies(n=300),
        ["constant_score", "isolation_forest"],
    )
    for path in out.values():
        cfg = d.load_config(path)
        results = run_models(cfg)
        from dstk.run import prepare
        from dstk.screen import save, screen

        save(screen(prepare(cfg)), d.RunStore.for_config(cfg).root)
        if path.parent.name == "diabetes":
            reproduce(cfg, results[1].run_id)
            docs = path.parent / "docs"
            docs.mkdir()
            (docs / "decisions.md").write_text(
                "# Decisions\n\n## 2026-12-11: Ridge vs random forest\nAsked: which?\n"
                "Chose: RF must beat ridge with a paired interval excluding 0.\n"
            )
    return out


def _page_script():
    import os

    from dstk.dashboard.app import run_page

    run_page(os.environ["DSTK_PAGE"])


TASKS = [
    "diabetes",
    "breast_cancer",
    "wine",
    "panel",
    "ranking",
    "quantile",
    "ordinal",
    "multilabel",
    "survival",
    "forecast",
    "clustering",
    "pca",
    "anomaly",
]


@pytest.mark.parametrize("page", PAGES)
@pytest.mark.parametrize("name", TASKS)
def test_every_page_renders(projects, monkeypatch, name, page):
    monkeypatch.setenv("DSTK_CONFIG", str(projects[name]))
    monkeypatch.setenv("DSTK_PAGE", page)
    at = AppTest.from_function(_page_script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    unsupervised = name in ("clustering", "pca", "anomaly")
    if unsupervised and page == "explain":
        assert at.info  # no target to explain: a note instead of charts
    elif page in ("leaderboard", "detail", "compare", "features", "explain", "integrity"):
        assert len(at.get("plotly_chart")) >= 1


def test_the_app_opens_on_the_leaderboard(projects, monkeypatch):
    monkeypatch.setenv("DSTK_CONFIG", str(projects["diabetes"]))
    app = os.path.join(os.path.dirname(d.__file__), "app.py")
    at = AppTest.from_file(app, default_timeout=120).run()
    assert not at.exception
    assert at.title[0].value == "Leaderboard"


def test_pages_say_when_there_are_no_runs(tmp_path, monkeypatch):
    path = _project(
        tmp_path / "empty", bundled_config("wine", "data.parquet"), BUNDLED["wine"](), ["majority"]
    )
    monkeypatch.setenv("DSTK_CONFIG", str(path))
    for page in ("leaderboard", "detail", "compare", "explain", "integrity"):
        monkeypatch.setenv("DSTK_PAGE", page)
        at = AppTest.from_function(_page_script, default_timeout=60).run()
        assert not at.exception and at.info, page


def _shown_columns(project: d.Project) -> set[str]:
    """Every column and tile key the pages show for this project."""
    board = d.leaderboard(project)
    shown = set(d.leaderboard_table(board, project).columns)
    p = project.primary
    shown |= {
        p,
        f"{p}_low",
        f"{p}_high",
        "null",
        "skill_z",
        "beats_luck",
        "improvement",
        "n_trials",
        "hurdle_z",
        "test_set",
    }
    runs = list(board["run"])
    det = d.run_detail(project, runs[1])
    shown |= set(d.scores_table(det.metrics).columns) | set(det.metrics["scores"])
    shown |= set(d.fold_scores(det.metrics).columns) | set(det.folds.columns)
    if project.task.value in ("regression", "ranking"):
        shown |= set(d.residuals(det.oof).columns)
    if project.task.value == "ranking":
        col = project.cfg.rank_column()
        shown |= set(d.ic_by_group(det.oof, col).columns) | set(d.bucket_means(det.oof, col))
    elif project.task.value == "quantile":
        q = det.metrics["quantile"]
        shown |= set(d.interval_rows(det.oof, q["levels"]).columns) | {"coverage"}
        shown |= set(d.quantile_calibration_table(det.metrics).columns) | set(q["columns"])
    elif not project.task.supervised:
        emb = d.explanation(project, runs[1], "embedding")
        shown |= set(emb.columns) | set(det.oof.columns)
        if project.task.value == "clustering":
            shown |= set(d.cluster_sizes(emb).columns)
        elif project.task.value == "pca":
            pca_run = board[board["model"] == "pca"]["run"].iloc[0]
            for name in ("explained", "loadings"):
                shown |= set(d.explanation(project, pca_run, name).columns)
        else:
            shown |= set(d.score_distribution(det.oof).columns)
    elif project.task.value == "forecast":
        group = project.cfg.dataset.group
        shown |= set(d.forecast_series(det.oof, group, det.oof[group].iloc[0]).columns)
        shown |= set(d.error_by_series(det.oof, group).columns) - {group}
    elif project.task.value == "survival":
        shown |= set(d.risk_groups(det.oof).columns)
        shown |= set(d.survival_calibration_table(det.metrics).columns)
        shown |= set(det.metrics["survival"]["columns"]) | {"event"}
    elif project.task.value == "multilabel":
        shown |= set(pd.DataFrame(det.metrics["reliability"]).columns)
        shown |= set(d.label_scores(det.metrics).columns)
    elif project.task.value != "regression":
        shown |= set(pd.DataFrame(det.metrics["reliability"]).columns)
        if project.task.value == "binary":
            shown |= set(d.roc_points(det.oof).columns) | {"row_id", "y_label", "pred"}
        else:
            shown |= set(d.confusion(det.oof, det.metrics["classes"]).columns)
    grid = d.metric_grid(project, runs[1])
    shown |= set(d.metric_over_time(det.oof, project.cfg.dataset.time, p, grid).columns)
    shown |= set(d.trials(project).columns) | set(d.checks(project).columns)
    shown |= set(d.compare_scores(project, runs[:2]).columns)
    shown |= set(d.compare_folds(project, runs[:2], p).columns)
    shown |= set(d.paired_difference(project, runs[0], runs[1], p, samples=20))
    from dstk.screen import correlated_pairs

    res = d.screen_result(project)
    for frame in (res.summary, res.by_fold, res.by_period, res.correlation, correlated_pairs(res)):
        shown |= set(frame.columns)
    shown |= {"importance"}
    if not project.task.supervised:  # no permutation importance or SHAP without a target
        from dstk.loaders import load_data

        features = set(project.cfg.dataset.feature_columns(load_data(project.cfg)))
        return shown - {project.cfg.dataset.time} - features  # loadings name the features
    for name in ("permutation", "shap_importance"):
        shown |= set(d.explanation(project, runs[1], name).columns)
    values = d.explanation(project, runs[1], "shap_values")
    data = d.explanation(project, runs[1], "shap_data")
    cls = values["class"].iloc[0] if "class" in values else None
    shown |= set(d.row_contributions(values, data, values["row_id"].iloc[0], cls).columns)
    shown |= {"row_id", "shap_value", "feature_value"}  # dependence chart table
    return shown - {project.cfg.dataset.time}  # the dataset's own time column


@pytest.mark.parametrize("name", TASKS)
def test_every_shown_term_is_defined(projects, name):
    project = d.Project.load(projects[name])
    assert missing(_shown_columns(project)) == []


def test_glossary_entries_are_complete():
    for key, t in TERMS.items():
        assert t.label and len(t.short) > 10, key
    assert all(tip(m) for m in METRICS)
    assert tip("rmse_low").startswith("Lower end")


def test_roc_points_and_confusion(projects):
    project = d.Project.load(projects["breast_cancer"])
    run = d.leaderboard(project)["run"].iloc[0]
    det = d.run_detail(project, run)
    roc = d.roc_points(det.oof)
    area = float(np.sum(np.diff(roc["fpr"]) * roc["tpr"].to_numpy()[1:]))
    assert area == pytest.approx(det.metrics["scores"]["roc_auc"]["value"], abs=0.01)
    wine = d.Project.load(projects["wine"])
    conf = d.confusion(d.run_detail(wine, d.leaderboard(wine)["run"].iloc[0]).oof)
    assert np.allclose(conf.groupby("actual_class")["share"].sum(), 1)


def test_paired_difference_and_integrity_tables(projects):
    project = d.Project.load(projects["diabetes"])
    board = d.leaderboard(project)
    best, null = board["run"].iloc[0], board[board["model"] == "mean"]["run"].iloc[0]
    diff = d.paired_difference(project, best, null, "rmse", samples=200)
    assert diff["difference"] < 0 and diff["high"] < 0  # clearly better than the mean
    trials = d.trials(project)
    assert list(trials["trial"]) == [1, 2, 3] and trials["hurdle_z"].is_monotonic_increasing
    checks = d.checks(project)
    assert len(checks) == 1 and bool(checks["matches"].iloc[0])
    (dec,) = d.decisions(project)
    assert dec.date == "2026-12-11" and "paired interval" in dec.body


def test_charts_respect_the_series_cap():
    long = pd.DataFrame(
        [
            {
                "run": f"r{i}",
                "model": f"m{i}",
                "metric": "rmse",
                "value": i,
                "low": i - 1,
                "high": i + 1,
            }
            for i in range(4)
        ]
    )
    fig = charts.compare_dots(long, "rmse", [f"r{i}" for i in range(4)])
    colors = {t.marker.color for t in fig.data}
    assert colors == set(charts.LIGHT["series"])
    assert charts.palette(True)["series"] != charts.palette(False)["series"]


def test_cli_dashboard_launches_streamlit(projects, monkeypatch):
    import subprocess

    from dstk.cli import main

    calls = []
    monkeypatch.setattr(subprocess, "call", lambda cmd: calls.append(cmd) or 0)
    assert main(["dashboard", str(projects["wine"]), "--headless", "--port", "8600"]) == 0
    cmd = calls[0]
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[-2:] == [
        "--config",
        str(projects["wine"].resolve()),
    ]
    assert "8600" in cmd and "--server.headless" in cmd


def test_quantile_interval_rows_and_charts(projects):
    project = d.Project.load(projects["quantile"])
    board = d.leaderboard(project)
    best, null = board["run"].iloc[0], board[board["model"] == "marginal"]["run"].iloc[0]
    det = d.run_detail(project, best)
    q = det.metrics["quantile"]
    rows = d.interval_rows(det.oof, q["levels"])
    assert rows["middle"].is_monotonic_increasing
    assert (rows["interval_low"] <= rows["interval_high"]).all()
    inside = (rows["where"] == "inside").mean()
    assert inside == pytest.approx(q["coverage"]["value"])
    assert charts.interval_chart(rows, q["nominal"], "q50").data
    assert charts.quantile_calibration_chart(d.quantile_calibration_table(det.metrics)).data
    diff = d.paired_difference(project, best, null, "pinball", samples=100)
    assert diff["difference"] < 0 and diff["high"] < 0  # clearly better than the null


def test_ordinal_confusion_keeps_the_class_order(projects):
    project = d.Project.load(projects["ordinal"])
    det = d.run_detail(project, d.leaderboard(project)["run"].iloc[0])
    conf = d.confusion(det.oof, det.metrics["classes"])
    assert list(dict.fromkeys(conf["actual_class"])) == ["1", "2", "3", "4", "5"]


def test_multilabel_label_scores_and_chart(projects):
    project = d.Project.load(projects["multilabel"])
    det = d.run_detail(project, d.leaderboard(project)["run"].iloc[0])
    scores = d.label_scores(det.metrics)
    assert list(scores["label"]) == ["tag_a", "tag_b", "tag_c", "tag_d"]
    assert charts.label_chart(scores).data
    assert d.truth(det.oof).shape == (len(det.oof), 4)


def test_survival_risk_groups_are_ordered(projects):
    project = d.Project.load(projects["survival"])
    board = d.leaderboard(project)
    det = d.run_detail(project, board[board["model"] == "cox"]["run"].iloc[0])
    groups = d.risk_groups(det.oof)
    late = groups[groups["time"] == groups["time"].max()].set_index("group")["survival"]
    assert late["low risk"] > late["middle"] > late["high risk"]
    assert charts.risk_group_chart(groups).data


def test_forecast_series_and_errors(projects):
    project = d.Project.load(projects["forecast"])
    det = d.run_detail(project, d.leaderboard(project)["run"].iloc[0])
    rows = d.forecast_series(det.oof, "store", "s1")
    assert rows["target_time"].is_monotonic_increasing and len(rows) > 0
    errors = d.error_by_series(det.oof, "store")
    assert set(errors["store"]) == {"s0", "s1", "s2"} and errors["mae"].is_monotonic_decreasing
    assert charts.forecast_chart(rows, "s1").data and charts.series_error_chart(errors, "store")


def test_unsupervised_tables(projects):
    clu = d.Project.load(projects["clustering"])
    run = d.leaderboard(clu)["run"].iloc[0]
    emb = d.explanation(clu, run, "embedding")
    assert {"map_x", "map_y", "cluster", "reference"} <= set(emb.columns)
    assert d.cluster_sizes(emb)["count"].sum() == len(emb)
    assert charts.embedding_chart(emb, "cluster", "t").data
    pca = d.Project.load(projects["pca"])
    run = d.leaderboard(pca)["run"].iloc[0]
    assert charts.loadings_chart(d.explanation(pca, run, "loadings")).data
    an = d.Project.load(projects["anomaly"])
    det = d.run_detail(an, d.leaderboard(an)["run"].iloc[0])
    dist = d.score_distribution(det.oof)
    assert set(dist["reference"]) == {"normal", "anomaly"}
    assert charts.anomaly_score_chart(dist).data
