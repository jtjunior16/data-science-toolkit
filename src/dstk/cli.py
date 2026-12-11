"""Command line: `data-science-toolkit` (alias `dstk`).

  dstk check config.yaml          load the data and run the data checks
  dstk features config.yaml       build the configured features and leakage-test each one
  dstk folds config.yaml          show the sealed test set and the cross-validation folds
  dstk screen config.yaml         screen features: signal by fold and period, overlap, VIF
  dstk run config.yaml            cross-validate the configured models and save each run
  dstk runs config.yaml           the leaderboard of saved runs, with the luck hurdle
  dstk score config.yaml RUN      score new data with a saved run
  dstk test config.yaml RUN --yes score the sealed test set with a saved run (once, ever)
  dstk dashboard config.yaml      open the local dashboard (needs the `dashboard` extra)
  dstk demo regression out.parquet  write a demo dataset (and a config next to it)

Later build steps add `run`, `dashboard` and `new`.
"""

import argparse
import sys
from pathlib import Path

import yaml

from dstk._version import __version__
from dstk.checks import run_checks
from dstk.config import load_config
from dstk.demo import BUNDLED
from dstk.loaders import load_data
from dstk.problem import ProblemType


def cmd_check(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    df = load_data(cfg)
    report = run_checks(df, cfg)
    print(f"{cfg.project.name} ({cfg.task.value})")
    print(report.format())
    if not report.ok:
        return 1
    if args.strict and report.warnings:
        return 1
    return 0


def cmd_features(args: argparse.Namespace) -> int:
    from dstk.features import build_features, leakage_test, plan_features

    cfg = load_config(args.config)
    df = load_data(cfg)
    built, new = build_features(df, cfg)
    specs = {s.name: s for s in plan_features(cfg)}
    results = leakage_test(df, cfg)
    print(f"{cfg.project.name}: {len(new)} feature(s) built, {len(df):,} rows")
    failed = 0
    for r in results:
        mark = {True: "ok  ", False: "LEAK", None: "skip"}[r.passed]
        failed += r.passed is False
        missing = built[r.feature].isna().mean()
        print(f"  {mark} {r.feature:30} {specs[r.feature].source}  ({missing:.0%} missing)")
        if r.passed is False:
            print(f"       {r.detail}")
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        built.to_parquet(out, index=False)
        print(f"wrote {out}")
    return 1 if failed else 0


def cmd_folds(args: argparse.Namespace) -> int:
    import pandas as pd

    from dstk.sealed import SealedGuard, assign_split, split_summary
    from dstk.splits import describe_folds, make_splits, resolve_method, validate_folds

    cfg = load_config(args.config)
    df = load_data(cfg)
    if cfg.task.value == "forecast":  # targets lie ahead of each row: purge by target time
        from dstk.forecast import forecast_frame, split_config

        df, _ = forecast_frame(df, cfg)
        cfg = split_config(cfg)
    labels = assign_split(df, cfg)
    folds = make_splits(df, cfg, labels)
    validate_folds(df, cfg, folds, labels)
    s = split_summary(labels)
    guard = SealedGuard.for_config(cfg)
    status = "OPENED (already used)" if guard.used else "sealed"
    print(f"{cfg.project.name}: {resolve_method(cfg)} validation, {len(folds)} fold(s)")
    print(f"  rows: {s['train']:,} train, {s['test']:,} test ({status}), {s['gap']:,} gap")
    if not folds:
        print("  no folds: check the validation settings")
        return 1
    table = describe_folds(df, cfg, folds)
    for c in table.columns:
        if pd.api.types.is_datetime64_any_dtype(table[c]):
            table[c] = table[c].dt.strftime("%Y-%m-%d")
    print(table.to_string(index=False))
    return 0


def _fmt(v) -> str:
    return "-" if v is None or (isinstance(v, float) and v != v) else f"{v:.4g}"


def cmd_run(args: argparse.Namespace) -> int:
    from dstk.metrics import hurdle_z
    from dstk.run import reproduce, run_models
    from dstk.store import RunStore

    cfg = load_config(args.config)
    if args.reproduce:
        r = reproduce(cfg, args.reproduce)
        verdict = "MATCHES" if r["matches"] else "DIFFERS"
        print(f"reproduce {r['run']}: {verdict}")
        print(
            f"  {r['metric']}: was {_fmt(r['was'])}, now {_fmt(r['now'])}; "
            f"max prediction difference {r['max_abs_pred_diff']:.3g}; "
            f"same data: {'yes' if r['data_same'] else 'NO'}"
        )
        print(f"  saved as {r['check']} (a check, not a trial)")
        return 0 if r["matches"] else 1
    models = args.models.split(",") if args.models else None
    results = run_models(cfg, models)
    n = RunStore.for_config(cfg).n_trials()
    primary = results[0].metrics["primary"]
    print(
        f"{cfg.project.name} ({cfg.task.value}): {len(results)} run(s), "
        f"{results[0].meta['n_folds']} folds of {results[0].meta['validation']}"
    )
    print(f"  {'model':16} {primary:>9} {'95% interval':>21} {'skill z':>8}  run")
    for r in results:
        s, sk = r.metrics["scores"][primary], r.metrics["skill"]
        interval = f"[{_fmt(s['low'])}, {_fmt(s['high'])}]"
        print(f"  {r.label:16} {_fmt(s['value']):>9} {interval:>21} {_fmt(sk['z']):>8}  {r.run_id}")
    print(
        f"  {n} trial(s) so far: skill z must exceed {hurdle_z(n):.2f} to beat luck "
        "(dstk runs shows who does)"
    )
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    from dstk.metrics import hurdle_z
    from dstk.store import RunStore

    cfg = load_config(args.config)
    store = RunStore.for_config(cfg)
    board = store.leaderboard(include_checks=args.checks)
    if board.empty:
        print(f"no runs in {store.root}")
        return 0
    n = store.n_trials()
    primary = board["metric"].iloc[0]
    print(
        f"{cfg.project.name}: {len(board)} run(s), {n} trial(s); "
        f"luck hurdle: skill z > {hurdle_z(max(n, 1)):.2f}"
    )
    cols = [
        "model",
        "family",
        primary,
        f"{primary}_low",
        f"{primary}_high",
        "skill_z",
        "p_beats_luck",
        "beats_luck",
        "run",
    ]
    shown = board.head(args.top)[cols].copy()
    for c in cols:
        if shown[c].dtype.kind == "f":
            shown[c] = shown[c].map(_fmt)
    shown["beats_luck"] = shown["beats_luck"].map({True: "yes", False: "no"})
    print(shown.to_string(index=False))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    import pandas as pd

    from dstk.loaders import load_csv, load_parquet
    from dstk.scoring import score_new
    from dstk.store import RunStore

    cfg = load_config(args.config)
    if args.data:
        path = Path(args.data)
        df = load_csv(path) if path.suffix.lower() == ".csv" else load_parquet(path)
        t = cfg.dataset.time
        if t and t in df.columns:
            df[t] = pd.to_datetime(df[t])
    else:
        df = load_data(cfg)
    res = score_new(cfg, args.run, df, since=args.since)
    out = (
        Path(args.out)
        if args.out
        else (
            RunStore.for_config(cfg).path(args.run)
            / f"scores-{pd.Timestamp.now():%Y%m%d-%H%M%S}.parquet"
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".csv":
        res.predictions.to_csv(out, index=False)
    else:
        res.predictions.to_parquet(out, index=False)
    print(f"scored {len(res.predictions):,} rows with {args.run}; wrote {out}")
    if res.checks is not None:
        flagged = [f for f in res.checks.warnings if f.check in ("drift", "unknown_categories")]
        for f in flagged:
            print(f"  WARNING {f.check} [{f.column}]: {f.message}")
        if not flagged:
            print("  no drift or unknown categories against the training rows")
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    from dstk.scoring import score_test
    from dstk.sealed import SealedGuard

    cfg = load_config(args.config)
    guard = SealedGuard.for_config(cfg)
    if guard.used:
        info = guard.info() or {}
        print(
            f"error: the sealed test set was already opened ({info.get('opened_at')}). "
            "It is scored once; see the Integrity page.",
            file=sys.stderr,
        )
        return 1
    if not args.yes:
        print(
            f"This scores the sealed test set with {args.run}. It can be done once: after "
            "this, the test set is no longer an unbiased check of any later model. "
            "Rerun with --yes to go ahead."
        )
        return 1
    r = score_test(cfg, args.run, note=args.note or "")
    p = r["primary"]
    s = r["scores"][p]
    print(f"sealed test, {r['model']} ({r['run']}): {r['n_test']:,} test rows")
    print(
        f"  {p}: {_fmt(s['value'])} [{_fmt(s['low'])}, {_fmt(s['high'])}]   "
        f"cross-validated: {_fmt(r['cv_value'])}"
    )
    print(f"  null model {_fmt(r['skill']['null_value'])}, skill z {_fmt(r['skill']['z'])}")
    print("  recorded; the test set is now opened for good")
    return 0


def cmd_dashboard(args: argparse.Namespace) -> int:
    import subprocess

    from dstk._optional import require

    require("streamlit", extra="dashboard")
    require("plotly", extra="dashboard")
    config = Path(args.config).resolve()
    load_config(config)  # fail here, not inside the app, on a bad config
    app = Path(__file__).resolve().parent / "dashboard" / "app.py"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app),
        "--server.port",
        str(args.port),
        "--browser.gatherUsageStats",
        "false",
        "--",
        "--config",
        str(config),
    ]
    if args.headless:
        cmd[5:5] = ["--server.headless", "true"]
    return subprocess.call(cmd)


def cmd_screen(args: argparse.Namespace) -> int:
    from dstk.run import prepare
    from dstk.screen import correlated_pairs, save, screen
    from dstk.store import RunStore

    cfg = load_config(args.config)
    result = screen(prepare(cfg))
    folder = save(result, RunStore.for_config(cfg).root)
    m = result.meta
    print(
        f"{cfg.project.name}: {len(result.summary)} features screened on {m['rows']:,} "
        f"train rows, {m['folds']} folds (signal: {m['signal_kinds']['numeric']})"
    )
    cols = ["feature", "type", "signal", "signal_std", "sign_consistency", "cluster", "vif"]
    shown = result.summary.head(args.top)[cols].copy()
    for c in ("signal", "signal_std", "sign_consistency", "vif"):
        shown[c] = shown[c].map(_fmt)
    print(shown.to_string(index=False))
    pairs = correlated_pairs(result)
    if len(pairs):
        print(
            f"  {len(pairs)} pair(s) with |Spearman| >= 0.8, e.g. "
            f"{pairs.iloc[0]['feature_a']} / {pairs.iloc[0]['feature_b']} "
            f"({pairs.iloc[0]['correlation']:+.2f})"
        )
    print(f"  saved to {folder} (dashboard: Features page)")
    print(
        "  Picking features from this and scoring on the same rows is mild lookahead: prefer "
        "`select:` on a model, and record manual choices in docs/decisions.md first."
    )
    return 0


def cmd_new(args: argparse.Namespace) -> int:
    from dstk.template import new_project

    written = new_project(args.path, args.task, demo=args.demo, force=args.force)
    root = Path(args.path)
    print(f"created {root} ({args.task}) with {len(written)} files:")
    for p in written:
        print(f"  {p.relative_to(root).as_posix()}")
    step = "uv run dstk run config.yaml" if args.demo else "edit config.yaml (dataset roles)"
    print(f"next: cd {root} && uv sync, then {step}")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    from dstk.demo import (
        anomaly_config,
        bundled_config,
        demo_config,
        iris_config,
        make_anomalies,
        make_diabetes,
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

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "panel":
        df = make_panel(seed=args.seed)
    elif args.task == "ranking":
        df = make_ranking_panel(seed=args.seed)
    elif args.task == "quantile":
        df = make_diabetes()
    elif args.task == "multilabel":
        df = make_multilabel(n=args.rows, seed=args.seed)
    elif args.task == "forecast":
        df = make_series(seed=args.seed)
    elif args.task in ("clustering", "pca"):
        df = make_iris()
    elif args.task == "anomaly":
        df = make_anomalies(seed=args.seed)
    elif args.task in BUNDLED:
        df = BUNDLED[args.task]()
    else:
        df = make_tabular(args.task, n=args.rows, seed=args.seed, leak=args.leak)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    cfg_path = out.with_suffix(".yaml")
    if args.task == "panel":
        cfg = demo_config("regression", out.name, name="demo-panel")
    elif args.task == "ranking":
        cfg = ranking_config(out.name)
    elif args.task == "quantile":
        cfg = quantile_config(out.name)
    elif args.task == "multilabel":
        cfg = multilabel_config(out.name)
    elif args.task == "forecast":
        cfg = series_config(out.name)
    elif args.task in ("clustering", "pca"):
        cfg = iris_config(out.name, args.task)
    elif args.task == "anomaly":
        cfg = anomaly_config(out.name)
    elif args.task in BUNDLED:
        cfg = bundled_config(args.task, out.name)
    else:
        cfg = demo_config(args.task, out.name)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"wrote {out} ({len(df):,} rows) and {cfg_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dstk", description="Domain-free data-science toolkit.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check", help="load the data and run the data checks")
    c.add_argument("config", help="path to the project's YAML config")
    c.add_argument("--strict", action="store_true", help="exit 1 on warnings as well as errors")
    c.set_defaults(func=cmd_check)

    f = sub.add_parser("features", help="build features and leakage-test each one")
    f.add_argument("config", help="path to the project's YAML config")
    f.add_argument("--out", help="write the data with its features to this .parquet path")
    f.set_defaults(func=cmd_features)

    s = sub.add_parser("folds", help="show the sealed test set and the CV folds")
    s.add_argument("config", help="path to the project's YAML config")
    s.set_defaults(func=cmd_folds)

    sc = sub.add_parser("screen", help="screen features (training rows only)")
    sc.add_argument("config", help="path to the project's YAML config")
    sc.add_argument("--top", type=int, default=20)
    sc.set_defaults(func=cmd_screen)

    r = sub.add_parser("run", help="cross-validate models and save each run")
    r.add_argument("config", help="path to the project's YAML config")
    r.add_argument("--models", help="comma-separated model names (default: the config's)")
    r.add_argument("--reproduce", metavar="RUN", help="rerun a saved run and compare")
    r.set_defaults(func=cmd_run)

    b = sub.add_parser("runs", help="leaderboard of saved runs with the luck hurdle")
    b.add_argument("config", help="path to the project's YAML config")
    b.add_argument("--top", type=int, default=20)
    b.add_argument("--checks", action="store_true", help="include reproduction checks")
    b.set_defaults(func=cmd_runs)

    so = sub.add_parser("score", help="score new data with a saved run")
    so.add_argument("config", help="path to the project's YAML config")
    so.add_argument("run", help="the saved run to use (see dstk runs)")
    so.add_argument("--data", help=".parquet or .csv to score (default: the config's data)")
    so.add_argument(
        "--since",
        help="keep predictions from this time on (history before it is "
        "used only to build features)",
    )
    so.add_argument("--out", help="output .parquet or .csv (default: inside the run folder)")
    so.set_defaults(func=cmd_score)

    te = sub.add_parser("test", help="score the sealed test set with a saved run (once)")
    te.add_argument("config", help="path to the project's YAML config")
    te.add_argument("run", help="the saved run to test (see dstk runs)")
    te.add_argument("--yes", action="store_true", help="confirm: this can be done only once")
    te.add_argument("--note", help="why this run was chosen (saved with the result)")
    te.set_defaults(func=cmd_test)

    db = sub.add_parser("dashboard", help="open the local dashboard")
    db.add_argument("config", help="path to the project's YAML config")
    db.add_argument("--port", type=int, default=8501)
    db.add_argument("--headless", action="store_true", help="don't open a browser")
    db.set_defaults(func=cmd_dashboard)

    n = sub.add_parser("new", help="create a new project folder (config, features, docs)")
    n.add_argument("path", help="folder to create; its name becomes the project name")
    n.add_argument("--task", required=True, choices=[t.value for t in ProblemType])
    n.add_argument("--demo", action="store_true", help="include a small dataset that runs at once")
    n.add_argument("--force", action="store_true", help="write into an existing folder")
    n.set_defaults(func=cmd_new)

    d = sub.add_parser("demo", help="write a synthetic demo dataset and its config")
    d.add_argument(
        "task",
        choices=[
            "regression",
            "binary",
            "multiclass",
            "ordinal",
            "multilabel",
            "survival",
            "forecast",
            "clustering",
            "pca",
            "anomaly",
            "panel",
            "ranking",
            "quantile",
            *BUNDLED,
        ],
        help="synthetic (regression, binary, multiclass, ordinal, multilabel, survival, forecast, "
        "anomaly, panel, "
        "ranking), "
        "a bundled "
        "scikit-learn dataset (diabetes, breast_cancer, wine), quantile (diabetes as a "
        "prediction-interval task), or clustering / pca (iris)",
    )
    d.add_argument("out", help="output .parquet or .csv path")
    d.add_argument("--rows", type=int, default=600)
    d.add_argument("--seed", type=int, default=0)
    d.add_argument("--leak", action="store_true", help="add a leaky feature, to see the check")
    d.set_defaults(func=cmd_demo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, OSError, ValueError, AssertionError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
