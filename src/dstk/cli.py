"""Command line: `data-science-toolkit` (alias `dstk`).

  dstk check config.yaml          load the data and run the data checks
  dstk features config.yaml       build the configured features and leakage-test each one
  dstk folds config.yaml          show the sealed test set and the cross-validation folds
  dstk demo regression out.parquet  write a demo dataset (and a config next to it)

Later build steps add `run`, `dashboard` and `new`.
"""

import argparse
import sys
from pathlib import Path

import yaml

from dstk import __version__
from dstk.checks import run_checks
from dstk.config import load_config
from dstk.loaders import load_data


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


def cmd_demo(args: argparse.Namespace) -> int:
    from dstk.demo import demo_config, make_panel, make_tabular

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.task == "panel":
        df = make_panel(seed=args.seed)
    else:
        df = make_tabular(args.task, n=args.rows, seed=args.seed, leak=args.leak)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    cfg_path = out.with_suffix(".yaml")
    if args.task == "panel":
        cfg = demo_config("regression", out.name, name="demo-panel")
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

    d = sub.add_parser("demo", help="write a synthetic demo dataset and its config")
    d.add_argument("task", choices=["regression", "binary", "multiclass", "panel"])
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
    except (FileNotFoundError, OSError, ValueError, AssertionError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
