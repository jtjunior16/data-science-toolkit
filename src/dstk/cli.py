"""Command line: `data-science-toolkit` (alias `dstk`).

  dstk check config.yaml          load the data and run the data checks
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


def cmd_demo(args: argparse.Namespace) -> int:
    from dstk.demo import demo_config, make_tabular

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = make_tabular(args.task, n=args.rows, seed=args.seed, leak=args.leak)
    if out.suffix.lower() == ".csv":
        df.to_csv(out, index=False)
    else:
        df.to_parquet(out, index=False)
    cfg_path = out.with_suffix(".yaml")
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

    d = sub.add_parser("demo", help="write a synthetic demo dataset and its config")
    d.add_argument("task", choices=["regression", "binary", "multiclass"])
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
    except (FileNotFoundError, OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
