# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-2 of 15 done (`docs/roadmap.md`).
- Step 1: the `dstk` package, YAML config schema for all 12 problem types, loaders (Parquet, CSV, SQL), data checks, `dstk check` / `dstk demo`.
- Step 2: point-in-time features built before splitting (registry functions, named transforms: log, log1p, sqrt, lag/diff/pct/mean/std/ffill, and zscore/rank/winsorize by date or by group's past), a leakage test for every configured feature (`dstk features`, `assert_point_in_time`), and fitted preprocessing for inside folds (imputation, missing flags, one-hot/ordinal/cross-fitted target encoding, winsorize, standard/robust/minmax/rank scaling, per-column overrides).

## Next steps
1. Step 3: splitting and validation (random, stratified, group, walk-forward with purge and embargo, horizon backtest, nested inner splits) and the sealed test set with a run-once guard.
2. Step 4: model interface, experiment store, `dstk run`; regression models and metrics.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
