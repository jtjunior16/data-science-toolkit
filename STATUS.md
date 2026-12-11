# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-3 of 15 done (`docs/roadmap.md`).
- Step 1: the `dstk` package, YAML config schema for all 12 problem types, loaders (Parquet, CSV, SQL), data checks, `dstk check` / `dstk demo`.
- Step 2: point-in-time features (registry functions and named transforms) with a leakage test for each (`dstk features`), and fitted preprocessing for use inside folds.
- Step 3: cross-validation (random, stratified, group, stratified-group, walk-forward with purge/embargo, forecast backtest, nested inner splits), the sealed test set (train/test/gap labels) with a run-once guard, and `dstk folds`.

## Next steps
1. Step 4: model interface, experiment store, `dstk run`; regression baselines and models, regression metrics with bootstrap confidence intervals; regression demo (diabetes).
2. Step 5: binary and multi-class classification, imbalance, calibration.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
