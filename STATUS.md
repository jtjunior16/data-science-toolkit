# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-6 of 15 done (`docs/roadmap.md`). Regression, binary and multiclass work end to end, from config to a local dashboard.
- Step 1: the `dstk` package, YAML config schema for all 12 problem types, loaders, data checks, `dstk check` / `dstk demo`.
- Step 2: point-in-time features with a leakage test for each (`dstk features`), fitted preprocessing for use inside folds.
- Step 3: cross-validation (random, stratified, group, walk-forward with purge/embargo, backtest, nested), the sealed test set with a run-once guard, `dstk folds`.
- Step 4: model registry, metrics with bootstrap intervals, skill against the null model and the luck hurdle, experiment store, `dstk run` / `dstk runs` / `--reproduce`, diabetes demo.
- Step 5: binary and multiclass classification, class weights, resampling and calibration, breast cancer and wine demos.
- Step 6: the dashboard (`dstk dashboard`): Leaderboard, Model detail, Compare, Integrity, Glossary; one glossary module with a test that every shown term is defined; colour-blind-safe light and dark palette.

## Next steps
1. Step 7: explainability (SHAP values, permutation importance) saved with each run, and the Features / Explainability pages.
2. Step 8: ensembles, tuning (built-in grids + an Optuna example), scoring new data and the sealed test set.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
- The palette validator (Node.js) was not run on this machine; the colours are the documented, pre-validated reference values.
