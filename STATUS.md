# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-8 of 15 done (`docs/roadmap.md`). **Usable for real regression, binary and multiclass projects**: config, checks, point-in-time features, honest validation, 17+ model families, tuning, ensembles, explanations, a local dashboard, scoring new data and a one-time sealed test.
- Step 1: the `dstk` package, YAML config schema for all 12 problem types, loaders, data checks, `dstk check` / `dstk demo`.
- Step 2: point-in-time features with a leakage test for each (`dstk features`), fitted preprocessing for use inside folds.
- Step 3: cross-validation (random, stratified, group, walk-forward with purge/embargo, backtest, nested), the sealed test set with a run-once guard, `dstk folds`.
- Step 4: model registry, metrics with bootstrap intervals, skill against the null model and the luck hurdle, experiment store, `dstk run` / `dstk runs` / `--reproduce`.
- Step 5: binary and multiclass classification, class weights, resampling and calibration.
- Step 6: the dashboard: Leaderboard, Model detail, Compare, Integrity, Glossary.
- Step 7: permutation importance and SHAP with every run, feature screening, in-fold selection, Features and Explainability pages.
- Step 8: nested tuning (built-in grids), mean and stacked ensembles, `dstk score`, `dstk test --yes`, the Optuna example.

## Next steps
1. Step 9: ranking (IC with Newey-West t-stat, NDCG, top-minus-bottom spread) on a synthetic grouped panel.
2. Steps 10-14: quantile, ordinal and multi-label, survival, forecasting, unsupervised. Step 15: project template CLI (`data-science-toolkit new`), docs, README screenshots.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
- The palette validator (Node.js) was not run on this machine; the colours are the documented, pre-validated reference values.
