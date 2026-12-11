# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-4 of 15 done (`docs/roadmap.md`). Regression works end to end: config, checks, features, folds, models, runs, leaderboard.
- Step 1: the `dstk` package, YAML config schema for all 12 problem types, loaders, data checks, `dstk check` / `dstk demo`.
- Step 2: point-in-time features with a leakage test for each (`dstk features`), fitted preprocessing for use inside folds.
- Step 3: cross-validation (random, stratified, group, walk-forward with purge/embargo, backtest, nested), the sealed test set with a run-once guard, `dstk folds`.
- Step 4: 17 regression models behind one interface (baselines, linear/GLM, trees, boosting, k-NN, SVM, MLP), metrics with bootstrap intervals, skill against the null model and the luck hurdle, the experiment store (one folder per run, trials ledger, leaderboard, saved models), `dstk run` / `dstk runs` / `--reproduce`, the diabetes demo.

## Next steps
1. Step 5: binary and multi-class classification (models, metrics, class imbalance, calibration) with demos.
2. Step 6: dashboard core (Leaderboard, Model detail, Compare, Integrity, Glossary).

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
- Scoring the sealed test set from a saved run (`dstk test`) and scoring new data (`dstk score`) are planned for step 8.
