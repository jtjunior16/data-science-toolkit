# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-5 of 15 done (`docs/roadmap.md`). Regression, binary and multiclass work end to end: config, checks, features, folds, models, runs, leaderboard.
- Step 1: the `dstk` package, YAML config schema for all 12 problem types, loaders, data checks, `dstk check` / `dstk demo`.
- Step 2: point-in-time features with a leakage test for each (`dstk features`), fitted preprocessing for use inside folds.
- Step 3: cross-validation (random, stratified, group, walk-forward with purge/embargo, backtest, nested), the sealed test set with a run-once guard, `dstk folds`.
- Step 4: model registry, metrics with bootstrap intervals, skill against the null model and the luck hurdle, experiment store, `dstk run` / `dstk runs` / `--reproduce`, diabetes demo.
- Step 5: binary and multiclass classification (probabilities, 12 metrics, reliability tables), class weights, resampling and calibration, breast cancer and wine demos.

## Next steps
1. Step 6: dashboard core (Leaderboard, Model detail, Compare, Integrity, Glossary) in Streamlit + Plotly.
2. Step 7: explainability (SHAP, permutation importance) and the Features / Explainability pages.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
- Scoring the sealed test set from a saved run (`dstk test`) and scoring new data (`dstk score`) are planned for step 8.
