# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Steps 1-9 of 15 done (`docs/roadmap.md`). **Usable for real regression, binary, multiclass and ranking projects**: config, checks, point-in-time features, honest validation, many model families, tuning, ensembles, explanations, a local dashboard, scoring new data and a one-time sealed test.
- Steps 1-3: package, config, loaders, data checks; point-in-time features with leakage tests; validation (walk-forward with purge/embargo and more) and the sealed test set.
- Steps 4-5: models, metrics with bootstrap intervals, skill against the null model, the luck hurdle, the experiment store; classification with imbalance handling and calibration.
- Steps 6-7: the dashboard (Leaderboard, Model detail, Compare, Features, Explainability, Integrity, Glossary); permutation importance, SHAP, feature screening, in-fold selection.
- Step 8: nested tuning, mean and stacked ensembles, `dstk score`, `dstk test --yes`, the Optuna example.
- Step 9: ranking (IC, Newey-West t, hit rate, NDCG, spread), ranking within dates or groups, rank-transformed training target, ranking demo and charts.

## Next steps
1. Step 10: quantile regression (prediction intervals: pinball loss, interval coverage) on the diabetes demo.
2. Steps 11-15: ordinal and multi-label, survival, forecasting, unsupervised, then the project template CLI and docs.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
- The palette validator (Node.js) was not run on this machine; the colours are the documented, pre-validated reference values.
- Test tracking (asked, not yet decided): record each pytest run's duration and pass/fail counts with a small pytest hook, and add a "Bugs found" note per step to the journal (bugs caught by tests vs by manual demo runs). Proposed as its own PR before or alongside step 10; awaiting the user's go-ahead.
