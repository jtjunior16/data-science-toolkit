# Status
_Last saved: 2026-12-11 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
**All 15 roadmap steps done** (`docs/roadmap.md`); **v0.1.0 released** (git tag on main, installable with `uvx --from git+https://github.com/jtjunior16/data-science-toolkit@v0.1.0 dstk`). Every planned problem type works (regression, binary, multiclass, ordinal, multi-label, ranking, quantile, survival, forecasting, clustering, PCA, anomaly detection), and `data-science-toolkit new` scaffolds a project: config, checks, point-in-time features, honest validation, many model families, tuning, ensembles, explanations, a local dashboard, scoring new data and a one-time sealed test.
- Steps 1-3: package, config, loaders, data checks; point-in-time features with leakage tests; validation (walk-forward with purge/embargo and more) and the sealed test set.
- Steps 4-5: models, metrics with bootstrap intervals, skill against the null model, the luck hurdle, the experiment store; classification with imbalance handling and calibration.
- Steps 6-7: the dashboard (Leaderboard, Model detail, Compare, Features, Explainability, Integrity, Glossary); permutation importance, SHAP, feature screening, in-fold selection.
- Step 8: nested tuning, mean and stacked ensembles, `dstk score`, `dstk test --yes`, the Optuna example.
- Step 9: ranking (IC, Newey-West t, hit rate, NDCG, spread), ranking within dates or groups, rank-transformed training target, ranking demo and charts.
- Step 10 (#10): quantile regression (prediction intervals): native quantile models, residual quantiles for every regressor, pinball and coverage metrics, interval and calibration charts, `dstk demo quantile`.
- Step 11 (#11): ordinal (per-threshold classifiers, regression with residual probabilities; RPS, MAE in classes, weighted kappa) and multi-label (one classifier per label; per-label scores); a timed SHAP budget (`explain.shap_budget`).
- Step 12 (#12): survival (Kaplan-Meier, Cox, Weibull, k-NN, boosted Cox; censoring-weighted integrated Brier, C-index), risk-group and calibration charts. Lighter dev loop: fast demo profile, full suite in CI.
- Step 13 (#13): forecasting (shifted target, purged walk-forward, models on the change, naive and drift baselines), forecast and error-by-series charts.
- Step 14 (#14): clustering, PCA and anomaly detection, scored on held-out rows against null models; optional reference labels; row maps, loadings and score charts.
- Step 15 (#15): `data-science-toolkit new` project template (`--demo` for a runnable project), README with dashboard chart images.

## Next steps
1. Use the toolkit on a real project; fix what that turns up.
2. Small fix: `dstk runs` should list only the config's own task when projects share a runs folder.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
- The palette validator (Node.js) was not run on this machine; the colours are the documented, pre-validated reference values.
- Test tracking (asked, not yet decided): record each pytest run's duration and pass/fail counts with a small pytest hook, and add a "Bugs found" note per step to the journal (bugs caught by tests vs by manual demo runs). Proposed as its own PR before or alongside step 10; awaiting the user's go-ahead.
