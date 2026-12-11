# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-11
- Step 12: survival / time-to-event. `dstk.models.survival` (Kaplan-Meier, Cox, Weibull AFT, k-NN Kaplan-Meier, boosted Cox), IPCW integrated Brier, C-index, Brier at the middle time and calibration gap, `survival.times`, survival screening (2*C-index - 1), `dstk demo survival`, risk-group and calibration charts. Dev loop lightened (fast demo profile, touched tests locally, full suite in CI).
- Expectation before running: cox and weibull clearly beat Kaplan-Meier (the demo is Weibull with linear effects), C-index about 0.7, knn below them. Result: cox 0.739, weibull 0.738, knn 0.691, boosted Cox 0.701, Kaplan-Meier 0.495; IBS 0.150-0.178 against 0.207.
- The boosted Cox model first ranked well (C 0.678) but its curves were no better than the null (IBS 0.202): an over-fitted booster's training scores make an over-confident baseline. Shallower, shorter defaults fixed it (IBS 0.169).
- The null's pooled C-index across folds is not exactly 0.5 (0.44 in a test) because each fold has its own curve; within each fold it is 0.5. Same effect as the multi-label null's pooled AUC of 0.44.
- Step 11: ordinal and multi-label tasks. `dstk.models.ordinal` (per-threshold classifiers, regression with residual probabilities), `dstk.models.multilabel` (one classifier per label), ordinal metrics (RPS, MAE in classes, quadratic weighted kappa) and multi-label metrics (log loss over labels, mean AUCs, Hamming, micro/macro F1, exact match, per-label table), `ordinal.order`, multi-label screening and in-fold selection, `dstk demo ordinal` / `dstk demo multilabel`, ordered confusion matrices and a per-label AUC chart.
- Ordinal demo: ridge RPS 0.084 beats every per-threshold classifier (logistic 0.087). Multi-label demo: random forest log loss 0.464, logistic 0.474; every tag above AUC 0.75 for the real models.
- The first ordinal batch stalled for over 10 minutes in one forest's SHAP (5 rows took 38 s). Fixes: exact tree SHAP for forests inside the wrappers, and a timed SHAP budget that skips the generic method when it would take longer than 30 s. The estimates matched reality (0.9 min estimated vs 84 s measured for hist_gb; 2.4 min vs 150 s for the quantile forest).
- Tree SHAP for a 30-tree forest missed additivity by 0.02 (float32 split rounding: one tree taking the other branch moves the probability by 1/30); 200+ trees pass. The library refuses inexact values; the test now uses a realistic forest.
- Found, not yet fixed: `dstk runs` lists every run in the runs folder, so two projects sharing a folder show each other's runs (the dashboard filters by task).
- Step 10: quantile regression. `task: quantile` with `quantile.levels`; `dstk.models.quantile` (marginal null model, per-level quantile losses, a quantile regression forest, residual quantiles for every other regressor); pinball, interval score, coverage error, width and quantile calibration metrics with coverage reported with an interval; run, ensembles, tuning, scoring and the sealed test; `dstk demo quantile`; interval and calibration charts.
- Diabetes, 5-fold pinball: ridge 13.52, linear_quantile 13.46, random forest 13.65, hist_gb 14.54, marginal 19.33. hist_gb's 80% interval held only 54% of outcomes. Verdicts against the pre-registered rules are in decisions.
- The first quantile run took 5m27s: the quantile forest's SHAP took 220s because the permutation explainer needs about 2.5 million forest predictions. Now SHAP explains the single model behind the median where there is one (tree SHAP for boosting: 0.1s) and skips the forest under `shap: auto`. The same five models now run in about 30s.
- Wrong expectation: on synthetic data whose noise grows linearly with a feature, the quantile forest did not beat ridge; linear quantile regression did best.
- Step 9: ranking. Grouped metrics (IC, Newey-West IC t, IC hit rate, NDCG@10, spread) with group-aware bootstrap and skill, `ranking.within` and `ranking.train_target`, the ranking demo, IC-by-date and score-bucket charts.
- Ranking demo (rank target): ridge IC 0.246 (t 12), random forest 0.195, hist_gb 0.147, single best feature 0.242, equal-weighted composite 0.118 (diluted by a noise feature, as designed).
- The first ranking run took 1m54s: per-group pandas ranks inside a Python loop, called for every bootstrap sample. Vectorising IC and spread with groupby ranks brought it to about 1m13s; the result matches the loop exactly.
- Step 8: tuning and ensembles (`dstk.combine`: nested tuning, mean and stacked ensembles), scoring new data and the sealed test (`dstk.scoring`, `dstk score`, `dstk test --yes`), the Optuna example, and the sealed test result on the Integrity page. The toolkit is now usable for real regression, binary and multiclass projects. 311 tests.
- Diabetes, 5-fold RMSE: ridge 53.46, tuned ridge 53.60, random forest 55.88, tuned random forest 56.02, mean ensemble 53.58, stacked (ridge, rf, knn) 53.17. Tuned ridge chose alpha 0.1 in one fold and 10 in the next: on 354 rows, inner tuning is noise, and the fixed defaults do as well. This supports the "fixed, conservative settings" rule.
- Sealed test on the scratch diabetes demo: stacked RMSE 58.0 [49.1, 66.0] against 53.2 cross-validated, inside the interval.
- pytest collected `dstk.scoring.test_result` as a test; renamed it `sealed_test_result`. Library functions must not start with `test`.
- Step 7: `dstk.explain` (out-of-fold permutation importance, SHAP on the saved model), in-fold selection (`select: k`), `dstk.screen` and `dstk screen`, and the Features and Explainability dashboard pages. 295 tests.
- Diabetes: permutation importance and SHAP agree on the top features (ltg, bmi, tc, bp). Breast cancer: radius, perimeter and area form one correlation cluster with VIF up to 4,408.
- Generic SHAP on a 300-tree random forest classifier took 166s: about rows x evaluations x background rows predictions, roughly 10 million. Fixed with tree SHAP in probability units plus smaller defaults (100 rows, 50 background).
- Multiclass CatBoost crashes inside SHAP's TreeExplainer (Windows 0xc0000374). Found with `python -X faulthandler`; boosting classifiers now skip the tree path.
- pandas 3 copy-on-write returns read-only arrays from `DataFrame.to_numpy()`; `np.fill_diagonal` needs a copy.
- Step 6: the dashboard (`dstk.dashboard`: data layer, Plotly charts, five Streamlit pages, `dstk dashboard`), the glossary module, reproduction verdicts saved as `reproduction.json`, `run.decisions`. 271 tests, including every page rendered with Streamlit's AppTest for four projects and a check that every shown term is defined.
- Rendered every chart to PNG (Kaleido) and looked at it. Fixed: an equal-aspect scatter that stretched the x-axis to -200..600, a calibration curve whose 2-row bins looked as important as 200-row bins (marker size now follows rows), a title that ran off the edge, and titles clipped at the left.
- AppTest.from_function needs the page function's source on disk; scripts piped through stdin fail.
- Step 5: binary and multiclass classification. One registry serves every task (`random_forest` is a regressor or a classifier depending on the task). Classifier baselines (`majority`, `single_feature`, `composite`), `logistic`, and classifier versions of every tree, boosting, k-NN, SVM and MLP model. 12 classification metrics plus reliability tables. Imbalance handling and calibration (`dstk.models.imbalance`). Breast cancer and wine demos. 240 tests.
- Breast cancer, 5-fold log loss: majority 0.661, logistic 0.074, SVM 0.087, CatBoost 0.093, hist_gb 0.106, random forest 0.131. Wine: logistic 0.081, hist_gb 0.093.
- On a 5%-positive dataset: balanced logistic regression without calibration had calibration error 0.355 and log loss 0.594. With calibration on the original rows it is 0.005 and 0.198.
- scikit-learn 1.9-1.10 deprecations: `SVC(probability=True)` (now Platt scaling via CalibratedClassifierCV) and `LogisticRegression(C=...)` (now alpha = 1/C, still configured as C).
- Step 4: model registry (`dstk.models`: 17 regression models including 3 baselines), metrics with cluster bootstrap and the luck hurdle (`dstk.metrics`), the experiment store (`dstk.store`), the run engine (`dstk.run`), `dstk run` / `dstk runs` / `--reproduce`, and the diabetes demo. 194 tests.
- Diabetes demo, 5-fold out-of-fold RMSE: mean 78.5, ridge 53.5, catboost 54.4, extra trees 55.1, random forest 55.8, hist_gb 58.8. Linear models win on 442 rows, as expected.
- Reproduction checks match exactly for ridge, and to 1.7e-13 for the random forest (parallel tree summation order).
- `from dstk import __version__` inside a submodule made a circular import once the package root imported the run engine; the version now lives in `dstk._version`.
- Step 3: `dstk.splits` (random, stratified, group, stratified-group, walk-forward by period or equal blocks with purge/embargo and rolling windows, forecast backtest with horizon steps, nested inner splits, `validate_folds`), `dstk.sealed` (train/test/gap labels, run-once guard), `dstk folds`. 153 tests.
- pytest tries to collect any class named Test*, including ones a project imports from a library, so the guard classes are `SealedGuard` and `SealedTestAlreadyOpened`.
- The 600-row demo has only 4 groups; asking for 5 group folds now gives a clear message instead of scikit-learn's.
- `GroupKFold(shuffle=...)` needs scikit-learn 1.6; raised the floor.
- Step 2: point-in-time transforms (`dstk.transforms`), the feature registry, builder and leakage test (`dstk.features`), fitted preprocessing (`dstk.preprocess`), a panel demo, and `dstk features`. 114 tests.
- Every transform op passes the leakage test on the panel demo. Four planted leaks fail it: next period's value, a full-sample demean, a future target, and a full-sample rank.
- scikit-learn 1.9 deprecated TargetEncoder's `shuffle`/`random_state`; we pass a KFold/StratifiedKFold splitter on 1.9+.
- Missing-value flags made by SimpleImputer's `add_indicator` were being standardised along with the values; replaced them with a separate `MissingFlags` step so they stay 0/1.
- The Windows console (cp1252) can't print arrows or the middle dot; CLI output is ASCII only.

## 2026-12-10
- Step 1: `dstk` package (src layout), YAML config schema (pydantic, unknown keys rejected, task-specific requirements), loaders for Parquet, CSV and SQL (SQLAlchemy, URL from an env var), data checks, synthetic demo data and the `dstk check` / `dstk demo` CLI. 52 tests.
- Surprise: raw PSI on the clean demo's 126 test rows was 0.14-0.15, above the usual 0.1 alarm. Corrected for sample size and added a significance gate (see decisions).
- Pandas 3 stores text as the `str` dtype rather than `object`; categorical inference checks both.
- Scaffolded the project with project-format-toolkit v1.7.1.
