# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

## 2026-12-11: `dstk new` scaffolds a project; README images are rendered dashboard charts
Asked: What does the project template provide, and how are the README screenshots made?
Chose: `data-science-toolkit new PATH --task T [--demo]` writes a commented config (task-specific placeholder roles that load as written), `features.py` (the domain plug-in hook, with two example feature functions), `docs/decisions.md` with a pre-registration template, a README with the workflow, a `.gitignore` (runs/ and data/ excluded) and a `pyproject.toml` pinned to the toolkit's version tag. `--demo` adds a small dataset for the task, from the same mapping `dstk demo` uses, so the project runs at once; CI runs generated demo projects end to end for five tasks. README images are the dashboard's own Plotly charts rendered by `scripts/make_readme_images.py` (Kaleido, not a dependency), labelled as charts from the dashboard rather than screenshots.
Why: A new project starts from a working structure that already follows the rules (in-fold preprocessing, sealed test, pre-registration). No headless browser is available to screenshot Streamlit; rendering the same chart functions shows exactly what the dashboard draws and can be regenerated.

## 2026-12-11: Unsupervised runs are scored on held-out rows against null models, row by row
Asked: How can clustering, PCA and anomaly detection be evaluated honestly without a target?
Chose: Each fold fits Pipeline([preprocess, model]) on its training rows and computes, on its held-out rows, a per-row quantity: the silhouette under the assigned clusters (null `one_cluster`, silhouette 0), the reconstruction error (null `no_components`, the training mean), or the anomaly score (null `constant_score`). Primary metrics: silhouette, reconstruction error, and for anomalies the score gap (top 5% against the rest), switching to ROC AUC when reference labels exist. `dataset.target` becomes optional reference labels, never fitted; ARI / NMI and anomaly ROC / PR AUC use them within each fold, because cluster numbers and score scales are per fold. Because the quantities are per row, the existing bootstrap intervals, paired skill z, luck hurdle, store, reproduce, scoring and sealed test apply unchanged. k-means picks k by silhouette and the Gaussian mixture by BIC, both on the training rows only. Ensembles, tuning grids and in-fold selection are not offered for these tasks.
Why: Scoring on rows the model didn't see is the unsupervised version of out-of-fold prediction: it catches clusters or components that only fit the training rows. Iris: k-means and the mixture both chose 2 clusters (silhouette 0.574, ARI 0.584 against species); PCA kept 2 components (95.9% of held-out variance); on the anomaly demo, isolation forest and LOF reached ROC AUC 0.992 and 0.999.

## 2026-12-11: Forecasting as a shifted target with purged walk-forward validation; models learn the change
Asked: How do forecasting tasks fit the toolkit without lookahead?
Chose: For `task: forecast`, each row's target is its series' value `forecast.horizon` steps later (rows of a regularly spaced series; a step is the series' median time gap), and its target time is the row's time plus h steps. Features are all known at the row's time: the current value, `forecast.lags`, `forecast.rolling` means, the value one `forecast.season` before the target time, calendar fields of the target time, a trend counter, and the other feature columns as they stand at t. Splits read the target time as each row's target end, so walk-forward (now the default for forecasting; backtest stays available) purges training rows whose targets reach into the validation window, and the sealed test gets a gap of h steps. Models are fitted on the change y[t+h] - y[t] and the current value is added back; `naive` (no change) is the null model and `drift` (the mean change) a baseline. Permutation importance adds back the unshuffled current value, so shuffling it measures only its use as a feature. Metrics: MAE (primary), RMSE, sMAPE.
Why: Shifting the target turns forecasting into the supervised problem the rest of the toolkit already handles honestly, for one series or many, with covariates. Recursive multi-step forecasting and per-origin feature recomputation would need features rebuilt per fold. Learning the change lets tree models forecast beyond levels seen in training. Classical models (ARIMA, exponential smoothing) are not included; per-series level effects need a group-level feature (the demo's ridge was weak for that reason, while trees did well).

## 2026-12-11: A lighter dev loop: fast demo profile, touched tests locally, full suite in CI
Asked: Too much time goes into full-size demo runs and full local test runs; we are building a framework, not delivering results.
Chose: Demo checks use a fast profile (100 bootstrap samples, SHAP on 20 rows with 10 background rows, small forests). Locally, only the new and touched tests run; the full suite runs in CI on every PR and must pass before merging. Formal pre-registered comparisons with verdict rules are for runs that decide something in a project; the toolkit's demo checks get a one-line expectation in the journal before running. CLAUDE.md updated.
Why: The full-size runs found real problems (SHAP taking minutes) but the timed SHAP budget now guards against those automatically, and logic errors show up the same on small data. CI already runs everything, so a local full run only duplicated it.

## 2026-12-11: Survival: curves at a fixed time grid, censoring-weighted Brier as the primary metric
Asked: How do survival (time-to-event) tasks fit the toolkit?
Chose: The target is a duration plus `dataset.event` (1 = seen, 0 = censored). Every model predicts S(t) at a time grid: `survival.times`, else 9 evenly spaced quantiles of the training rows' event times. Models (no new dependency): `kaplan_meier` (null), `cox` (proportional hazards, L2, Breslow baseline), `weibull` (accelerated failure time), `knn` (Kaplan-Meier of the 50 nearest rows), and `xgboost` with a Cox objective. Metrics: integrated Brier score with inverse-probability-of-censoring weights (primary; uses the probabilities, not just the order), Harrell's C-index on risk = 1 - mean predicted survival, the Brier score at the middle time, and the gap between the mean predicted curve and Kaplan-Meier. SHAP explains that risk number. Ensembles average the curves.
Why: One output shape (curves on a shared grid) keeps metrics, ensembles, scoring and the sealed test unchanged, and a risk derived from the curve makes every model's C-index comparable. scikit-survival is not used: it pins scikit-learn versions older than ours. The boosted Cox model uses shallower, shorter defaults than regression boosting (depth 2, 150 rounds): with the regression defaults its Breslow baseline, fitted to over-spread training scores, gave curves no better than Kaplan-Meier (IBS 0.202 vs 0.207); estimating the baseline from cross-fitted scores made it worse (0.211) because each fold model's Cox score has its own arbitrary offset.

## 2026-12-11: Ordinal and multi-label results, against the pre-registered rules
Asked: What did the step 11 comparisons show (rules in the entry below)?
Chose: Record the verdicts. Ordinal demo, walk-forward RPS (95% interval): majority 0.165, ridge 0.0841 [0.0776, 0.0910], logistic 0.0873, random_forest 0.0956, hist_gb 0.1043; quadratic weighted kappa 0.77 for ridge and logistic. Multi-label demo, 5-fold log loss over tags: majority 0.689, logistic 0.474, random_forest 0.464 [0.443, 0.488], hist_gb 0.505 (best mean AUC, 0.862, but overconfident).
1. Skill: every model clears the luck hurdle (lowest z 7.0 against a hurdle of 3.17 at 9 trials; the two demos shared one runs folder, so their trials were counted together, which only raises the bar).
2. Ordinal: the best threshold model (logistic, 0.0873) is worse than ridge, so ridge (regression with residual-based probabilities) stands, as expected.
3. Multi-label: every tag reaches ROC AUC above 0.6 with every model (lowest 0.753, logistic on tag_b).
The multi-label expectation was half wrong: the forest, not logistic, had the lowest log loss, though logistic's 0.474 is inside the forest's interval.
Why: Pre-registered rules decide; the miss is recorded.

## 2026-12-11: Ordinal and multi-label: wrappers over existing models; SHAP gets a time budget
Asked: How do ordinal and multi-label tasks fit, and how do we stop SHAP taking minutes?
Chose: Ordinal targets are class codes in order (`ordinal.order`, else sorted; at least 3 classes). Any classifier becomes an ordinal model through one binary model per threshold (Frank & Hall), with threshold probabilities repaired to be non-increasing; any regressor-only model predicts the codes and turns its cross-fitted residuals into class probabilities (lightly smoothed so no class gets 0). Primary metric: ranked probability score, which charges far misses more than near ones; one-vs-rest AUC is left out because it ignores the order. Multi-label targets are several 0/1 columns; any classifier is fitted once per label (binary relevance), and a label constant in training predicts its constant. Default validation for multi-label is random folds, since label combinations are often too rare to stratify. Class weights, resampling and calibration stay binary and multiclass only, and are refused for the new tasks rather than silently ignored.
SHAP: instead of a list of slow models, under `explain.shap: auto` the generic (permutation) method first times 2,000 predictions and is skipped when rows x evaluations x background rows would take longer than `explain.shap_budget` (default 30 s); the skip and the estimate are saved and shown. Forests inside the multi-label and ordinal wrappers get exact tree SHAP in probability units, combined the way the wrapper combines probabilities, and checked for additivity.
Why: Wrapping keeps every model family available for every task with no new model code per library. The budget replaces the hard-coded quantile-forest rule from step 10 with one that adapts to the model and the data: the first ordinal run spent over 10 minutes in SHAP for one forest model (four forests, 2.5 million predictions each). Classifier chains, proportional-odds models and ordinal-aware boosting objectives are not included.

## 2026-12-11: Pre-registered: ordinal and multi-label comparisons (step 11)
Asked: Before any step 11 run: what is compared, and what counts as a result?
Chose:
- Ordinal: the synthetic ordinal demo (`make_tabular("ordinal")`, 600 rows, ratings 1-5 from a linear score plus noise; dates, so walk-forward validation; last fifth of dates sealed). Models: `majority` (null), `ridge` (regression on the class codes with residual-based probabilities), `logistic`, `random_forest`, `hist_gb` (one binary model per threshold). Primary metric: ranked probability score (RPS).
- Multi-label: the `make_multilabel` demo (600 rows, 4 tags, scikit-learn's generator; random 5-fold; 20% sealed). Models: `majority` (null: each tag's training share), `logistic`, `random_forest`, `hist_gb`, one binary model per tag. Primary metric: log loss over tags.
Verdict rules, fixed now:
1. A model has skill if its skill z against the null clears the luck hurdle at the trial count when it runs.
2. Ordinal: "threshold models beat regression" only if the best of logistic / random_forest / hist_gb has lower RPS than ridge and ridge's value lies outside its bootstrap interval; otherwise the simpler ridge stands.
3. Multi-label: a model is useful for a tag only if that tag's ROC AUC is above 0.6; report tags where no model reaches it.
Expectation (written before running): the ordinal score is linear, so ridge and logistic should be close and ahead of the trees on 480 training rows. The multi-label features are word-count-like draws per tag, which suits logistic regression; it should lead.
Why: Pre-registration (CLAUDE.md): the comparison and verdict rules go in the log before the runs.

## 2026-12-11: Quantile results on the diabetes demo, against the pre-registered rules
Asked: What did the step 10 comparison show (rules registered in the entry below)?
Chose: Record the verdicts; keep `ridge` (residual quantiles) as the quantile baseline to beat, and keep `hist_gb` in the defaults as a visible warning. Diabetes, 5-fold pinball (coverage of the 80% interval, 95% interval): marginal 19.33 (0.802), ridge 13.52 (0.805 [0.765, 0.847]), linear_quantile 13.46 (0.776 [0.734, 0.822]), random_forest 13.65 (0.824 [0.785, 0.867]), hist_gb 14.54 (0.541 [0.493, 0.598]).
1. Skill: all four clear the luck hurdle (z 7.2 to 11.2 against a hurdle of 2.84 after 5 trials).
2. Calibration: ridge, linear_quantile and random_forest are calibrated; hist_gb under-covers (0.54).
3. Native vs residual: linear_quantile's pinball (13.46) is lower than ridge's (13.52), but ridge's value is inside its interval [12.59, 14.38], so the rule says ridge stands.
The synthetic check (noise growing linearly with one feature, 600 rows, walk-forward) did not go as expected: linear_quantile was best (0.387, coverage 0.765), then ridge (0.406), the forest (0.423) and hist_gb (0.453, coverage 0.557). The forest did not beat ridge; a linear quantile model captures noise that grows linearly, and the forest's leaves are coarse on 600 rows. Ridge's 0.406 is inside linear_quantile's interval [0.356, 0.420], so by rule 3 it is not a clear win either.
Why: Pre-registered rules decide; the expectation about the forest was wrong and is recorded as wrong.

## 2026-12-11: Quantile tasks: one column per level, residual quantiles for every regressor, SHAP on the middle level
Asked: How do quantile (prediction-interval) tasks fit the toolkit?
Chose: `task: quantile` with `quantile.levels` (default 0.1, 0.5, 0.9; at least two, so there is an interval). Predictions are rows x levels, sorted within each row (rearrangement removes quantile crossing and never worsens the pinball loss). Native quantile models where a library has one (linear quantile regression, a quantile regression forest built on scikit-learn's forest, quantile losses in hist_gb, LightGBM, XGBoost); every other regressor gets its point prediction plus quantiles of residuals cross-fitted on its training rows (5 folds), so any model can be compared on intervals. Primary metric: pinball loss averaged over levels; coverage is reported with a bootstrap interval but not ranked (its ideal is the nominal share, not "higher"). SHAP explains the middle level: exactly via the one model behind it when there is one (tree SHAP for boosting); the quantile forest has no fast method (2.5 million forest predictions for 100 rows), so `shap: auto` skips it with a recorded reason and `shap: on` runs it.
Why: A shared output shape lets every metric, ensemble (an average of sorted quantiles stays sorted), scoring and the sealed test work unchanged. Residual quantiles give every model an honest interval at almost no cost and are the right baseline on small data. CatBoost's quantile losses take the level inside a string, so it uses residual quantiles. Conformalised quantile regression is left for later: the toolkit reports coverage, so a miscalibrated interval is visible.

## 2026-12-11: Pre-registered: quantile comparison on the diabetes demo (step 10)
Asked: Before any quantile run: what is compared, and what counts as a result?
Chose: Data: scikit-learn diabetes (442 rows), 20% sealed test (not opened), default 5-fold CV, `quantile.levels` [0.1, 0.5, 0.9] (an 80% interval). Models: `marginal` (null), `ridge` (point prediction plus cross-fitted residual quantiles), `linear_quantile`, `random_forest` (quantile regression forest), `hist_gb` (quantile loss, one model per level). Primary metric: pinball loss averaged over the levels. Verdict rules, fixed now:
1. A model has skill if its pinball skill z against `marginal` clears the luck hurdle at the trial count when it runs.
2. Its 80% interval is calibrated if the bootstrap interval of its coverage contains 0.80; coverage below 0.75 is reported as under-coverage whatever the interval says.
3. "Native quantile models beat residual quantiles" only if the best of `linear_quantile` / `random_forest` / `hist_gb` has lower pinball than `ridge` and its bootstrap interval excludes ridge's value; otherwise the simpler `ridge` stands.
Expectation (written before running): the diabetes noise is close to constant across patients, so `ridge` with residual quantiles should be as good as any native model; `hist_gb` may under-cover (boosted quantile trees overfit small data). A second, synthetic check with noise that grows with a feature is where the forest should beat ridge.
Why: Pre-registration (CLAUDE.md): the comparison and its verdict rules go in the log before the runs, so the result can't steer the rules.

## 2026-12-11: Ranking is pointwise, scored within groups; training target defaults to the within-group rank
Asked: How does the toolkit handle ranking problems?
Chose: Every regression model registers for ranking and scores rows. Metrics rank within each group (`ranking.within`: the time column for cross-sectional problems, else the group): IC (primary), IC t-stat with Newey-West standard errors, IC hit rate, NDCG@10 with percentile-rank gains, and the top-minus-bottom 20% spread. Constant scores get IC 0 (no information) rather than missing, so the null model has a defined score. The bootstrap resamples whole groups. `ranking.train_target` defaults to `rank` (each row's target percentile within its group); scoring always uses the raw target.
Why: On the ranking demo (heavy-tailed outcomes with a date-wide shock), training on within-date ranks raised IC for ridge from 0.233 to 0.246, random forest from 0.147 to 0.195 and hist_gb from 0.100 to 0.147, matching the trading repo's experience. Learning-to-rank objectives (LambdaRank) are not included; they need group-sorted fitting and integer relevance labels.

## 2026-12-11: Tuning and stacking are nested inside folds; a tuned run is one trial
Asked: How do tuning and stacked ensembles stay honest?
Chose: `tune` (built-in grid or your own) scores every combination on inner folds of the rows being fitted (time-aware when the outer validation is) and refits the best. In cross-validation that happens inside each outer fold. Stacked ensembles learn convex weights (>= 0, summing to 1) from the members' inner out-of-fold predictions, also inside each outer fold. Per-fold choices and the final choice are saved in the run's metadata. Built-in grids are small (at most 9 combinations) and centred on the conservative defaults.
Why: Nested validation gives an unbiased estimate of the whole tune-then-fit procedure, so a tuned run counts as one trial. Convex weights can't give a member a negative weight or overfit with unbounded coefficients.

## 2026-12-11: A large search records every trial as a run
Asked: How does a project run a bigger search (Optuna) without fooling itself?
Chose: The worked example (`examples/optuna_search.py`) saves every Optuna trial with `run_one` (no SHAP or saved model, to keep it light), so each trial enters the trials ledger and the luck hurdle rises with the size of the search.
Why: "Every scored run counts as a trial." A search that reports only its winner hides how many tries it took to get there.

## 2026-12-11: The sealed test needs --yes and unchanged data; scoring uses the run's own config
Asked: How are saved models used on new data and on the sealed test set?
Chose: `dstk score` and `dstk test` load the run's saved config, so a later config edit can't change what a saved model means. `dstk test` refuses without `--yes`, refuses when the data hash differs from the run's (checked before opening), opens the test set through the run-once guard, and scores it against the null model fitted on the same train rows.
Why: Opening the test set can't be undone, so the command makes that explicit. A model scored on data it wasn't built from would make the one-time test meaningless.

## 2026-12-11: YAML on / off are accepted where the config expects them
Asked: Why did `shap: off` fail?
Chose: `explain.shap` turns YAML booleans into "on" / "off" before validation.
Why: YAML 1.1 (PyYAML) reads a bare `off` as false, so the setting as documented in the README failed. Found while trying the step 8 demo.

## 2026-12-11: SHAP values are in the prediction's units, from the saved model
Asked: Which SHAP method, in which units, on which model?
Chose: SHAP explains the model refitted on all training rows, for a sample of training rows (default 100, against 50 background rows). Tree regressors use exact tree SHAP. scikit-learn random forest and extra trees classifiers use exact tree SHAP in probability units, accepted only if the values add up to the predicted probabilities (within 0.01). Every other model uses SHAP's model-agnostic permutation method on the prediction itself. Units are always target units (regression) or probability (classification). Derived columns are summed back to the original feature.
Why: Comparable units across models. Tree SHAP for boosting classifiers explains log-odds, and multiclass CatBoost crashed SHAP's native code (a Windows heap error Python can't catch), so those use the generic method. Speed on breast cancer: the random forest went from 166s with the generic method to about 16s with tree SHAP.

## 2026-12-11: Permutation importance is computed out of fold, on original features
Asked: Which importance is saved with every run?
Chose: Permutation importance on each fold's validation rows, shuffling original (pre-preprocessing) features, measured as the worsening of the primary metric, averaged over repeats (default 3) and summarised across folds (mean, spread, share of folds positive). It needs no extra library, so every run has it.
Why: It measures what the model relies on for out-of-sample predictions, in the metric that ranks runs, and in features people recognise.

## 2026-12-11: Feature screening is descriptive; selection happens inside folds
Asked: How do screening and feature selection avoid lookahead?
Chose: `dstk screen` reports each feature's signal (overall, by fold, by period), correlation clusters (|Spearman| >= 0.8) and VIF, on training rows only, and warns that choosing features from it and scoring on the same rows is mild lookahead. Selection for modelling is `select: k` on a model entry: the top k columns by univariate strength, chosen on each fold's training rows.
Why: Rule from the plan: "selection only inside folds." A screen helps people understand the data; an automatic in-fold selector is the honest way to let the data choose.

## 2026-12-11: One glossary module defines every term the dashboard shows, enforced by a test
Asked: How do metrics and columns explain themselves?
Chose: `dstk.glossary` holds a label and definition for every column, tile and chart term. Metric definitions are read from `dstk.metrics`, and interval columns (`<metric>_low/_high`) are derived. Every dashboard table header and tile shows its definition on hover, and the Glossary page lists them all. A test builds every table the pages show for regression, time-series regression, binary and multiclass projects and requires `glossary.missing(...)` to be empty.
Why: Same rule as the trading dashboard. A number nobody can define gets misread, and the test stops a new column from shipping without a definition.

## 2026-12-11: Dashboard palette is the data-viz reference instance, slots 1-4, light and dark
Asked: Which colours, and how are they checked?
Chose: The data-viz skill's validated reference palette, unchanged: blue, orange, aqua, yellow (light and dark steps), grey for references, one blue ramp for magnitude. Colour follows the run in the order picked, never its rank. Compare is capped at 4 runs. Scatter-type charts use at most 3 series (the palette's all-pairs limit), and interval charts put run names on the axis so identity is never colour alone. Every chart has a data table.
Why: The palette's documentation records that these steps pass the colour-blind and contrast checks in both modes. The validator script needs Node.js, which isn't installed here, so it was not re-run. Any change to the colours must re-run it.

## 2026-12-11: Classification is scored on probabilities; log loss is the primary metric
Asked: Which metric ranks classifiers and measures skill against the null model?
Chose: Log loss for binary and multiclass, with the training class shares (`majority`) as the null model. ROC AUC, PR AUC, Brier, F1 at 0.5, accuracy, macro F1 and calibration error are reported alongside. `run.metric` can change the primary metric.
Why: Log loss is a proper scoring rule: it rewards probabilities that are both sharp and honest, which is what downstream decisions (thresholds, expected values) need. AUC ignores calibration, and F1 depends on a threshold.

## 2026-12-11: Class weights and resampling shape the model; calibration is learned on the original rows
Asked: How do imbalance handling and calibration work together?
Chose: One wrapper (`ImbalancedClassifier`) applies class weights or random over/under-sampling to the model's training rows. Calibration (sigmoid or isotonic) is cross-fitted on the original, unweighted rows of the same fold. Calibrated probabilities are bounded to [0.5/n, 1 - 0.5/n].
Why: With scikit-learn's CalibratedClassifierCV, class weights also reached the calibrator, so "balanced + calibrated" logistic regression still had calibration error 0.38 on a 5%-positive dataset. With the wrapper it is 0.005 and log loss matches the unweighted model. Isotonic outputs of exactly 0 or 1 made log loss explode on rare mistakes; the bound fixes that (random forest + isotonic: log loss 0.187 to 0.134).

## 2026-12-11: Leakage threshold 0.98; multiclass leakage uses the class's share of feature variance
Asked: When does a strong feature count as a leakage red flag?
Chose: Default `leakage_threshold` 0.98 (was 0.95). For a numeric feature and a multiclass target the measure is eta squared: the share of the feature's variance explained by the class.
Why: Legitimate features in the bundled demos crossed 0.95 (breast cancer `worst_perimeter` 0.951; three wine features 0.96-0.97 under one-vs-rest AUC). One feature can easily separate one class from the rest, but a copy of the target separates every class: eta squared is 1.0 for the planted leak against at most 0.73 for wine's best real feature.

## 2026-12-11: Luck hurdle: skill against the null model, deflated by the number of trials
Asked: How does a domain-free toolkit report "how good a result must be to beat luck"?
Chose: Every run is also scored against the task's null model (training mean for regression) on the same out-of-fold rows. A paired bootstrap of the improvement in the primary metric, resampling whole dates when there is a time column (else groups), gives a skill z. After N scored trials (every `dstk run` result, including baselines; reproduction checks excluded), a run beats luck when z > E[max of N standard normals] + 1.645, i.e. P(true skill above the luck maximum) >= 0.95. The leaderboard also shows the hurdle in metric units.
Why: This generalises the trading repo's deflated Sharpe ratio (Bailey & Lopez de Prado) from Sharpe to any metric. It treats trials as independent, which overstates the hurdle when runs are near-copies. That is the conservative side to err on.

## 2026-12-11: Fixed, conservative model defaults; regularised regressors standardise the target
Asked: What settings do models use before any tuning?
Chose: Fixed defaults per model: small leaves and 300 trees for forests and boosting, learning rate 0.05, ridge alpha 1, lasso and elastic net alpha 0.01. Ridge, lasso, elastic net, SVM and MLP standardise the target internally (TransformedTargetRegressor), so one penalty suits any target scale. Default regression set: mean, single_feature, composite, ridge, random_forest, hist_gb (no optional libraries needed).
Why: "Fixed, conservative settings beat noisy inner tuning on small data." On the diabetes demo these defaults give ridge an out-of-fold RMSE of 53.5, in line with published results.

## 2026-12-11: CI installs every optional extra
Asked: Are models from optional libraries tested in CI?
Chose: CI runs `uv sync --locked --all-extras`. Tests skip a model only when its library isn't installed, which happens locally, never in CI.
Why: A model that is only tested on one laptop will break unnoticed. The cost is a longer install in CI.

## 2026-12-11: Default validation is chosen from the data, time first
Asked: Which split method runs when the config doesn't name one?
Chose: `auto`: forecast tasks backtest; any dataset with a time column uses expanding walk-forward; otherwise group folds when there is a group (stratified-group for classification), stratified folds for classification, and shuffled K-fold last.
Why: If the data has time, a shuffled K-fold lets the model train on the future. The safe choice should be the one a project gets without asking.

## 2026-12-11: The sealed test set is marked as opened before any label is read
Asked: When does the test set count as used?
Chose: `open_test_set` writes `runs/_test/opened.json` before it hands over the test rows, so a run that crashes halfway still counts. A second open raises `SealedTestAlreadyOpened` until someone deletes the folder by hand. Training rows whose targets overlap the test period are labelled `gap` and never used.
Why: Same rule as the trading repo's final test, made stricter. Seeing test predictions and then rerunning after a "crash" is the easiest way to tune on the test set without meaning to.

## 2026-12-11: Purge compares each training target's end with the validation start minus the embargo
Asked: How do purge and embargo work for overlapping targets?
Chose: A training row is kept only if its time is before the validation start and its target end (time + `horizon`, or a `target_end` column) is before the validation start minus `embargo`. Walk-forward and backtest folds only train on earlier rows, so the embargo extends the purge backwards (the trading repo's convention) rather than dropping rows after validation.
Why: Same rule that worked for 4-week targets on weekly data. Folds only ever train on the past, so there are no later training rows for a forward embargo to remove.

## 2026-12-11: Two preprocessing stages: point-in-time features before splitting, fitted steps inside folds
Asked: Where does each preprocessing step run, so nothing leaks?
Chose: (1) `features:` (registry functions and named transforms) runs once on the whole dataset before splitting. It may use only rows at or before each row's time: time-ordered ops look back within a group, `by: date` compares rows at the same time, and `by: group` uses expanding (past-only) statistics. Every configured feature is leakage-tested by truncating and perturbing the future at two cutoffs. (2) `preprocess:` (imputation, encoding, scaling, global winsorize/z-score/rank) is a scikit-learn ColumnTransformer fitted on each fold's training rows. A global z-score or rank in `features:` is a config error that points to `preprocess.scale`.
Why: Building features once is fast and matches how the trading stack worked, but only point-in-time computations are safe there. Anything that learns a statistic from many rows would see the validation period if run before splitting.

## 2026-12-11: scikit-learn is a core dependency; default preprocessing scales numerics
Asked: Is scikit-learn optional, and what is the default numeric preprocessing?
Chose: scikit-learn (and scipy) are core. Numeric defaults: median imputation, a `<col>_missing` 0/1 flag for columns missing in training (never scaled), standard scaling. Categorical defaults: impute "__missing__", one-hot with unseen levels mapped to all zeros. Target encoding uses scikit-learn's cross-fitted TargetEncoder.
Why: Preprocessing, splitting and most model families are built on scikit-learn, so it can't be optional. Scaling is required by linear models, k-NN, SVM and MLP and harmless for trees, so it is the safer default; tree-only projects can set `scale: none`.

## 2026-12-11: Time-ordered features need one row per (group, time)
Asked: What does "previous row" mean when a group has several rows at the same time?
Chose: Time-ordered transforms (lag, diff, pct, rolling, ffill, expanding `by: group`) raise an error if (group, time) pairs repeat. Cross-sectional `by: date` ops work with repeats.
Why: With ties, the "previous" row would be an arbitrary same-time row, which can leak same-period information. The fix (set `dataset.group` to the series id) belongs to the project.

## 2026-12-10: Drift check corrects PSI for sample size and requires significance
Asked: When should the drift check warn?
Chose: Report PSI minus its chance level, (bins - 1) * (1/n_reference + 1/n_newer), and warn only when that corrected PSI passes `drift_psi_warn` (0.1) or `drift_psi_alert` (0.25) and p < 0.01 under the chi-squared approximation (PSI / (1/n_reference + 1/n_newer) ~ chi-squared with bins - 1 degrees of freedom).
Why: On the 600-row demo with 126 test rows, raw PSI reached 0.14-0.15 on columns drawn from the same distribution. The usual 0.1 threshold was set for large samples; without the correction every small project would see false drift alarms and learn to ignore them.

## 2026-12-10: Leakage and drift checks look only at training rows' targets
Asked: Which rows may the target-based checks read?
Chose: Leakage red flags use only rows labelled train when a split column exists. Drift compares feature distributions only, never targets.
Why: A sealed test set must not be looked at, even by a data check.

## 2026-12-10: MIT licence
Asked: Which licence for a public, reusable library?
Chose: MIT.
Why: Permissive and short, so any future project (public or private) can depend on the toolkit without licence friction. Change it before others depend on it if a different licence is preferred.

## 2026-12-10: Package name, layout and optional extras
Asked: What is the import name, and how do projects avoid installing every heavy dependency?
Chose: Distribution `data-science-toolkit`, import package `dstk` (src layout), CLI `data-science-toolkit` with alias `dstk`. Core dependencies are pandas, numpy, pyarrow, scikit-learn, pydantic, PyYAML. Everything heavy is an optional extra (`sql`, `boost`, `survival`, `ts`, `explain`, `tune`, `dashboard`, `all`), imported lazily.
Why: A hyphenated name can't be imported, and a short import name keeps project code readable. Extras let a project install only what its problem type needs, and keep CI fast.

## 2026-12-10: Rules carried over from the trading repo
Asked: Which working rules from the trading modeling stack become toolkit rules?
Chose: No lookahead anywhere (point-in-time features, preprocessing fitted inside folds, walk-forward splits with purge/embargo); comparisons and verdict rules pre-registered here before runs; fixed conservative defaults over noisy inner tuning on small data; every step verified end to end on a public demo dataset before the next starts; every scored run counts as a trial and a multiple-testing guard reports the luck hurdle.
Why: These are what kept the trading results honest; the toolkit makes them the default for every domain.

## 2026-12-10: Project setup choices
Asked: How should this project be set up? (/project-format-toolkit:project-starter interview)
Chose:
- Type: library with a CLI and a project template (overrides the app type)
- Data storage: Files only: Parquet (+ DuckDB/pandas). Overrides the Postgres default
- PR template: B Standard
- Deploy: none
- GitHub Issues: off (default)
Why: Generalises the modeling stack proven in the trading repo so every future project starts from point-in-time validation, honest scoring and a comparison dashboard on day one, instead of rebuilding them.
