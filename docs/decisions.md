# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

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
