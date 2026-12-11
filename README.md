# data-science-toolkit

A public, domain-free data-science toolkit (Python library, CLI and project template) that takes any new tabular problem to an honest, cross-validated minimum viable model in minutes.

Load data, declare the task, target and features in a config file, run cross-validated baselines and several model families, compare them in a dashboard with explanations, and see honest out-of-sample scores. Projects then tune inputs, features and settings inside the same structure; the toolkit stays domain-free.

> **Status:** all 15 roadmap steps done. Problem types: regression, binary, multiclass, ordinal, multi-label, ranking, quantile (prediction intervals), survival, forecasting, clustering, PCA and anomaly detection. See [docs/roadmap.md](docs/roadmap.md) and [STATUS.md](STATUS.md).

![Leaderboard: every run's score with a 95% interval against the null model](docs/images/leaderboard.png)

## Principles
- **No lookahead.** Every feature, preprocessing step and split is point in time; preprocessing is fitted inside folds.
- **Honest scores.** Walk-forward validation with purge and embargo, a sealed test set that runs once, every scored run counted as a trial, and a multiple-testing hurdle.
- **Pre-registered comparisons.** Verdict rules go in `docs/decisions.md` before runs.
- **Conservative defaults** beat noisy tuning on small data.
- **Install only what you need.** Heavy libraries are optional extras.

## Install (in a project)
```bash
uv add "data-science-toolkit @ git+https://github.com/jtjunior16/data-science-toolkit@v0.1.0"
# with extras, e.g. gradient boosting and the dashboard:
uv add "data-science-toolkit[boost,dashboard] @ git+https://github.com/jtjunior16/data-science-toolkit@v0.1.0"
```
The import name is `dstk`.

## Start a project
```bash
uvx --from "git+https://github.com/jtjunior16/data-science-toolkit" dstk new churn --task binary
# or, with a small dataset so it runs at once:
uvx --from "git+https://github.com/jtjunior16/data-science-toolkit" dstk new demo --task survival --demo
cd demo && uv sync && uv run dstk run config.yaml && uv run dstk dashboard config.yaml
```
`new` writes a commented `config.yaml`, `features.py` (your own feature functions: the domain
plug-in hook), `docs/decisions.md` (pre-register comparisons here), a README with the
workflow, a `.gitignore` and a `pyproject.toml` that installs the toolkit. Edit the dataset
roles in `config.yaml` to point at your data.

## Quickstart
```bash
uv run dstk demo binary demo/churn.parquet     # writes demo/churn.parquet and demo/churn.yaml
uv run dstk check demo/churn.yaml              # loads the data and runs the data checks
```
A project config declares the task, the data source and the dataset contract:
```yaml
project: {name: churn}
task: binary          # regression | binary | multiclass | multilabel | ordinal | ranking | quantile
                      # | survival | forecast | clustering | pca | anomaly
data:
  path: data/raw/customers.parquet            # .parquet or .csv, relative to this file
  # sql: {query: "select * from customers", url_env: DATABASE_URL}   # needs the `sql` extra
dataset:
  row_id: customer_id
  time: signup_date      # optional
  group: region          # optional
  target: churned
  features: [age, plan, monthly_spend]        # optional: default is every other column
  split: split           # optional column of train/test labels
checks:
  max_missing: 0.3
  ranges: {age: [0, 120]}
```
The checks flag problems and never fix them: missing or mistyped columns, duplicate ids,
target type and class sizes, missing rates, constant and identifier-like features,
out-of-range values, unknown categories, target-leakage red flags (training rows only),
and drift between training and newer rows. `dstk check` exits 1 on errors (`--strict`: on
warnings too).

### Features (step 2)
A new feature is one function in a project file; transforms are named in YAML.
Everything here is point in time and is built once, before splitting:
```yaml
features:
  modules: [features.py]                         # your @feature functions
  build:
    mom: {fn: momentum, params: {k: [4, 12]}}    # list params expand: mom_4, mom_12
  transforms:
    - {column: spend, ops: [ffill, log1p, mean_4]}   # each group's own past
    - {column: spend, ops: [rank], by: date}          # across rows at the same time
```
```python
# features.py
from dstk.features import feature


@feature()
def momentum(df, ctx, col="spend", k=4):
    return df[col] - ctx.groupby(df[col]).shift(k)
```
`uv run dstk features config.yaml` builds them and leakage-tests each one: past values
must not change when future rows are removed or altered. A failing feature exits 1.
In a project's tests, `dstk.features.assert_point_in_time(df, cfg)` does the same.

Anything that learns from data (imputation, encoding, scaling, global winsorize, z-score
or rank) is under `preprocess:` and becomes a scikit-learn transformer that is fitted
inside each fold: `dstk.preprocess.build_preprocessor(cfg, df)`.
```yaml
preprocess:
  numeric: {impute: median, missing_indicator: true, scale: standard}  # scale: none|standard|robust|minmax|rank
  categorical: {encode: onehot, min_frequency: 0.01}                    # encode: onehot|ordinal|target|none
  columns:
    zip_code: {kind: categorical, encode: target}   # cross-fitted target encoding
```

### Validation and the sealed test set (step 3)
```yaml
validation:
  method: auto          # random | stratified | group | stratified_group | walk_forward | backtest
  period: quarter       # walk-forward: one fold per quarter (or n_splits equal time blocks)
  horizon: 4W           # targets span 4 weeks: purge training rows that overlap validation
  embargo: 1W
  test: {start: "2025-01-01"}   # or fraction: 0.2, or a dataset.split column
```
`uv run dstk folds config.yaml` shows the train/test/gap rows and every fold's date range.
`auto` uses walk-forward when there is a time column, backtesting for forecasts, group
folds when there is a group, and stratified folds for classification. The test set is
opened once, through `dstk.open_test_set`, which records the opening before any test
label is read and refuses a second time.

### Models and runs (step 4)
```bash
uv run dstk demo diabetes demo/diabetes.parquet   # scikit-learn's diabetes data (bundled)
uv run dstk run demo/diabetes.yaml                # baselines + ridge, random forest, boosting
uv run dstk runs demo/diabetes.yaml               # leaderboard with intervals and the luck hurdle
uv run dstk run demo/diabetes.yaml --reproduce <run>   # rerun from the saved config; not a trial
```
```yaml
models:
  - mean                    # the null model every run is compared with
  - ridge
  - {model: random_forest, name: rf_shallow, params: {min_samples_leaf: 20}}
  - {model: lightgbm, preprocess: {numeric: {impute: none}}}   # needs the `boost` extra
run: {metric: rmse, bootstrap: 1000}
```
Regression models: `mean`, `single_feature`, `composite` (baselines); `ols`, `ridge`,
`lasso`, `elastic_net`, `poisson`; `random_forest`, `extra_trees`, `hist_gb`; `lightgbm`,
`xgboost`, `catboost` (`boost` extra); `knn`, `svm`, `mlp`.

Each run goes in `runs/<time>-<model>/` with its config, out-of-fold predictions, metrics
(RMSE, MAE, R², Spearman with bootstrap intervals, by fold), skill against the null model,
and the model refitted on all training rows (`RunStore(...).load_model(run)`). Every scored
run counts as a trial. A run beats luck when its skill z clears the expected best of all
trials so far by a one-sided 95% margin.

### Classification (step 5)
```bash
uv run dstk demo breast_cancer demo/cancer.parquet   # binary, positive class "malignant"
uv run dstk demo wine demo/wine.parquet              # three classes
uv run dstk run demo/cancer.yaml
```
```yaml
task: binary                 # or multiclass
classification:
  positive_class: malignant  # binary: default is the larger label (1, True, "yes")
  class_weight: none         # balanced: each class counts equally when fitting
  resample: none             # over | under: random resampling of each fold's training rows
  calibrate: none            # sigmoid | isotonic: map probabilities back to observed rates
models:
  - majority                 # the null model: class shares
  - logistic
  - {model: random_forest, name: rf_balanced,
     classification: {class_weight: balanced, calibrate: isotonic}}
```
Classifiers report probabilities. Metrics: ROC AUC, PR AUC, log loss (primary), Brier, F1 at
0.5 and calibration error for binary tasks; log loss, accuracy, macro F1, one-vs-rest AUC,
Brier and calibration error for multiclass. Each run saves a reliability table. Weights and
resampling only shape the model: calibration is learned on the original rows, so balanced
and calibrated models still give probabilities that match real rates.

### Dashboard (step 6)
```bash
uv add "data-science-toolkit[dashboard] @ git+https://github.com/jtjunior16/data-science-toolkit"
uv run dstk dashboard demo/diabetes.yaml       # opens http://localhost:8501 (local only)
```
Pages adapt to the problem type:
- **Leaderboard**: every run's primary metric with its 95% interval, the null model, skill z,
  and which runs beat luck.
- **Model detail**: all metrics, scores by fold, and task-specific charts: actual vs predicted
  and residuals (regression), ROC, calibration and score distributions (binary), confusion
  and calibration (multiclass), and the metric over time when the data has a time column.
- **Compare**: 2-4 runs side by side, by fold, and a paired difference with a bootstrap
  interval on the rows both runs predicted.
- **Integrity**: trials, the luck hurdle as it rose, whether the sealed test set is still
  unseen, reproduction checks, and the pre-registered decisions in `docs/decisions.md`.
- **Glossary**: every term. The same definitions appear when you hover a column header or tile.

Every chart has hover values and a table of its numbers. Colours follow fixed roles from a
colour-blind-safe palette, with separate light and dark versions. Some of the dashboard's
charts, from the demos (regenerate with `uv run --with "kaleido>=1" python
scripts/make_readme_images.py`):

| | |
|---|---|
| ![Actual against out-of-fold prediction](docs/images/pred_vs_actual.png) | ![Prediction intervals with outcomes inside and outside](docs/images/intervals.png) |
| ![Observed survival by predicted risk group](docs/images/survival_risk_groups.png) | ![Forecasts against actual values](docs/images/forecast.png) |

### Explainability and feature screening (step 7)
```bash
uv add "data-science-toolkit[explain] @ git+https://github.com/jtjunior16/data-science-toolkit"
uv run dstk screen demo/cancer.yaml     # signal by fold and period, correlated clusters, VIF
uv run dstk run demo/cancer.yaml        # every run now saves permutation importance and SHAP
```
- **Permutation importance**, out of fold: how much the primary metric worsens when one
  original feature is shuffled in each fold's validation rows.
- **SHAP values** on the saved model for a sample of training rows, in the prediction's units
  (target units, or probability for classification), added up to original features. Exact tree
  SHAP for tree regressors and scikit-learn forests; a model-agnostic method otherwise.
- **Screening** (training rows only): each feature's signal by fold and by period, clusters of
  features with |Spearman| >= 0.8, and VIF. It is descriptive: to select features, use
  `select: k` on a model, which picks the top k inside each fold.
```yaml
explain: {permutation: true, repeats: 3, shap: auto, shap_rows: 100, background_rows: 50}
models:
  - {model: ridge, name: ridge_top10, select: 10}
```
**Speed.** SHAP is the slow part of a run. On breast cancer the six default models take about
2m15s with SHAP and about 30s without. Tree regressors and scikit-learn's random forest and
extra trees classifiers use fast exact tree SHAP; every other model uses SHAP's slower
model-agnostic method.

| `explain.shap` | What happens |
|---|---|
| `auto` (default) | SHAP runs if the `explain` extra is installed, and is skipped quietly if not. |
| `on` | SHAP always runs; the run stops with an install hint if the extra is missing. |
| `off` | No SHAP. Permutation importance still runs unless `permutation: false`. |

To speed runs up, set `shap: off` while iterating, or lower `shap_rows` (rows explained) and
`background_rows` (rows SHAP averages over).

The dashboard gains a **Features** page (screen, importance across runs) and an
**Explainability** page (permutation importance, mean |SHAP|, dependence plots, and why one
row got its prediction).

### Ensembles, tuning, scoring and the sealed test (step 8)
```yaml
models:
  - ridge
  - {model: random_forest, name: rf}
  - {model: ridge, name: ridge_tuned, tune: true}            # built-in grid, nested in folds
  - {model: random_forest, name: rf_tuned, tune: {min_samples_leaf: [5, 20]}}
  - {model: ensemble, name: avg, members: [ridge, rf]}       # equal-weighted average
  - {model: ensemble, name: stacked, members: [ridge, rf, knn], method: stack}
```
- **Tuning** scores every grid combination on inner folds inside each outer fold, then refits
  the best. A tuned run is one honest trial. Built-in grids are small and centred on the
  defaults. On small data, fixed defaults usually do as well (see the diabetes note in
  `docs/journal.md`).
- **Stacking** learns non-negative weights that sum to 1 from the members' inner out-of-fold
  predictions, again inside each outer fold.
- **Bigger searches:** `examples/optuna_search.py` (the `tune` extra) saves every Optuna trial
  as a run, so the luck hurdle counts the whole search.

```bash
uv run dstk score demo/diabetes.yaml <run> --data new.parquet --out preds.parquet
uv run dstk test demo/diabetes.yaml <run> --yes --note "best cross-validated RMSE"
```
`dstk score` uses the run's saved model and config, builds features on the rows given (pass
history with `--since` for lag features), and reports drift and unknown categories against
the training rows. `dstk test` scores the sealed test set **once**. It refuses without
`--yes`, refuses if the data changed since the run, and records the opening before any test
label is read. The result appears on the dashboard's Integrity page.

### Ranking (step 9)
```bash
uv run dstk demo ranking demo/ranking.parquet   # 50 entities x 80 dates, ranked within date
uv run dstk run demo/ranking.yaml
```
```yaml
task: ranking
ranking:
  within: auto        # time (cross-sectional, e.g. each date) or group (e.g. each query)
  train_target: rank  # train on the target's percentile within each group (default), or raw
```
Every regression model works as a pointwise ranker. Metrics: IC (mean within-group Spearman,
primary), IC t-stat with a Newey-West standard error, IC hit rate, NDCG@10 and the
top-minus-bottom 20% spread. The bootstrap resamples whole groups. Model detail adds IC by
date and mean outcome by score bucket.

### Quantile regression: prediction intervals (step 10)
```bash
uv run dstk demo quantile demo/quantile.parquet   # the diabetes data as an interval task
uv run dstk run demo/quantile.yaml
```
```yaml
task: quantile
quantile:
  levels: [0.1, 0.5, 0.9]   # lowest and highest bound the interval: here 80%
```
Each model predicts one column per level (`q10`, `q50`, `q90`), sorted so levels never cross.
Models: `marginal` (the training quantiles, the null model), `linear_quantile`,
`random_forest` (a quantile regression forest), `hist_gb` / `lightgbm` / `xgboost` (quantile
loss, one model per level), and every other regressor as its point prediction plus quantiles
of its cross-fitted residuals (constant-width intervals). Metrics: pinball loss (primary),
interval score, coverage error, interval width and quantile calibration error; coverage
itself is reported with a bootstrap interval. Model detail shows every row's interval and a
quantile calibration chart. SHAP explains the middle level (q50); the quantile forest skips
SHAP under `explain.shap: auto` (minutes per run) and shows permutation importance.

On the diabetes data, ridge with residual quantiles (pinball 13.52, coverage 0.805) is as good
as the native quantile models; boosting with a quantile loss under-covers on small data
(coverage 0.54 for an 80% interval). Check coverage before trusting an interval.

### Ordinal and multi-label (step 11)
```bash
uv run dstk demo ordinal demo/ordinal.parquet         # ratings 1-5
uv run dstk demo multilabel demo/multilabel.parquet   # 4 tags per row, 0/1 each
```
```yaml
task: ordinal
ordinal:
  order: [low, medium, high]   # optional; default: the values sorted (numbers numerically)
---
task: multilabel
dataset:
  target: [tag_a, tag_b, tag_c, tag_d]   # one 0/1 column per label
```
Ordinal models predict class probabilities that respect the order: a classifier becomes one
binary model per threshold (P(class > k)), and a regressor-only model (ridge, lasso, ...)
predicts the class codes with probabilities from its cross-fitted residuals. Metrics: ranked
probability score (primary), MAE in classes, quadratic weighted kappa, plus log loss,
accuracy, macro F1 and calibration. Multi-label models fit one binary classifier per label;
metrics are log loss over labels (primary), mean ROC and PR AUC, Brier, Hamming loss, micro
and macro F1 and exact match, with each label's scores on Model detail.

### Survival / time-to-event (step 12)
```bash
uv run dstk demo survival demo/survival.parquet   # 600 rows, about 30% censored
```
```yaml
task: survival
dataset:
  target: duration   # time to the event, or to censoring
  event: event       # 1 = the event was seen, 0 = censored
survival:
  times: [1, 2, 5, 10]   # optional; default: 9 quantiles of the training event times
```
Every model predicts the chance of no event yet at each time (`s_1`, `s_2`, ...): `kaplan_meier`
(null), `cox`, `weibull`, `knn`, and `xgboost` with a Cox objective. Metrics: integrated Brier
score with censoring weights (primary), C-index, Brier at the middle time and calibration gap.
Model detail shows observed survival by predicted-risk third and predicted against observed
survival.

### Forecasting (step 13)
```bash
uv run dstk demo forecast demo/sales.parquet   # 6 stores x 156 weeks
```
```yaml
task: forecast
dataset: {time: date, group: store, target: sales}   # group: one series per store (optional)
forecast:
  horizon: 4          # predict the value 4 steps ahead
  lags: [1, 2, 4]     # the series' own past values as features
  rolling: [4, 13]    # rolling means ending at each row
  season: 52          # adds the value one season before the target time
  calendar: [weekofyear]
```
Each row's target is its series' value `horizon` steps later, and every feature is known at
the row's time (the current value, lags, rolling means, calendar fields of the target time,
other columns), so forecasting is ordinary supervised learning with no lookahead. Walk-forward
validation purges training rows whose targets reach into the validation period, and the sealed
test holds back the last `horizon` steps before it. Models learn the change from the current
value and add it back, so tree models can follow a trend; `naive` (no change) is the null and
`drift` (the average change) a second baseline. Metrics: MAE (primary), RMSE, sMAPE. `dstk
score` on the full history returns the forecasts for the latest rows with their
`forecast_time`.

### Clustering, PCA and anomaly detection (step 14)
```bash
uv run dstk demo clustering demo/iris.parquet     # iris; species kept as reference labels
uv run dstk demo pca demo/iris_pca.parquet
uv run dstk demo anomaly demo/anomaly.parquet     # blobs plus 5% scattered outliers
```
```yaml
task: clustering          # or pca, anomaly
dataset:
  target: species         # optional reference labels: scored against, never fitted
models:
  - kmeans                # k chosen by silhouette on the training rows; or {model: kmeans, params: {n_clusters: 3}}
  - gaussian_mixture      # number of clusters chosen by BIC
```
There is no target, so each fold fits on its training rows and measures its held-out rows
against a null model, row by row: silhouette for clustering (null: one cluster), reconstruction
error for PCA (null: no components), and for anomaly detection the score gap, or ROC / PR AUC
when reference labels exist (null: the same score for everyone). Bootstrap intervals, skill z
and the luck hurdle work as for supervised runs. Model detail shows the training rows on two
principal components by cluster or anomaly score, cluster sizes, PCA loadings and the anomaly
score distribution. `dstk score` assigns clusters, components or scores to new rows.

SHAP has a time budget: under `explain.shap: auto` the toolkit times a sample of predictions
first and skips the generic method when it would take longer than `explain.shap_budget`
(default 30 s), saying why; `shap: on` always runs it. Forests get exact tree SHAP where it
adds up (including one forest per label).

```python
from dstk import load_config, load_data, run_checks

cfg = load_config("config.yaml")
report = run_checks(load_data(cfg), cfg)
print(report.format())
```

## Develop the toolkit
```bash
uv sync                                          # creates .venv and installs locked dependencies
uv run pre-commit install --hook-type pre-commit --hook-type commit-msg
uv run pytest
```

## Working with Claude Code
This repo was scaffolded with the **project-format-toolkit** plugin. Say "start session" to begin and "I have to go" to save state. Run `/project-format-toolkit:toolkit` for every command.

- Rules: `.claude/universal-rules.md` (don't edit here; overrides go in `CLAUDE.md`)
- Current status: `STATUS.md` · Decisions: `docs/decisions.md` · Journal: `docs/journal.md` · Plan: `docs/roadmap.md`
