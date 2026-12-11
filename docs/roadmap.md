# Roadmap

One PR per step. Each step is verified end to end on a small public demo dataset
(one per problem type, small enough for CI) before the next starts. The toolkit
is usable for real projects after step 8. All 15 steps are done (PRs #1-#15).

| # | Step | Demo verified on |
|---|---|---|
| 1 | Package skeleton, config schema, loaders (Parquet, CSV, SQL), data checks | synthetic regression + classification frames |
| 2 | Preprocessing: encoding, imputation, scaling, named transforms, feature registry, leakage tests | synthetic panel with groups and dates |
| 3 | Splitting and validation (random, stratified, group, walk-forward with purge/embargo, horizon backtest, nested inner), sealed test set | synthetic time series and panel |
| 4 | Model interface, experiment store, `run` CLI; regression models and metrics | diabetes (scikit-learn) |
| 5 | Binary and multi-class classification, imbalance, calibration | breast cancer, wine (scikit-learn) |
| 6 | Dashboard core: Leaderboard, Model detail, Compare, Integrity, Glossary | runs from steps 4–5 |
| 7 | Explainability (SHAP, permutation) and the Features / Explainability pages | runs from steps 4–5 |
| 8 | Ensembles, tuning (built-in grids + Optuna example), model saving and scoring | runs from steps 4–5 |
| 9 | Ranking | synthetic grouped panel |
| 10 | Quantile regression (prediction intervals) | diabetes |
| 11 | Ordinal and multi-label | synthetic ordinal; `make_multilabel_classification` |
| 12 | Survival / time-to-event | synthetic censored data (bundled small set) |
| 13 | Time-series forecasting (single and many series) | synthetic seasonal series |
| 14 | Clustering, PCA, anomaly detection | iris, `make_blobs` |
| 15 | Project template CLI (`data-science-toolkit new`), docs, README with dashboard screenshots | generated project runs end to end in CI |

## Problem types
Supervised: regression, binary, multi-class, multi-label, ordinal, ranking,
quantile, survival, time-series forecasting.
Unsupervised: clustering, PCA, anomaly detection.
Out of scope for now: causal/uplift, recommendation, text/images (deep learning),
reinforcement learning.

## Optional extras
| Extra | Brings | Needed for |
|---|---|---|
| `sql` | SQLAlchemy | `load_sql` |
| `boost` | LightGBM, XGBoost, CatBoost | gradient-boosted trees |
| `survival` | scikit-survival, lifelines | survival models and metrics |
| `ts` | statsmodels | ETS, ARIMA/SARIMAX, Theta, GLMs, VIF |
| `explain` | SHAP | SHAP explanations |
| `tune` | Optuna | the larger-search example |
| `dashboard` | Streamlit, Plotly | the dashboard |
| `all` | everything above | |
