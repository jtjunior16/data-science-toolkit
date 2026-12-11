# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-11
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
