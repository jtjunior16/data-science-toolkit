# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-11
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
