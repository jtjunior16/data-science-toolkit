# Journal
_Newest first. Short entries as work happens: what was done, what was learned, what surprised us._

## 2026-12-10
- Step 1: `dstk` package (src layout), YAML config schema (pydantic, unknown keys rejected, task-specific requirements), loaders for Parquet, CSV and SQL (SQLAlchemy, URL from an env var), data checks, synthetic demo data and the `dstk check` / `dstk demo` CLI. 52 tests.
- Surprise: raw PSI on the clean demo's 126 test rows was 0.14-0.15, above the usual 0.1 alarm. Corrected for sample size and added a significance gate (see decisions).
- Pandas 3 stores text as the `str` dtype rather than `object`; categorical inference checks both.
- Scaffolded the project with project-format-toolkit v1.7.1.
