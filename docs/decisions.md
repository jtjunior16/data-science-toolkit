# Decisions
_Newest first. One entry per decision: what was asked, what we chose, why. Never edit old entries. Add a new one that supersedes them._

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
