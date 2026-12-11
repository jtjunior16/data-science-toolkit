# data-science-toolkit
A public, domain-free data-science toolkit (Python library, CLI and project template) that takes any new tabular problem to an honest, cross-validated minimum viable model in minutes.

@.claude/universal-rules.md
@STATUS.md

## Project specifics (these override defaults in universal-rules.md)
- Type: library (Python package `dstk`, distribution `data-science-toolkit`) with a CLI and a project template. Overrides the app type
- Deploy: none
- Data storage: Files only: Parquet (+ DuckDB/pandas). Overrides the Postgres default
- PR template: B Standard
- GitHub Issues: off (default)

<!-- Add project rules and overrides below. Record the reason for each one in docs/decisions.md. -->

- Layout: `src/dstk/` (src layout). CLI commands: `data-science-toolkit` and the short alias `dstk`.
- Heavy dependencies (XGBoost, CatBoost, LightGBM, scikit-survival, statsmodels, SHAP, Optuna, Streamlit, SQLAlchemy) are optional extras. Core imports must work without them; import them lazily inside the function that needs them and raise a clear "install `data-science-toolkit[<extra>]`" error.
- Domain-free: no stock, trading or other domain terms in `src/dstk/`. Domain logic enters only through the plug-in hook.
- No lookahead: every feature, preprocessing step and split is point in time. Preprocessing is always fitted inside folds.
- Pre-register comparisons and verdict rules in `docs/decisions.md` before runs that decide something (a project's model choice). The toolkit's own demo checks only confirm the framework works: a one-line expectation in the journal before running is enough.
- Fixed, conservative defaults beat noisy inner tuning on small data.
- Every build step is verified end to end on a small public demo dataset (one per problem type, small enough for CI) before the next step starts. Demo data is generated or bundled with scikit-learn, never downloaded in CI.
- Dev loop (toolkit): demo checks use a fast profile (`run.bootstrap: 100`, SHAP on 20 rows with 10 background rows, small forests); locally run only the new and touched tests; the full suite runs in CI on every PR, which must pass before merging.
- The build order lives in `docs/roadmap.md`: one PR per step.
