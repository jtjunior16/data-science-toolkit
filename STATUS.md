# Status
_Last saved: 2026-12-10 · Updated in every PR and by /project-format-toolkit:save-state._

## Where things stand
Step 1 of 15 done (`docs/roadmap.md`): the `dstk` package with a YAML config schema covering all 12 problem types, loaders (Parquet, CSV, SQL via the `sql` extra), data checks (contract, duplicates, types, target, missing, ranges, unknown categories, leakage red flags, drift with a sample-size correction), synthetic demo data, and the CLI (`dstk check`, `dstk demo`). Verified end to end on regression, binary and multiclass demos.

## Next steps
1. Step 2: preprocessing (encoding, imputation, scaling, named transforms by YAML, globally or within groups/dates), the feature registry, and a leakage test for every feature.
2. Step 3: splitting and validation, sealed test set.

## Open questions
- Licence is MIT (docs/decisions.md); change it before others depend on the toolkit if you prefer another.
