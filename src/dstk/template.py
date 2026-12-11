"""`data-science-toolkit new`: a new project folder, ready to run.

    data-science-toolkit new churn --task binary          # a skeleton to point at your data
    data-science-toolkit new demo --task survival --demo   # with a small dataset: runs at once

The project gets a commented config, a feature-module stub (the domain plug-in hook), a
decisions log for pre-registering comparisons, a README with the workflow, a .gitignore and a
pyproject that installs the toolkit.
"""

from pathlib import Path

import yaml

from dstk._version import __version__
from dstk.config import Config
from dstk.problem import ProblemType

REPO = "https://github.com/jtjunior16/data-science-toolkit"

# Dataset roles each task needs, as placeholders to replace with your column names.
SKELETON_DATASET = {
    "regression": {"row_id": "id", "target": "target"},
    "binary": {"row_id": "id", "target": "target"},
    "multiclass": {"row_id": "id", "target": "target"},
    "ordinal": {"row_id": "id", "target": "rating"},
    "multilabel": {"row_id": "id", "target": ["label_a", "label_b"]},
    "ranking": {"row_id": "id", "time": "date", "target": "outcome"},
    "quantile": {"row_id": "id", "target": "target"},
    "survival": {"row_id": "id", "target": "duration", "event": "event"},
    "forecast": {"row_id": "id", "time": "date", "group": "series", "target": "value"},
    "clustering": {"row_id": "id"},
    "pca": {"row_id": "id"},
    "anomaly": {"row_id": "id"},
}

CONFIG_NOTES = """
# --- Next steps -----------------------------------------------------------------------------
# dataset: name your columns' roles (row_id, target, time, group, event, split). Every other
#   column is a feature unless you list `features:` explicitly.
# validation: defaults to a sensible method for the task (walk-forward when there is a time
#   column). `validation.test` seals a test set you score once at the end (dstk test --yes).
# models: leave out to run the task's defaults (its null model first), or list them, e.g.
#   models: [ridge, random_forest, {model: hist_gb, tune: true}]
# features.modules: features.py holds your own feature functions (the domain plug-in hook).
# Before a comparison that decides something, write it in docs/decisions.md first.
"""

FEATURES_PY = '''"""Project feature functions: the toolkit's domain plug-in hook.

Register a function with @feature() and name it under `features.build` in config.yaml:

    features:
      modules: [features.py]
      build:
        a_per_b: {fn: per_unit, params: {num: a, den: b}}

A function gets the frame (sorted by group, then time) and a context, and returns a Series on
the same index. Use only each row's own past: `dstk features config.yaml` leakage-tests every
configured feature.
"""

from dstk.features import feature


@feature()
def per_unit(df, ctx, num="a", den="b"):
    """num / den, missing where den is 0."""
    return df[num] / df[den].where(df[den] != 0)


@feature()
def recent_change(df, ctx, col="a", k=1):
    """How much `col` moved over the last k rows of its own group (point in time)."""
    return df[col] - ctx.groupby(df[col]).shift(k)
'''

DECISIONS_MD = """# Decisions
_Newest first. Write a comparison and its verdict rule here **before** running it._

## {date}: Pre-registered: <what is compared>
Asked: <the question, e.g. does model A beat the baseline on held-out rows?>
Chose: <models, data, validation, primary metric, and the rule, e.g. "A must beat the null
with skill z above the luck hurdle, and beat B with a paired interval excluding 0">
Why: <why this comparison matters>
"""

README_MD = """# {name}

A `{task}` project built with [data-science-toolkit]({repo}) (import name `dstk`).

## Setup
```bash
uv sync                      # installs the toolkit (see pyproject.toml)
```

## Workflow
```bash
uv run dstk check config.yaml       # data checks: types, missing values, leakage, drift
uv run dstk folds config.yaml       # the sealed test set and the cross-validation folds
uv run dstk features config.yaml    # build features and leakage-test each one
uv run dstk screen config.yaml      # feature screening on training rows only
uv run dstk run config.yaml         # cross-validate models; every run is saved and counted
uv run dstk runs config.yaml        # leaderboard with the luck hurdle
uv run dstk dashboard config.yaml   # the local dashboard
uv run dstk score config.yaml RUN new.parquet   # score new data with a saved run
uv run dstk test config.yaml RUN --yes          # score the sealed test set, once
```

Write each decisive comparison in `docs/decisions.md` before running it. Runs, saved models
and the trials ledger live in `runs/` (not committed).
"""

GITIGNORE = """.venv/
__pycache__/
runs/
# raw data often shouldn't be committed; remove this line if yours can be
data/
.env
"""

PYPROJECT = """[project]
name = "{name}"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "data-science-toolkit[all] @ git+{repo}@v{version}",
]

[tool.uv]
package = false
"""


def skeleton_config(name: str, task: ProblemType, data_path: str) -> dict:
    cfg = {
        "project": {"name": name},
        "task": task.value,
        "data": {"path": data_path},
        "dataset": dict(SKELETON_DATASET[task.value]),
        "features": {"modules": ["features.py"]},
    }
    if "time" not in cfg["dataset"]:  # time-ordered tasks: set validation.test.start instead
        cfg["validation"] = {"test": {"fraction": 0.2}}
    return cfg


def new_project(path: str | Path, task: str, demo: bool = False, force: bool = False) -> list:
    """Create the project folder; returns the files written."""
    from datetime import date

    root = Path(path)
    if root.exists() and any(root.iterdir()) and not force:
        raise FileExistsError(f"{root} exists and isn't empty (use --force to write into it)")
    t = ProblemType(task)
    name = root.name
    (root / "data").mkdir(parents=True, exist_ok=True)
    (root / "docs").mkdir(exist_ok=True)
    written = []
    if demo:
        from dstk.demo import demo_for_task

        df, cfg = demo_for_task(t, "data/demo.parquet")
        cfg["project"]["name"] = name
        df.to_parquet(root / "data" / "demo.parquet", index=False)
        written.append(root / "data" / "demo.parquet")
        cfg["features"] = {"modules": ["features.py"]}
    else:
        cfg = skeleton_config(name, t, "data/your_data.parquet")
    Config.model_validate(cfg)  # the generated config must load
    files = {
        "config.yaml": yaml.safe_dump(cfg, sort_keys=False) + CONFIG_NOTES,
        "features.py": FEATURES_PY,
        "docs/decisions.md": DECISIONS_MD.format(date=date.today().isoformat()),
        "README.md": README_MD.format(name=name, task=t.value, repo=REPO),
        ".gitignore": GITIGNORE,
        "pyproject.toml": PYPROJECT.format(name=name, repo=REPO, version=__version__),
    }
    for rel, text in files.items():
        p = root / rel
        p.write_text(text, encoding="utf-8")
        written.append(p)
    return written
