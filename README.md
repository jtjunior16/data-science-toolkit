# data-science-toolkit

A public, domain-free data-science toolkit (Python library, CLI and project template) that takes any new tabular problem to an honest, cross-validated minimum viable model in minutes.

Load data, declare the task, target and features in a config file, run cross-validated baselines and several model families, compare them in a dashboard with explanations, and see honest out-of-sample scores. Projects then tune inputs, features and settings inside the same structure; the toolkit stays domain-free.

> **Status:** under construction. See [docs/roadmap.md](docs/roadmap.md) for the build order (one PR per step) and [STATUS.md](STATUS.md) for where things stand.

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
