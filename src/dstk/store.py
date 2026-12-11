"""Experiment store: every run in its own folder, plus a ledger of trials.

    runs/
      trials.jsonl                       one line per scored run (the trial count)
      20261211-093000-ridge/             a scored run (a trial)
        config.yaml   the full config the run used
        meta.json     model, settings, data and config hashes, timings, trials so far
        metrics.json  pooled scores with intervals, per-fold scores, skill vs the null model
        oof.parquet   out-of-fold predictions (row id, fold, target, prediction, null)
        folds.json    fold sizes and date ranges
        model.joblib  the pipeline refitted on every train row, for scoring new data
      _checks/<run>-check-<time>/        reproduction checks: not trials
      _test/                             the sealed test set's guard (dstk.sealed)

Every scored run counts as a trial, whatever its result, so the luck hurdle grows with
every idea tried. Reproduction checks don't count.
"""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from dstk.config import Config
from dstk.metrics import METRICS, hurdle_z, p_beats_luck

TRIALS = "trials.jsonl"
CHECKS = "_checks"
REPRODUCTION = "reproduction.json"  # a check's verdict
EXPLAIN = "explain"  # permutation importance and SHAP values
FILES = ("config.yaml", "meta.json", "metrics.json", "oof.parquet", "folds.json")


def _now() -> datetime:
    return datetime.now(UTC)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", text).strip("-") or "run"


@dataclass
class RunStore:
    root: Path

    @classmethod
    def for_config(cls, cfg: Config) -> "RunStore":
        return cls(cfg.resolve(cfg.run.dir))

    # --- writing ---------------------------------------------------------------------
    def new_dir(self, label: str, check_of: str | None = None) -> tuple[str, Path]:
        stamp = _now().strftime("%Y%m%d-%H%M%S")
        if check_of:
            base, parent = f"{check_of}-check-{stamp}", self.root / CHECKS
        else:
            base, parent = f"{stamp}-{_slug(label)}", self.root
        run_id, n = base, 1
        while (parent / run_id).exists():
            n += 1
            run_id = f"{base}-{n}"
        path = parent / run_id
        path.mkdir(parents=True)
        return run_id, path

    def save(
        self,
        path: Path,
        cfg: Config,
        meta: dict,
        metrics: dict,
        oof: pd.DataFrame,
        folds: list[dict],
        model: Any | None = None,
    ) -> None:
        raw = cfg.model_dump(mode="json", exclude={"base_dir"})
        (path / "config.yaml").write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
        _write_json(path / "meta.json", meta)
        _write_json(path / "metrics.json", metrics)
        _write_json(path / "folds.json", folds)
        oof.to_parquet(path / "oof.parquet", index=False)
        if model is not None:
            joblib.dump(model, path / "model.joblib")

    def save_explanations(self, path: Path, explanations: dict) -> None:
        """explain/<name>.parquet for each table, explain/meta.json for the rest."""
        frames = {k: v for k, v in explanations.items() if isinstance(v, pd.DataFrame)}
        if not frames and not explanations.get("meta"):
            return
        folder = path / EXPLAIN
        folder.mkdir(exist_ok=True)
        for name, frame in frames.items():
            frame.to_parquet(folder / f"{name}.parquet", index=False)
        _write_json(folder / "meta.json", explanations.get("meta") or {})

    def explanation(self, run_id: str, name: str) -> pd.DataFrame | None:
        """A saved explanation table (permutation, permutation_by_fold, shap_values,
        shap_data, shap_importance), or None if the run has none."""
        path = self.path(run_id) / EXPLAIN / f"{name}.parquet"
        return pd.read_parquet(path) if path.exists() else None

    def record_trial(self, run_id: str, meta: dict, metrics: dict) -> None:
        primary = metrics["primary"]
        line = {
            "run": run_id,
            "at": meta["finished_at"],
            "model": meta["label"],
            "metric": primary,
            "value": metrics["scores"][primary]["value"],
            "z": metrics["skill"]["z"],
        }
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / TRIALS).open("a", encoding="utf-8") as f:
            f.write(json.dumps(line, default=_jsonable) + "\n")

    # --- reading ---------------------------------------------------------------------
    def n_trials(self) -> int:
        path = self.root / TRIALS
        if not path.exists():
            return 0
        return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

    def run_dirs(self, include_checks: bool = False) -> list[Path]:
        if not self.root.exists():
            return []
        dirs = [p for p in self.root.iterdir() if (p / "meta.json").exists()]
        if include_checks and (self.root / CHECKS).exists():
            dirs += [p for p in (self.root / CHECKS).iterdir() if (p / "meta.json").exists()]
        return sorted(dirs)

    def path(self, run_id: str) -> Path:
        for p in (self.root / run_id, self.root / CHECKS / run_id):
            if (p / "meta.json").exists():
                return p
        raise FileNotFoundError(f"no run {run_id!r} in {self.root}")

    def meta(self, run_id: str) -> dict:
        return _read_json(self.path(run_id) / "meta.json")

    def metrics(self, run_id: str) -> dict:
        return _read_json(self.path(run_id) / "metrics.json")

    def oof(self, run_id: str) -> pd.DataFrame:
        return pd.read_parquet(self.path(run_id) / "oof.parquet")

    def config(self, run_id: str) -> dict:
        return yaml.safe_load((self.path(run_id) / "config.yaml").read_text(encoding="utf-8"))

    def load_model(self, run_id: str):
        """The saved pipeline bundle: {'pipeline', 'features', 'task', 'target', ...}."""
        path = self.path(run_id) / "model.joblib"
        if not path.exists():
            raise FileNotFoundError(f"run {run_id!r} has no saved model (run.save_model: false)")
        return joblib.load(path)

    def leaderboard(self, include_checks: bool = False) -> pd.DataFrame:
        """One row per run, best first by the primary metric, with the current luck hurdle."""
        n = self.n_trials()
        rows = []
        for p in self.run_dirs(include_checks):
            meta, m = _read_json(p / "meta.json"), _read_json(p / "metrics.json")
            primary = m["primary"]
            row = {
                "run": meta["run_id"],
                "kind": meta["kind"],
                "model": meta["label"],
                "family": meta["family"],
                "task": meta["task"],
                "metric": primary,
            }
            for name, s in m["scores"].items():
                row[name] = s["value"]
                row[f"{name}_low"], row[f"{name}_high"] = s["low"], s["high"]
            sk = m["skill"]
            z = sk["z"] if sk["z"] is not None else np.nan
            row |= {
                "null": sk["null_value"],
                "improvement": sk["improvement"],
                "skill_z": z,
                "p_beats_luck": p_beats_luck(z, max(n, 1)),
                "beats_luck": bool(z > hurdle_z(max(n, 1))) if not np.isnan(z) else False,
                "trials_at_run": meta.get("trials_at_run"),
                "n_folds": meta["n_folds"],
                "seconds": meta["seconds"],
                "run_at": meta["finished_at"],
            }
            rows.append(row)
        df = pd.DataFrame(rows)
        if df.empty:
            return df
        out = []
        for metric, g in df.groupby("metric", sort=False):
            asc = not METRICS[metric].greater_is_better
            out.append(g.sort_values(metric, ascending=asc))
        return pd.concat(out, ignore_index=True)


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.integer | np.floating):
        return o.item()
    if isinstance(o, pd.Timestamp | datetime):
        return o.isoformat()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, float) and np.isnan(o):
        return None
    return str(o)


def _clean(o: Any) -> Any:
    """NaN -> None recursively, so the JSON is valid."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, list | tuple):
        return [_clean(v) for v in o]
    if isinstance(o, float | np.floating) and np.isnan(o):
        return None
    return o


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_clean(obj), indent=2, default=_jsonable), encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))
