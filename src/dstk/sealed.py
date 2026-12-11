"""The sealed test set: chosen up front, never used for choices, scored once.

Labels per row:
- train: used for cross-validation and fitting.
- test: held out. Its labels are read only inside `open_test_set`, which refuses a
  second use.
- gap: training rows whose target overlaps the test period (time + horizon, or the
  target_end column, reaches the first test time). They are dropped so no training label
  overlaps the test period.

Where the labels come from:
1. `dataset.split` column (its train/test labels), if the contract has one; otherwise
2. `validation.test.start`: rows at or after this time are test; otherwise
3. `validation.test.fraction`: a seeded holdout (group-aware with a group column,
   stratified for classification); otherwise
4. no test set: every row is train.

The guard writes `<guard_dir>/opened.json` *before* any test label is read, so a run
that crashes halfway still counts as a use. To accept that a rerun is no longer an
unbiased test, delete that folder by hand.
"""

import hashlib
import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from dstk.config import Config

TRAIN, TEST, GAP = "train", "test", "gap"
MARKER = "opened.json"
RESULT = "result.json"


class SealedTestAlreadyOpened(RuntimeError):
    pass


def assign_split(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """train / test / gap for every row, on df's index."""
    d, test_cfg = cfg.dataset, cfg.validation.test
    labels = pd.Series(TRAIN, index=df.index, dtype=object)
    if d.split and d.split in df.columns:
        names = d.split_labels
        raw = df[d.split]
        unknown = set(raw.dropna().unique()) - {names.train, names.test}
        if unknown:
            raise ValueError(f"unknown split labels {sorted(map(str, unknown))} in {d.split!r}")
        labels[raw == names.test] = TEST
    elif test_cfg.start:
        if not d.time:
            raise ValueError("validation.test.start needs dataset.time")
        labels[df[d.time] >= pd.Timestamp(test_cfg.start)] = TEST
    elif test_cfg.fraction:
        labels.iloc[_holdout(df, cfg, test_cfg.fraction)] = TEST
    return _mark_gap(df, cfg, labels)


def _holdout(df: pd.DataFrame, cfg: Config, fraction: float) -> np.ndarray:
    idx = np.arange(len(df))
    d = cfg.dataset
    if d.group:
        gss = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=cfg.seed)
        _, test = next(gss.split(idx, groups=df[d.group]))
        return test
    stratify = None
    if cfg.task.classification and len(d.targets) == 1:
        stratify = df[d.targets[0]].astype(str)
    _, test = train_test_split(idx, test_size=fraction, random_state=cfg.seed, stratify=stratify)
    return np.sort(test)


def _mark_gap(df: pd.DataFrame, cfg: Config, labels: pd.Series) -> pd.Series:
    t, v = cfg.dataset.time, cfg.validation
    is_test = labels == TEST
    if not t or t not in df.columns or not is_test.any() or not (v.horizon or v.target_end):
        return labels
    from dstk.splits import target_end

    first_test = df.loc[is_test, t].min()
    overlap = (labels == TRAIN) & (target_end(df, cfg) >= first_test)
    labels[overlap] = GAP
    return labels


def split_summary(labels: pd.Series) -> dict[str, int]:
    counts = labels.value_counts()
    return {k: int(counts.get(k, 0)) for k in (TRAIN, TEST, GAP)}


# --- run-once guard -----------------------------------------------------------------------
@dataclass
class SealedGuard:
    root: Path

    @classmethod
    def for_config(cls, cfg: Config) -> "SealedGuard":
        return cls(cfg.resolve(cfg.validation.test.guard_dir))

    @property
    def used(self) -> bool:
        return (self.root / MARKER).exists()

    def info(self) -> dict | None:
        if not self.used:
            return None
        return json.loads((self.root / MARKER).read_text(encoding="utf-8"))

    def ensure_unused(self) -> None:
        if self.used:
            when = (self.info() or {}).get("opened_at", "?")
            raise SealedTestAlreadyOpened(
                f"The sealed test set was already opened ({when}, {self.root / MARKER}). It is "
                "meant to be scored once: a test set that is looked at, tweaked against and "
                "looked at again is no longer a test. Delete that folder only if you accept "
                "that a rerun is not an unbiased estimate."
            )

    def open(self, note: str, config_hash: str) -> None:
        self.ensure_unused()
        self.root.mkdir(parents=True, exist_ok=True)
        payload = {
            "opened_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "note": note,
            "config_hash": config_hash,
        }
        (self.root / MARKER).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def record(self, result: dict) -> None:
        if not self.used:
            raise RuntimeError("record a test result only inside open_test_set")
        text = json.dumps(result, indent=2, default=str)
        (self.root / RESULT).write_text(text, encoding="utf-8")


def config_hash(cfg: Config) -> str:
    raw = cfg.model_dump_json(exclude={"base_dir"})
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class SealedTest:
    """What `open_test_set` yields: train and test rows, and a way to record the result."""

    train: pd.DataFrame
    test: pd.DataFrame
    guard: SealedGuard

    def record(self, result: dict) -> None:
        self.guard.record(result)


@contextmanager
def open_test_set(df: pd.DataFrame, cfg: Config, note: str = "") -> Iterator[SealedTest]:
    """Open the sealed test set once. Refuses if it was opened before.

    The marker is written before the test rows are handed over, so a crash still counts.
    """
    labels = assign_split(df, cfg)
    if not (labels == TEST).any():
        raise ValueError("there is no test set: set dataset.split, test.start or test.fraction")
    guard = SealedGuard.for_config(cfg)
    guard.open(note, config_hash(cfg))
    yield SealedTest(df[labels == TRAIN], df[labels == TEST], guard)
