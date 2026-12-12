"""Grouped, label-stratified K-fold assignment.

Examples that share a ``scenario_group`` always land in the same fold, so the
CV estimate reflects performance on unseen scenarios (as the hidden test set is
built from new scenarios).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from agentrisk.data.schema import Example


def make_folds(examples: list[Example], n_folds: int = 5, seed: int = 13) -> dict[str, int]:
    if any(e.risk_severity is None for e in examples):
        raise ValueError("Folds need labelled examples")
    ids = [e.example_id for e in examples]
    y = np.array([e.risk_severity for e in examples])
    groups = [e.scenario_group or e.example_id for e in examples]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    assignment: dict[str, int] = {}
    for fold, (_, val_idx) in enumerate(sgkf.split(np.zeros(len(ids)), y, groups)):
        for i in val_idx:
            assignment[ids[i]] = fold
    check_folds(examples, assignment)
    return assignment


def check_folds(examples: list[Example], assignment: dict[str, int]) -> None:
    group_folds: dict[str, set[int]] = defaultdict(set)
    for e in examples:
        group_folds[e.scenario_group or e.example_id].add(assignment[e.example_id])
    leaking = {g: f for g, f in group_folds.items() if len(f) > 1}
    if leaking:
        raise AssertionError(f"Scenario groups split across folds: {sorted(leaking)[:5]}")


def save_folds(assignment: dict[str, int], path: Path, meta: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": meta or {}, "folds": dict(sorted(assignment.items()))}
    path.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def load_folds(path: Path) -> dict[str, int]:
    return json.loads(path.read_text(encoding="utf-8"))["folds"]


def iter_folds(examples: list[Example], assignment: dict[str, int]):
    """Yield (fold, train_examples, val_examples)."""
    for k in sorted(set(assignment.values())):
        train = [e for e in examples if assignment[e.example_id] != k]
        val = [e for e in examples if assignment[e.example_id] == k]
        yield k, train, val
