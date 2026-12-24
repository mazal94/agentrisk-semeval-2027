"""Which folds each LoRA run trains on, and how its predictions are assembled.

A run is identified by the folds it holds out. It trains on every other fold and
predicts all of its held-out folds.

- Stage 1: holdouts {k}, 5 runs. Out-of-fold predictions for every train example.
- Stage 2 (nested): when outer fold k is the test fold, the stacker's training rows
  need predictions from models that saw neither fold k nor the row's own fold j.
  That model holds out {j, k}. It is the same model for (outer k, inner j) and
  (outer j, inner k), so 5 folds need C(5,2) = 10 extra runs rather than 20.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations

import numpy as np

Holdout = tuple[int, ...]


def stage_holdouts(stage: int, folds: Sequence[int]) -> list[Holdout]:
    fs = sorted({int(k) for k in folds})  # plain ints: holdouts are written to JSON
    if stage not in (1, 2):
        raise ValueError(f"unknown stage {stage}")
    return list(combinations(fs, stage))


def run_name(name: str, holdout: Sequence[int]) -> str:
    return f"{name}_holdout{'-'.join(str(k) for k in sorted(holdout))}"


def split_ids(assignment: Mapping[str, int], holdout: Sequence[int]) -> tuple[list[str], list[str]]:
    held = set(holdout)
    if not held or not held < set(assignment.values()):
        raise ValueError(f"holdout {sorted(held)} must be a proper subset of the folds")
    train = [i for i, k in assignment.items() if k not in held]
    val = [i for i, k in assignment.items() if k in held]
    return train, val


def oof_matrix(
    dists: Mapping[Holdout, Mapping[str, Sequence[float]]],
    ids: Sequence[str],
    folds: Sequence[int],
) -> np.ndarray:
    """Stage-1 predictions: row i comes from the run that held out only its fold."""
    return np.array([dists[(int(k),)][i] for i, k in zip(ids, folds, strict=True)], float)


def nested_matrix(
    dists: Mapping[Holdout, Mapping[str, Sequence[float]]],
    ids: Sequence[str],
    folds: Sequence[int],
    outer: int,
) -> np.ndarray:
    """Predictions to use when `outer` is the test fold.

    Test rows come from the {outer} run, training rows of fold j from the {j, outer}
    run. No model behind this matrix has seen a label of the outer fold.
    """
    rows = []
    for i, k in zip(ids, folds, strict=True):
        key = tuple(sorted({int(k), int(outer)}))
        rows.append(dists[key][i])
    return np.array(rows, float)
