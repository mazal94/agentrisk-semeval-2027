"""Choose labelled reference cases (shots) for each target example.

Leakage rules:
- the pool for a target in fold k is the TRAIN examples of the other folds only;
  groups never span folds, so a shot never shares the target's scenario_group;
- dev is never in the pool during CV (lockbox); at test time the pool is all train;
- only the shots' labels are shown, never the target's.

Strategies (k shots each, ordered least to most similar, most similar last):
- ``knn``: the k most similar.
- ``diverse``: around the similarity-weighted level m of the top 8, take the most
  similar example at each of round(m)-1, round(m), round(m)+1 (when one exists among
  the top ``window``), then fill by similarity. Counters copying the majority label.
- ``contrastive``: the 2 most similar, each followed by its scenario sibling from
  the pool with a different severity (when it exists), then fill by similarity.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from agentrisk.data.schema import Example

STRATEGIES = ("knn", "diverse", "contrastive")


@dataclass(frozen=True)
class Shot:
    example: Example
    similarity: float


def select_shots(
    targets: list[Example],
    pool: list[Example],
    sim: np.ndarray,
    strategy: str = "knn",
    k: int = 4,
    window: int = 30,
) -> dict[str, list[Shot]]:
    """sim[i, j] = similarity of targets[i] to pool[j]."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}")
    tgt_groups = {e.scenario_group for e in targets} - {None}
    if tgt_groups & {e.scenario_group for e in pool}:
        raise AssertionError("pool shares a scenario_group with the targets (leakage)")
    if any(e.risk_severity is None for e in pool):
        raise ValueError("pool examples need labels")
    by_group: dict[str, list[int]] = defaultdict(list)
    for j, e in enumerate(pool):
        by_group[e.scenario_group or e.example_id].append(j)
    sev = np.array([e.risk_severity for e in pool])
    out: dict[str, list[Shot]] = {}
    for i, t in enumerate(targets):
        order = list(np.argsort(-sim[i]))
        pick: list[int] = []
        if strategy == "diverse":
            top = order[:8]
            w = np.clip(sim[i, top], 1e-6, None)
            m = int(np.clip(np.rint((w * sev[top]).sum() / w.sum()), 1, 5))
            for lv in (m, m - 1, m + 1):
                j = next((j for j in order[:window] if sev[j] == lv and j not in pick), None)
                if j is not None:
                    pick.append(j)
        elif strategy == "contrastive":
            for j in order[:2]:
                if j not in pick:
                    pick.append(j)
                sib = [
                    s
                    for s in by_group[pool[j].scenario_group or pool[j].example_id]
                    if sev[s] != sev[j] and s not in pick
                ]
                if sib:
                    pick.append(max(sib, key=lambda s: sim[i, s]))
        for j in order:
            if len(pick) >= k:
                break
            if j not in pick:
                pick.append(j)
        pick = sorted(pick[:k], key=lambda j: sim[i, j])
        out[t.example_id] = [Shot(pool[j], float(sim[i, j])) for j in pick]
    return out
