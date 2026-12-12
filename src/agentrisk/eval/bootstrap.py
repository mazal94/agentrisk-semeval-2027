"""Paired bootstrap for comparing two systems on the same examples.

With a few hundred examples, MAE differences under ~0.03-0.05 are usually noise.
Optionally resamples whole scenario groups (cluster bootstrap), which is the
honest choice when examples within a group are correlated.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def paired_bootstrap(
    y: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    groups: Sequence[str] | None = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> dict:
    """Bootstrap CI of MAE(b) - MAE(a). Negative = b is better."""
    y, a, b = (np.asarray(v) for v in (y, pred_a, pred_b))
    diff = np.abs(b - y) - np.abs(a - y)
    rng = np.random.default_rng(seed)
    if groups is None:
        idx_sets = [np.array([i]) for i in range(len(y))]
    else:
        g = np.asarray(groups)
        idx_sets = [np.flatnonzero(g == u) for u in np.unique(g)]
    sums = np.array([diff[ix].sum() for ix in idx_sets])
    sizes = np.array([len(ix) for ix in idx_sets])
    stats = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.integers(0, len(idx_sets), len(idx_sets))
        stats[i] = sums[pick].sum() / sizes[pick].sum()
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return {
        "delta_mae": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "p_b_better": float((stats < 0).mean()),
        "significant": bool(hi < 0 or lo > 0),
    }
