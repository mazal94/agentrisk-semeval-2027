"""Metrics and MAE-optimal decoding for ordinal severity (1..5)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

LEVELS = np.arange(1, 6)


def mae(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def report(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    yt, yp = np.asarray(y_true), np.asarray(y_pred)
    err = yp - yt
    per_level = {
        int(k): {"n": int((yt == k).sum()), "mae": float(np.abs(err[yt == k]).mean())}
        for k in LEVELS
        if (yt == k).any()
    }
    return {
        "n": int(len(yt)),
        "mae": mae(yt, yp),
        "accuracy": float((yt == yp).mean()),
        "rmse": float(np.sqrt((err**2).mean())),
        "qwk": float(cohen_kappa_score(yt, yp, weights="quadratic", labels=LEVELS)),
        "macro_f1": float(f1_score(yt, yp, average="macro", labels=LEVELS, zero_division=0)),
        "mean_bias": float(err.mean()),
        "severe_error_rate": float((np.abs(err) >= 2).mean()),
        "per_level": per_level,
        "confusion": confusion_matrix(yt, yp, labels=LEVELS).tolist(),
    }


def dist_median(dist: Sequence[float]) -> int:
    """MAE-optimal integer for a distribution over levels 1..5."""
    p = np.asarray(dist, dtype=float)
    p = p / p.sum()
    return int(LEVELS[np.searchsorted(np.cumsum(p), 0.5)])


def expected_value(dist: Sequence[float]) -> float:
    p = np.asarray(dist, dtype=float)
    return float((p / p.sum()) @ LEVELS)


def apply_thresholds(scores: Sequence[float], thresholds: Sequence[float]) -> np.ndarray:
    """Map continuous scores to 1..5 with 4 increasing cut points."""
    return 1 + np.searchsorted(np.asarray(thresholds), np.asarray(scores), side="right")


def fit_thresholds(
    scores: Sequence[float], y: Sequence[int], grid_step: float = 0.05
) -> list[float]:
    """Coordinate-descent search of 4 cut points that minimise MAE.

    Only 4 parameters, fitted on out-of-fold scores, so it is hard to overfit.
    """
    s, yt = np.asarray(scores, float), np.asarray(y)
    th = [1.5, 2.5, 3.5, 4.5]
    for _ in range(5):
        for i in range(4):
            lo = th[i - 1] + grid_step if i > 0 else 0.5
            hi = th[i + 1] - grid_step if i < 3 else 5.5
            best_t, best_m = th[i], mae(yt, apply_thresholds(s, th))
            for t in np.arange(lo, hi + 1e-9, grid_step):
                cand = th[:i] + [float(t)] + th[i + 1 :]
                m = mae(yt, apply_thresholds(s, cand))
                if m < best_m - 1e-12:
                    best_t, best_m = float(t), m
            th[i] = best_t
    return th
