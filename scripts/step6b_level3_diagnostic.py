# ruff: noqa: E501, B905
"""Step 6b: is the S1 gain discrimination or a level-3 prior shift? (CPU, TRAIN only)

Codex consultation 04 asked for this before trusting S1 = stacker(v1 + Gemma):
- predicted-label histograms and full 5x5 confusion matrices for S0 and S1;
- on gold {3, 4} rows, directional errors and the AUROC of the cross-fitted
  cumulative probability q3 = P(Y > 3), plus q2 = P(Y > 2) on gold {2, 3} and
  q1 on gold {1, 2}, with a paired group bootstrap of the AUROC difference.
If AUROC rises, S1 discriminates better; if it is flat while the labels move,
the gain is a threshold shift and more exposed to a label-prior change on test.

    python scripts/step6b_level3_diagnostic.py --hf --m2 results/judges/gemma4_31b_qat_v1_train.jsonl
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, ev  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

OUT: list[str] = []
EPS = 1e-6


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def feats(*Ds):
    return np.hstack([np.log(D + EPS) for D in Ds] + [ev(D)[:, None] for D in Ds])


def oof_q(X, y, folds, C=0.3):
    """Cross-fitted monotone cumulative probabilities q_k = P(Y > k), k = 1..4."""
    Q = np.zeros((len(y), 4))
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        for c in range(1, 5):
            yt = (y[tr] > c).astype(int)
            if yt.min() == yt.max():
                Q[te, c - 1] = float(yt[0])
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(X[tr], yt)
            Q[te, c - 1] = m.predict_proba(X[te])[:, 1]
    return np.minimum.accumulate(Q, axis=1)


def confusion(y, p):
    M = np.zeros((5, 5), int)
    for a, b in zip(y, p):
        M[a - 1, b - 1] += 1
    return M


def auc_boot(y, s0, s1, groups, lo, reps=2000, seed=0):
    """AUROC of q_lo on gold in {lo, lo+1}; paired group bootstrap of S1 - S0."""
    keep = np.isin(y, [lo, lo + 1])
    yy, a, b, gg = (y[keep] > lo).astype(int), s0[keep], s1[keep], groups[keep]
    base = (roc_auc_score(yy, a), roc_auc_score(yy, b))
    ug = np.unique(gg)
    idx = {u: np.flatnonzero(gg == u) for u in ug}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(reps):
        rows = np.concatenate([idx[u] for u in rng.choice(ug, len(ug))])
        if yy[rows].min() == yy[rows].max():
            continue
        d.append(roc_auc_score(yy[rows], b[rows]) - roc_auc_score(yy[rows], a[rows]))
    lo_ci, hi_ci = np.percentile(d, [2.5, 97.5])
    return int(keep.sum()), base, base[1] - base[0], (lo_ci, hi_ci)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", default="results/analysis/step6b_level3.txt")
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(args.m2))
    ex = [e for e in train if e.example_id in P1 and e.example_id in P2]
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D1 = np.array([P1[i].dist for i in ids], float)
    D2 = np.array([P2[i].dist for i in ids], float)
    D1 /= D1.sum(1, keepdims=True)
    D2 /= D2.sum(1, keepdims=True)

    Q0, Q1 = oof_q(feats(D1), y, f), oof_q(feats(D1, D2), y, f)
    p0, p1 = 1 + (Q0 > 0.5).sum(1), 1 + (Q1 > 0.5).sum(1)
    say(f"n={len(y)}  MAE S0 {np.abs(p0 - y).mean():.3f}  S1 {np.abs(p1 - y).mean():.3f}")

    say("\n=== 1. label histograms (levels 1..5) ===")
    say(f"gold {np.bincount(y, minlength=6)[1:].tolist()}")
    say(f"S0   {np.bincount(p0, minlength=6)[1:].tolist()}")
    say(f"S1   {np.bincount(p1, minlength=6)[1:].tolist()}")

    say("\n=== 2. confusion (rows gold 1..5, cols predicted 1..5) ===")
    for name, p in (("S0", p0), ("S1", p1)):
        say(name)
        for r, row in enumerate(confusion(y, p), 1):
            say(f"  gold {r}: {row.tolist()}")

    say("\n=== 3. directional errors at 3|4 (gold 3 or 4 only) ===")
    for name, p in (("S0", p0), ("S1", p1)):
        up = int(((y == 3) & (p >= 4)).sum())
        down = int(((y == 4) & (p <= 3)).sum())
        say(f"{name}: gold3 -> >=4 {up} | gold4 -> <=3 {down}")

    say(
        "\n=== 4. discrimination: AUROC of cross-fitted q_k on gold {k, k+1} (paired group bootstrap) ==="
    )
    for k in (1, 2, 3):
        n, (a0, a1), d, (lo, hi) = auc_boot(y, Q0[:, k - 1], Q1[:, k - 1], g, k)
        say(f"{k}|{k + 1} n={n}: S0 {a0:.3f}  S1 {a1:.3f}  d {d:+.3f} [{lo:+.3f},{hi:+.3f}]")
    say(
        "\nReading: a rise in AUROC at 3|4 means S1 separates 3 from 4 better; a flat AUROC with"
        " changed labels means the gain is a threshold shift."
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
