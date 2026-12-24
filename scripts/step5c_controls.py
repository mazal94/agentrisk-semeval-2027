# ruff: noqa: E501, B905
"""Step 5c: controls for the step 5b stacking result (CPU, TRAIN only, no dev).

Step 5b found that only the "strict" fits (fit rows of fold k restricted to rows
whose F1/F2 reference cases avoid fold k) beat v1 significantly. Two things could
explain that without any real gain from F2:

1. the stacker alone recalibrates v1 (earlier LR(judge) gave 0.227), and
2. fitting on the smaller strict subset changes MAE by itself (f1_strict was 0.020
   better than f1 with no ensembling at all).

So this script scores, on the same folds and the same fit rows:
- v1 thresholds and v1-only stackers, normal and strict;
- the v1+f2 stackers against the v1-only stacker fitted on the same rows;
- a random-subset control: thresholds fitted on a random subset of the other
  folds of the same size as the strict subset, repeated, to show threshold noise.

    python scripts/step5c_controls.py --hf
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, SHOTS, ci, dmedian, ev, macro, mae  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.eval.metrics import apply_thresholds, fit_thresholds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

OUT: list[str] = []


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--out", default="results/analysis/step5c.txt")
    ap.add_argument("--reps", type=int, default=200)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    runs = {k: RUNS[k] for k in ("v1", "f1", "f2")}
    P = {k: read_predictions(Path(p)) for k, p in runs.items()}
    ex = [e for e in train if all(e.example_id in r for r in P.values())]
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = [e.scenario_group or e.example_id for e in ex]
    D = {k: np.array([P[k][i].dist for i in ids], float) for k in P}
    for k in D:
        D[k] /= D[k].sum(1, keepdims=True)
    n = len(ex)

    shots = {k: json.loads(Path(p).read_text()) for k, p in SHOTS.items()}
    shot_folds = [{A[s["id"]] for k in shots for s in shots[k].get(i, [])} for i in ids]
    clean = {k: np.array([k not in sf for sf in shot_folds]) for k in range(5)}

    def rows(k, mode, rng=None):
        tr = f != k
        if mode == "strict":
            return tr & clean[k]
        if mode == "random":
            m = int((tr & clean[k]).sum())
            keep = rng.choice(np.flatnonzero(tr), m, replace=False)
            out = np.zeros(n, bool)
            out[keep] = True
            return out
        return tr

    def cv(make, mode="all", rng=None):
        out = np.zeros(n, int)
        for k in range(5):
            te = f == k
            out[te] = make(rows(k, mode, rng), te)
        return out

    def thr(score, mode="all", rng=None):
        return cv(
            lambda tr, te: apply_thresholds(score[te], fit_thresholds(score[tr], y[tr])), mode, rng
        )

    def stack(ks, kind, mode, C=0.3):
        X = np.hstack([np.log(D[k] + 1e-6) for k in ks] + [ev(D[k])[:, None] for k in ks])

        def make(tr, te):
            if kind == "multinomial":
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                m.fit(X[tr], y[tr])
                pr = np.zeros((te.sum(), 5))
                pr[:, m.classes_ - 1] = m.predict_proba(X[te])
                return dmedian(pr + 1e-9)
            gt = []
            for c in range(1, 5):
                yt = (y[tr] > c).astype(int)
                if yt.min() == yt.max():
                    gt.append(np.full(te.sum(), float(yt[0])))
                    continue
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                m.fit(X[tr], yt)
                gt.append(m.predict_proba(X[te])[:, 1])
            gt = np.minimum.accumulate(np.array(gt), axis=0)
            return 1 + (gt > 0.5).sum(0)

        return cv(make, mode)

    say(f"n={n}")
    say("\n=== A. strict subset composition (label counts of fit rows) ===")
    for k in range(5):
        a, s = rows(k, "all"), rows(k, "strict")
        say(
            f"fold {k}: all {int(a.sum())} {dict(sorted(Counter(y[a].tolist()).items()))} | strict {int(s.sum())} {dict(sorted(Counter(y[s].tolist()).items()))}"
        )

    say("\n=== B. thresholds: all rows vs strict rows vs random subset of the same size ===")
    base = thr(ev(D["v1"]))
    for k in ("v1", "f1", "f2"):
        a = thr(ev(D[k]))
        s = thr(ev(D[k]), "strict")
        rng = np.random.default_rng(0)
        r = np.array([mae(thr(ev(D[k]), "random", rng), y) for _ in range(args.reps)])
        say(
            f"{k}: all {mae(a, y):.3f} | strict {mae(s, y):.3f} | random same-size "
            f"mean {r.mean():.3f} p5/p50/p95 {np.percentile(r, 5):.3f}/{np.percentile(r, 50):.3f}/{np.percentile(r, 95):.3f} "
            f"| P(random <= strict) {(r <= mae(s, y)).mean():.2f}"
        )
    v1s = thr(ev(D["v1"]), "strict")
    say(f"v1_strict vs v1: {ci(y, base, v1s, g)}")

    say("\n=== C. stackers: does F2 add anything over a v1-only stacker on the same rows? ===")
    S = {}
    for kind in ("ordinal", "multinomial"):
        for mode in ("all", "strict"):
            for ks in (["v1"], ["f2"], ["v1", "f2"], ["v1", "f1", "f2"]):
                S[(kind, mode, "+".join(ks))] = stack(ks, kind, mode)
    for kind in ("ordinal", "multinomial"):
        for mode in ("all", "strict"):
            ref = S[(kind, mode, "v1")]
            thr_ref = base if mode == "all" else v1s
            say(f"-- {kind} / fit rows {mode}")
            for name in ("v1", "f2", "v1+f2", "v1+f1+f2"):
                p = S[(kind, mode, name)]
                say(
                    f"   stack {name:9s} MAE {mae(p, y):.3f} macro {macro(p, y):.3f} | vs v1 thresholds same rows {ci(y, thr_ref, p, g)}"
                    + (f" | vs stack v1 same rows {ci(y, ref, p, g)}" if name != "v1" else "")
                )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(OUT), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
