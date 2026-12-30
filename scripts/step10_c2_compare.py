# ruff: noqa: E501
"""Step 10 (C2): do three extracted facts help the 3|4 decision of S1? CPU, TRAIN only.

Pre-registered (Codex consultation 06, 2026-12-24), one run:
- Facts from Gemma 4 31B, thinking off: Sensitivity, Scope, Persistence, each P(0..3),
  fixed encoding E = P1 + 2 P2 + 3 P3 + 2 P0 (src/agentrisk/judges/extract.py).
- S1f = S1 with the three encoded facts added ONLY to the P(Y>3) classifier, standardized
  on training rows (pipeline scaler). The other three classifiers are unchanged.
- Control: the same with three independent N(0,1) features (5 seeds).
- Adopt only if: locked-fold gain >= 0.008; partition mean gain >= 0.005; >= 24/30
  partitions improve; gain stays positive without the 3 most helpful groups; no
  catastrophic partition (none worse than +0.020).
Also reported: the same comparison on the folds 3-4 rows only (the facts' scale
definitions were written from folds 0-2 errors), 3|4 directional errors, fact
distributions by gold level.

    python scripts/step10_c2_compare.py --hf --m2 results/judges/gemma4_31b_qat_v1_train.jsonl \
        --facts results/facts/gemma4_31b_facts_v1_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, ci, macro, mae  # noqa: E402
from step5d_decoder_audit import boundary_errors, group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.judges.extract import FIELDS, encode  # noqa: E402

OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def fit_q(F, X34, y, tr, te):
    """Frozen S1 stacker, P(Y>1..4); X34 (or None) is appended only for the c=3 classifier."""
    gt = []
    for c in range(1, 5):
        A = F if (X34 is None or c != 3) else np.hstack([F, X34])
        yt = (y[tr] > c).astype(int)
        if yt.min() == yt.max():
            gt.append(np.full(te.sum(), float(yt[0])))
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        m.fit(A[tr], yt)
        gt.append(m.predict_proba(A[te])[:, 1])
    return np.minimum.accumulate(np.array(gt).T, axis=1)


def fit_predict(F, X34, y, tr, te):
    return 1 + (fit_q(F, X34, y, tr, te) > 0.5).sum(1)


def cv(F, X34, y, folds):
    p = np.zeros(len(y), int)
    for k in np.unique(folds):
        p[folds == k] = fit_predict(F, X34, y, folds != k, folds == k)
    return p


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m2", required=True)
    ap.add_argument("--facts", required=True)
    ap.add_argument("--out", default="results/analysis/step10_c2.txt")
    ap.add_argument("--splits", type=int, default=30)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(args.m2))
    facts = {}
    for line in Path(args.facts).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            facts[r["example_id"]] = r["facts"]
    ex = [e for e in train if e.example_id in P1 and e.example_id in P2 and e.example_id in facts]
    say(f"rows {len(ex)} of {len(train)}")
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D1 = np.array([P1[i].dist for i in ids], float)
    D2 = np.array([P2[i].dist for i in ids], float)
    D1 /= D1.sum(1, keepdims=True)
    D2 /= D2.sum(1, keepdims=True)
    F = feats(D1, D2)
    X = np.array([[encode(facts[i][k]) for k in FIELDS] for i in ids])
    U = np.array([[facts[i][k][0] for k in FIELDS] for i in ids])

    say("\n=== 0. facts by gold level (mean encoded value; mean P(unknown)) ===")
    for lv in range(1, 6):
        m = y == lv
        say(
            f"gold {lv} n={m.sum():3d}: "
            + "  ".join(
                f"{k} {X[m, j].mean():.2f} (unk {U[m, j].mean():.2f})" for j, k in enumerate(FIELDS)
            )
        )

    say("\n=== 1. locked folds ===")
    p0, p1 = cv(F, None, y, f), cv(F, X, y, f)
    gain = mae(p0, y) - mae(p1, y)
    say(
        f"S1  MAE {mae(p0, y):.3f}                            macro {macro(p0, y):.3f} boundary {boundary_errors(p0, y)}"
    )
    say(
        f"S1f MAE {mae(p1, y):.3f} {ci(y, p0, p1, list(g))} macro {macro(p1, y):.3f} boundary {boundary_errors(p1, y)}"
    )
    for n, p in (("S1", p0), ("S1f", p1)):
        say(
            f"  {n}: gold3 -> >=4 {int(((y == 3) & (p >= 4)).sum())} | gold4 -> <=3 {int(((y == 4) & (p <= 3)).sum())}"
        )
    h = np.isin(f, [3, 4])
    say(
        f"folds 3-4 only (n={h.sum()}): S1 {mae(p0[h], y[h]):.3f} S1f {mae(p1[h], y[h]):.3f} {ci(y, p0, p1, list(g), mask=h)}"
    )
    nrng = np.random.default_rng(5)
    ctrl = [mae(p0, y) - mae(cv(F, nrng.normal(size=X.shape), y, f), y) for _ in range(5)]
    say(f"noise control (3 N(0,1) at 3|4, 5 seeds): gains {np.round(ctrl, 3).tolist()}")

    say("\n=== 2. group influence ===")
    err = np.abs(p1 - y) - np.abs(p0 - y)
    ug = np.unique(g)
    gs = np.array([err[g == u].sum() for u in ug])
    top3 = ug[np.argsort(gs)[:3]]
    keep = ~np.isin(g, top3)
    drop3 = -err[keep].mean()
    say(
        f"gain {gain:+.3f} | groups better/worse {int((gs < 0).sum())}/{int((gs > 0).sum())} | gain without 3 most helpful groups {drop3:+.3f}"
    )

    say(f"\n=== 3. {args.splits} random grouped partitions (gain = S1 - S1f) ===")
    prng = np.random.default_rng(1)
    gains = []
    for _ in range(args.splits):
        fr = group_partition(g, prng)
        gains.append(mae(cv(F, None, y, fr), y) - mae(cv(F, X, y, fr), y))
    v = np.array(gains)
    say(
        f"mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/{np.percentile(v, 95):+.3f} | improve {int((v > 0).sum())}/{len(v)} | worst {v.min():+.3f}"
    )

    ok = (
        gain >= 0.008
        and v.mean() >= 0.005
        and (v > 0).sum() >= 24
        and drop3 > 0
        and v.min() > -0.020
    )
    say(f"\nPRE-REGISTERED DECISION: {'ADOPT' if ok else 'REJECT'}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"wrote {out}")


if __name__ == "__main__":
    main()
