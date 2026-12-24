# ruff: noqa: E501, B905
"""Step 6: does a second judge add information to the frozen v1 stacker? (CPU, TRAIN only)

Pre-registered (Codex consultation 02, 2026-12-23):
- Frozen decoder: ordinal stacker = 4 L2 logistic regressions (C=0.3, standardized)
  on [log P(1..5) + EV] per judge, monotone via cumulative minimum, label = 1 + #(q>0.5).
- Primary: S1 = stacker(v1 + model2) vs S0 = stacker(v1), locked grouped folds,
  paired cluster bootstrap; plus 30 random grouped partitions and group influence.
- Control: stacker(v1 + identical copy of v1), to separate regularization effects
  from new information.
Decision guide fixed before results (vs S0 = 0.224): <=0.204 strong; 0.205-0.213
attractive if robust; 0.214-0.219 marginal; 0.220-0.229 neutral; >=0.230 drop.

Also: model2 standalone (EV + OOF thresholds and its own stacker), error overlap,
monotonicity corrections, confident-mistake diagnostics, and the 8-parameter
per-boundary calibration ablation for v1.

    python scripts/step6_model2_compare.py --hf --m2 results/judges/gemma4_31b_qat_v1_train.jsonl
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, ci, ev, macro, mae, per_level  # noqa: E402
from step5d_decoder_audit import boundary_errors, cum, cv, dec_ev_thr, group_partition, logit  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

OUT: list[str] = []
EPS = 1e-6
STATS = {"viol": 0, "changed": 0, "rows": 0}


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def stacker(X, C=0.3, track=False):
    def dec(_, y, tr, te):
        gt = []
        for c in range(1, 5):
            yt = (y[tr] > c).astype(int)
            if yt.min() == yt.max():
                gt.append(np.full(te.sum(), float(yt[0])))
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(X[tr], yt)
            gt.append(m.predict_proba(X[te])[:, 1])
        q = np.array(gt).T
        qm = np.minimum.accumulate(q, axis=1)
        if track:
            STATS["rows"] += len(q)
            STATS["viol"] += int((np.diff(q, axis=1) > 0).any(1).sum())
            STATS["changed"] += int(((q > 0.5).sum(1) != (qm > 0.5).sum(1)).sum())
        return 1 + (qm > 0.5).sum(1)

    return dec


def feats(*Ds):
    return np.hstack([np.log(D + EPS) for D in Ds] + [ev(D)[:, None] for D in Ds])


def per_boundary_calib(D):
    """8 params: logit P(Y>k) = a_k + b_k logit q_k, separate LR per boundary."""
    L = logit(cum(D))

    def dec(_, y, tr, te):
        gt = []
        for k in range(4):
            yt = (y[tr] > k + 1).astype(int)
            m = LogisticRegression(C=1.0, max_iter=2000)
            m.fit(L[tr, k : k + 1], yt)
            gt.append(m.predict_proba(L[te, k : k + 1])[:, 1])
        return 1 + (np.minimum.accumulate(np.array(gt).T, axis=1) > 0.5).sum(1)

    return dec


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m2", required=True, help="model-2 predictions jsonl (TRAIN)")
    ap.add_argument("--out", default="results/analysis/step6_model2.txt")
    ap.add_argument("--splits", type=int, default=30)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1 = read_predictions(Path(RUNS["v1"]))
    P2 = read_predictions(Path(args.m2))
    ex = [e for e in train if e.example_id in P1 and e.example_id in P2]
    say(f"m2={args.m2}  rows with both judges: {len(ex)} of {len(train)}")
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D1 = np.array([P1[i].dist for i in ids], float)
    D2 = np.array([P2[i].dist for i in ids], float)
    D1 /= D1.sum(1, keepdims=True)
    D2 /= D2.sum(1, keepdims=True)
    n = len(ex)

    SYS = {
        "S0 stack(v1)": stacker(feats(D1), track=False),
        "S1 stack(v1+m2)": stacker(feats(D1, D2)),
        "dup stack(v1+v1)": stacker(feats(D1, D1)),
        "m2 stack(m2)": stacker(feats(D2)),
        "m2 ev_thr": dec_ev_thr,
        "v1 ev_thr": dec_ev_thr,
        "v1 per-boundary calib (8p)": per_boundary_calib(D1),
    }
    DD = {"m2 ev_thr": D2, "v1 ev_thr": D1}

    say("\n=== 1. locked grouped folds (boundary errors 1|2 2|3 3|4 4|5) ===")
    PR = {}
    for name, d in SYS.items():
        PR[name] = cv(d, DD.get(name), y, f)
    base = PR["S0 stack(v1)"]
    for name, p in PR.items():
        pl = per_level(p, y)
        lv_str = " ".join(f"{pl.get(lv, float('nan')):.2f}" for lv in range(1, 6))
        say(
            f"{name:27s} MAE {mae(p, y):.3f} {ci(y, base, p, list(g)) if name != 'S0 stack(v1)' else ' ' * 26} "
            f"macro {macro(p, y):.3f} L1-5 {lv_str} "
            f"boundary {boundary_errors(p, y)}"
        )
    s1 = PR["S1 stack(v1+m2)"]
    say(f"S1 vs dup control: {ci(y, PR['dup stack(v1+v1)'], s1, list(g))}")
    STATS.update(viol=0, changed=0, rows=0)
    cv(stacker(feats(D1, D2), track=True), None, y, f)
    say(
        f"S1 monotonicity: rows with a violation {STATS['viol']}/{STATS['rows']}, label changed by the correction {STATS['changed']}"
    )

    say("\n=== 2. error overlap v1 vs m2 (exact-correct, ev_thr each) ===")
    a, b = PR["v1 ev_thr"], PR["m2 ev_thr"]
    ea, eb = a != y, b != y
    say(
        f"errors v1 {ea.sum()} m2 {eb.sum()} both {(ea & eb).sum()} only v1 {(ea & ~eb).sum()} only m2 {(~ea & eb).sum()} "
        f"| corr(signed) {np.corrcoef(a - y, b - y)[0, 1]:.2f} agree {(a == b).mean():.2f} "
        f"| 3<->4 errors v1 {int((((y == 3) & (a == 4)) | ((y == 4) & (a == 3))).sum())} m2 {int((((y == 3) & (b == 4)) | ((y == 4) & (b == 3))).sum())}"
    )

    say("\n=== 3. confident mistakes (v1) and where S1 changes S0 ===")
    maxp = D1.max(1)
    hi = maxp > 0.99
    am = D1.argmax(1) + 1
    say(
        f"v1 maxp>0.99: {hi.sum()} rows, argmax accuracy {(am[hi] == y[hi]).mean():.2f}, 3<->4 mistakes {int((hi & (((y == 3) & (am == 4)) | ((y == 4) & (am == 3)))).sum())} "
        f"| maxp<=0.99: accuracy {(am[~hi] == y[~hi]).mean():.2f}"
    )
    ch = s1 != base
    gain = np.abs(base - y) - np.abs(s1 - y)
    say(
        f"S1 changes {ch.sum()} labels vs S0: fixed {int((gain > 0).sum())}, broke {int((gain < 0).sum())}; "
        f"of the changes {int((ch & hi).sum())} on v1-confident rows (net {int(gain[ch & hi].sum()):+d}), "
        f"{int((ch & ~hi).sum())} on the rest (net {int(gain[ch & ~hi].sum()):+d})"
    )

    say("\n=== 4. group influence of S1 - S0 ===")
    d = np.abs(s1 - y) - np.abs(base - y)
    ug, cnt = np.unique(g, return_counts=True)
    per = np.array([d[g == u].sum() for u in ug])
    loo = (d.sum() - per) / (n - cnt)
    big = ug[np.argmax(cnt)]
    top3 = ug[np.argsort(per)[:3]]
    m3 = ~np.isin(g, top3)
    say(
        f"delta {d.mean():+.3f} | without largest group ({big}, n={cnt.max()}) {(d.sum() - per[np.argmax(cnt)]) / (n - cnt.max()):+.3f} "
        f"| LOGO min/max {loo.min():+.3f}/{loo.max():+.3f} | groups better/worse/same {(per < 0).sum()}/{(per > 0).sum()}/{(per == 0).sum()} "
        f"| without the 3 most helpful groups {d[m3].mean():+.3f}"
    )

    say(f"\n=== 5. split sensitivity: {args.splits} random grouped 5-fold partitions ===")
    rng = np.random.default_rng(0)
    R = {"S1-S0": [], "dup-S0": [], "S1-dup": [], "S0": []}
    for _ in range(args.splits):
        fr = group_partition(g, rng)
        p0 = cv(SYS["S0 stack(v1)"], None, y, fr)
        p1 = cv(SYS["S1 stack(v1+m2)"], None, y, fr)
        pd = cv(SYS["dup stack(v1+v1)"], None, y, fr)
        R["S0"].append(mae(p0, y))
        R["S1-S0"].append(mae(p1, y) - mae(p0, y))
        R["dup-S0"].append(mae(pd, y) - mae(p0, y))
        R["S1-dup"].append(mae(p1, y) - mae(pd, y))
    for k, v in R.items():
        v = np.array(v)
        say(
            f"{k:7s} mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.percentile(v, 50):+.3f}/{np.percentile(v, 95):+.3f}"
            + (f" | share < 0: {(v < 0).mean():.2f}" if k != "S0" else "")
        )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(OUT), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
