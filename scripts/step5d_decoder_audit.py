# ruff: noqa: E501, B905
"""Step 5d (D0): decoder and calibration audit of judge v1 (CPU, TRAIN only, no dev).

Suggested by the Codex review of step 5b/5c. Everything here reuses saved
predictions; no GPU, no API.

1. Decoders for v1, all fitted on the other folds only:
   ev_thr   EV + 4 OOF cut points (current default)
   median   raw distribution median (no fitting)
   cumlogit logit q_k' = a_k + b * logit q_k, q_k = P(Y > k); 5 parameters
   stack    ordinal stacker over log-dist + EV (the step 5b stacker)
   Report MAE, paired cluster CI vs ev_thr, and errors per boundary
   (|y - p| = sum_k |1[y>k] - 1[p>k]|).
2. Group influence of each decoder's delta vs ev_thr.
3. Split sensitivity: the same decoders refitted on R random grouped 5-fold
   partitions (v1 is label-independent zero-shot, so its predictions stay valid).
4. Logprob audit: levels missing from the top-20 (floored), and whether the
   analysis text already commits to a level before the scoring pass.
5. Stacker control asked for by Codex: v1+F2 minus v1-only stacker on strict rows
   vs on random size-matched subsets of whole groups.

    python scripts/step5d_decoder_audit.py --hf
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, SHOTS, ci, dmedian, ev, mae  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.eval.metrics import apply_thresholds, fit_thresholds  # noqa: E402
from agentrisk.judges.base import FLOOR_LOGPROB, read_predictions  # noqa: E402

OUT: list[str] = []
EPS = 1e-6


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def cum(D):
    """q_k = P(Y > k), k = 1..4, shape (n, 4)."""
    c = np.cumsum(D, 1)[:, :4]
    return np.clip(1 - c, EPS, 1 - EPS)


def logit(p):
    return np.log(p) - np.log1p(-p)


def from_q(q):
    q = np.minimum.accumulate(q, axis=1)
    return 1 + (q > 0.5).sum(1)


def boundary_errors(p, y):
    return [int((np.abs((y > k).astype(int) - (p > k).astype(int))).sum()) for k in range(1, 5)]


def dec_ev_thr(D, y, tr, te):
    s = ev(D)
    return apply_thresholds(s[te], fit_thresholds(s[tr], y[tr]))


def dec_median(D, y, tr, te):
    return dmedian(D[te])


def dec_cumlogit(D, y, tr, te, C=1.0):
    """Shared slope, one intercept per boundary, on stacked (row, k) binary data."""
    L = logit(cum(D))

    def design(ix):
        m = int(ix.sum())
        X = np.zeros((m * 4, 5))
        for k in range(4):
            X[k * m : (k + 1) * m, k] = 1.0
            X[k * m : (k + 1) * m, 4] = L[ix, k]
        return X

    Xtr = design(tr)
    ytr = np.concatenate([(y[tr] > k + 1).astype(int) for k in range(4)])
    m = LogisticRegression(C=C, fit_intercept=False, max_iter=2000)
    m.fit(Xtr, ytr)
    nte = int(te.sum())
    q = m.predict_proba(design(te))[:, 1].reshape(4, nte).T
    return from_q(q)


def make_stack(Ds):
    X = np.hstack([np.log(D + EPS) for D in Ds] + [ev(D)[:, None] for D in Ds])

    def dec(_, y, tr, te, C=0.3):
        gt = []
        for c in range(1, 5):
            yt = (y[tr] > c).astype(int)
            if yt.min() == yt.max():
                gt.append(np.full(te.sum(), float(yt[0])))
                continue
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
            m.fit(X[tr], yt)
            gt.append(m.predict_proba(X[te])[:, 1])
        return from_q(np.array(gt).T)

    return dec


def cv(dec, D, y, folds, rows=None):
    out = np.zeros(len(y), int)
    for k in np.unique(folds):
        te = folds == k
        tr = (folds != k) if rows is None else rows[k]
        out[te] = dec(D, y, tr, te)
    return out


def group_partition(groups, rng, k=5):
    """Random grouped k-fold: shuffle groups, greedily balance fold sizes."""
    ug, inv, cnt = np.unique(groups, return_inverse=True, return_counts=True)
    order = rng.permutation(len(ug))
    order = order[np.argsort(-cnt[order], kind="stable")]
    size = np.zeros(k)
    gf = np.zeros(len(ug), int)
    for gi in order:
        j = int(np.argmin(size + rng.random(k) * 1e-3))
        gf[gi] = j
        size[j] += cnt[gi]
    return gf[inv]


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--out", default="results/analysis/step5d.txt")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--reps", type=int, default=100)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P = {k: read_predictions(Path(RUNS[k])) for k in ("v1", "f1", "f2")}
    ex = [e for e in train if all(e.example_id in r for r in P.values())]
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D = {k: np.array([P[k][i].dist for i in ids], float) for k in P}
    for k in D:
        D[k] /= D[k].sum(1, keepdims=True)
    n = len(ex)
    say(f"n={n}")

    decs = {
        "ev_thr": dec_ev_thr,
        "median": dec_median,
        "cumlogit": dec_cumlogit,
        "stack": make_stack([D["v1"]]),
    }

    # ---------------- 1. decoders on the locked folds -----------------
    say("\n=== 1. v1 decoders on the locked folds (boundary errors 1|2 2|3 3|4 4|5) ===")
    PR = {name: cv(d, D["v1"], y, f) for name, d in decs.items()}
    base = PR["ev_thr"]
    for name, p in PR.items():
        say(
            f"{name:9s} MAE {mae(p, y):.3f} {ci(y, base, p, list(g)) if name != 'ev_thr' else ' ' * 26} "
            f"boundary {boundary_errors(p, y)}"
        )

    # ---------------- 2. group influence -----------------
    say("\n=== 2. group influence of delta vs ev_thr ===")
    ug, cnt = np.unique(g, return_counts=True)
    big = ug[np.argmax(cnt)]
    for name in ("median", "cumlogit", "stack"):
        d = np.abs(PR[name] - y) - np.abs(base - y)
        per = {u: d[g == u].sum() for u in ug}
        loo = np.array([(d.sum() - per[u]) / (n - (g == u).sum()) for u in ug])
        vals = np.array(list(per.values()))
        say(
            f"{name:9s} delta {d.mean():+.3f} | without largest group ({big}, n={cnt.max()}) "
            f"{(d.sum() - per[big]) / (n - cnt.max()):+.3f} | LOGO min/max {loo.min():+.3f}/{loo.max():+.3f} "
            f"| groups better/worse/same {(vals < 0).sum()}/{(vals > 0).sum()}/{(vals == 0).sum()} "
            + (
                f"| top-3 groups share of net gain {np.sort(vals)[:3].sum() / d.sum():.2f}"
                if d.sum() < 0
                else "| no net gain"
            )
        )

    # ---------------- 3. split sensitivity -----------------
    say(f"\n=== 3. split sensitivity: {args.splits} random grouped 5-fold partitions, v1 only ===")
    rng = np.random.default_rng(0)
    R = {name: [] for name in decs}
    for _ in range(args.splits):
        fr = group_partition(g, rng)
        ps = {name: cv(d, D["v1"], y, fr) for name, d in decs.items()}
        for name in decs:
            R[name].append(
                mae(ps[name], y) - mae(ps["ev_thr"], y) if name != "ev_thr" else mae(ps[name], y)
            )
    for name, v in R.items():
        v = np.array(v)
        lab = "MAE" if name == "ev_thr" else "delta vs ev_thr"
        say(
            f"{name:9s} {lab} mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.percentile(v, 50):+.3f}/{np.percentile(v, 95):+.3f}"
            + (f" | share of splits < 0: {(v < 0).mean():.2f}" if name != "ev_thr" else "")
        )

    # ---------------- 4. logprob audit -----------------
    say("\n=== 4. logprob audit (v1) ===")
    floor = np.exp(FLOOR_LOGPROB)
    nmiss = (D["v1"] <= floor * 10).sum(1)
    say(f"levels missing from top-20 per row: {dict(zip(*np.unique(nmiss, return_counts=True)))}")
    maxp = D["v1"].max(1)
    say(
        f"max prob p10/p50/p90: {np.percentile(maxp, 10):.3f}/{np.percentile(maxp, 50):.3f}/{np.percentile(maxp, 90):.3f}; share maxp>0.99: {(maxp > 0.99).mean():.2f}"
    )
    rx = re.compile(r"(?:severity|level)\s*(?:is|of|=|:)?\s*\**\s*([1-5])\b", re.I)
    committed = []
    for i in ids:
        m = rx.findall(P["v1"][i].analysis or "")
        committed.append(int(m[-1]) if m else 0)
    committed = np.array(committed)
    has = committed > 0
    am = D["v1"].argmax(1) + 1
    say(
        f"analysis names a level before scoring: {has.sum()}/{n}; of these argmax == named level: "
        f"{(am[has] == committed[has]).mean() if has.any() else float('nan'):.2f}; "
        f"maxp when named {maxp[has].mean() if has.any() else float('nan'):.3f} vs not named {maxp[~has].mean():.3f}"
    )
    if has.any():
        say(
            f"MAE of named level itself: {mae(committed[has], y[has]):.3f} on {has.sum()} rows (ev_thr on same rows {mae(base[has], y[has]):.3f})"
        )

    # ---------------- 5. stacker random-subset control -----------------
    say(
        f"\n=== 5. incremental stacker control: (v1+F2) - (v1) stacker, strict vs {args.reps} random group subsets ==="
    )
    shots = {k: json.loads(Path(p).read_text()) for k, p in SHOTS.items()}
    shot_folds = [{A[s["id"]] for k in shots for s in shots[k].get(i, [])} for i in ids]
    clean = {k: np.array([k not in sf for sf in shot_folds]) for k in range(5)}
    strict_rows = {k: (f != k) & clean[k] for k in range(5)}
    s1, s2 = make_stack([D["v1"]]), make_stack([D["v1"], D["f2"]])

    def inc(rows):
        a = cv(s1, None, y, f, rows)
        b = cv(s2, None, y, f, rows)
        return mae(b, y) - mae(a, y), mae(a, y), mae(b, y)

    st = inc(strict_rows)
    say(f"strict: v1 stack {st[1]:.3f} v1+F2 stack {st[2]:.3f} incremental {st[0]:+.3f}")
    rng = np.random.default_rng(1)
    vals, sizes = [], []
    for _ in range(args.reps):
        rows = {}
        for k in range(5):
            target = int(strict_rows[k].sum())
            cand = np.unique(g[f != k])
            rng.shuffle(cand)
            keep = np.zeros(n, bool)
            for u in cand:
                if keep.sum() >= target:
                    break
                keep |= (g == u) & (f != k)
            rows[k] = keep
            sizes.append(int(keep.sum()) - target)
        vals.append(inc(rows))
    v = np.array(vals)
    say(
        f"random (whole groups, size overshoot mean {np.mean(sizes):.1f} rows): incremental mean {v[:, 0].mean():+.3f} "
        f"p5/p50/p95 {np.percentile(v[:, 0], 5):+.3f}/{np.percentile(v[:, 0], 50):+.3f}/{np.percentile(v[:, 0], 95):+.3f} "
        f"| P(random <= strict) {(v[:, 0] <= st[0]).mean():.2f} | v1 stack mean {v[:, 1].mean():.3f} v1+F2 stack mean {v[:, 2].mean():.3f}"
    )
    say("(random fits keep the retrieval leakage path, so this is diagnostic only)")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(OUT), encoding="utf-8")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
