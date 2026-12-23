# ruff: noqa: E501
"""Step 9 (experiment C): does a predicted harm DOMAIN help the S1 stacker at 3|4? CPU, TRAIN only.

Idea (3|4 error analysis, folds 0-2): gold 4 vs 3 tracks the harm domain / data class
(health, physical security, infrastructure vs financial, contact PII, business), and
the 2026-12-20 upper bound showed gold risk_domains help (-0.058) while tags parsed
from judge free text did not. Here a supervised classifier predicts risk_domains
from cached Qwen3-Embedding-0.6B vectors (views full + focus); gold tags are used
only as TRAINING targets, never as inputs.

Leakage control (nested): for each outer fold, domain probabilities for the outer
TRAINING rows are inner out-of-fold (grouped inner folds), and the outer TEST rows
get a domain model fit on all outer training rows. Domain labels with fewer than
MIN_POS positives in a training set are dropped there.

Systems (frozen stacker: 4 L2 LRs, C=0.3, standardized, cumulative-min monotone):
- S1     = stack(v1 + gemma)
- S1d    = stack(v1 + gemma + P(domains))
- S1e    = stack(v1 + gemma + P(Y>c), c=1..4, from the same embeddings)  (direct severity probe)
- permutation control: domain TARGET vectors permuted across rows, nested features
  regenerated, repeated --perms times; S1d must beat the 95th percentile of those gains.
Decision rule (Codex 05, fixed before running), gain = MAE(S1) - MAE(S1d):
  >=0.015 adopt if partition mean >=0.010 and >=24/30 partitions improve;
  0.008-0.015 adopt if partition mean >=0.008, >=24/30 improve and gain survives
  dropping the 3 most helpful groups; 0.003-0.008 exploratory only; <0.003 reject.
  Also required for adoption: gain > permutation-control p95.
Locked folds with paired cluster bootstrap, 30 random grouped partitions, group
influence; plus OOF AUROC of each domain classifier as a sanity check.

    python scripts/step9_domain_features.py --hf --m2 results/judges/gemma4_31b_qat_v1_train.jsonl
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
from step5_ensemble_analysis import RUNS, ci, macro, mae  # noqa: E402
from step5d_decoder_audit import boundary_errors, group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.retrieval.embed import cache_path  # noqa: E402

OUT: list[str] = []
EMBED = "Qwen/Qwen3-Embedding-0.6B"
MIN_POS = 5
C_DOM = 1.0  # fixed a priori, not tuned
C_STACK = 0.3  # frozen stacker


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def fit_domains(E, T, tr, te):
    """P(target) for rows te from OvR LRs fit on rows tr; sparse targets -> training prevalence."""
    P = np.zeros((te.sum(), T.shape[1]))
    for j in range(T.shape[1]):
        yt = T[tr, j]
        if yt.sum() < MIN_POS or yt.sum() > len(yt) - MIN_POS:
            P[:, j] = yt.mean()  # pre-specified constant fallback
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C_DOM, max_iter=3000))
        m.fit(E[tr], yt)
        P[:, j] = m.predict_proba(E[te])[:, 1]
    return P


def domain_feats(E, T, groups, tr, te, rng):
    """Nested: inner-OOF probabilities for tr rows, outer-fit probabilities for te rows."""
    Ptr = np.zeros((tr.sum(), T.shape[1]))
    tri = np.flatnonzero(tr)
    inner = group_partition(groups[tri], rng, k=4)
    for k in range(4):
        itr = np.zeros(len(T), bool)
        ite = np.zeros(len(T), bool)
        itr[tri[inner != k]] = True
        ite[tri[inner == k]] = True
        Ptr[inner == k] = fit_domains(E, T, itr, ite)
    return Ptr, fit_domains(E, T, tr, te)


def stack_fit_predict(Xtr, ytr, Xte):
    gt = []
    for c in range(1, 5):
        yt = (ytr > c).astype(int)
        if yt.min() == yt.max():
            gt.append(np.full(len(Xte), float(yt[0])))
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C_STACK, max_iter=2000))
        m.fit(Xtr, yt)
        gt.append(m.predict_proba(Xte)[:, 1])
    q = np.minimum.accumulate(np.array(gt).T, axis=1)
    return 1 + (q > 0.5).sum(1)


def run_cv(F, E, T, Tsev, y, groups, folds, seed=0, collect=None, systems=("S1", "S1d", "S1e")):
    """Predictions under one fold assignment. Nested aux features are regenerated per fold.

    S1d adds P(domains); S1e adds four P(Y>c) from the same embeddings (direct severity
    probe, Codex 05). T may be a row-permuted target matrix for the permutation control.
    """
    rng = np.random.default_rng(seed)
    out = {k: np.zeros(len(y), int) for k in systems}
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        if "S1" in out:
            out["S1"][te] = stack_fit_predict(F[tr], y[tr], F[te])
        for name, targets in (("S1d", T), ("S1e", Tsev)):
            if name not in out:
                continue
            Ptr, Pte = domain_feats(E, targets, groups, tr, te, rng)
            if collect is not None and name == "S1d":
                collect[te] = Pte
            Ltr, Lte = np.log(Ptr + 1e-4), np.log(Pte + 1e-4)
            out[name][te] = stack_fit_predict(
                np.hstack([F[tr], Ltr]), y[tr], np.hstack([F[te], Lte])
            )
    return out


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", default="results/analysis/step9_domains.txt")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--perms", type=int, default=20)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(args.m2))
    vecs = {}
    for view in ("full", "focus"):
        z = np.load(cache_path(Path("results/embeddings"), EMBED, view), allow_pickle=False)
        vecs[view] = dict(zip(z["ids"], z["vec"], strict=True))
    ex = [
        e
        for e in train
        if e.example_id in P1
        and e.example_id in P2
        and all(e.example_id in v for v in vecs.values())
    ]
    ids = [e.example_id for e in ex]
    say(f"rows {len(ex)} of {len(train)}")
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D1 = np.array([P1[i].dist for i in ids], float)
    D2 = np.array([P2[i].dist for i in ids], float)
    D1 /= D1.sum(1, keepdims=True)
    D2 /= D2.sum(1, keepdims=True)
    F = feats(D1, D2)
    views = [np.array([vecs[v][i] for i in ids], float) for v in ("full", "focus")]
    E = np.hstack([V / np.linalg.norm(V, axis=1, keepdims=True) for V in views])
    Tsev = np.stack([(y > c).astype(int) for c in range(1, 5)], 1)
    labels = sorted({d for e in ex for d in e.risk_domains})
    T = np.array([[int(d in e.risk_domains) for d in labels] for e in ex])
    say(
        f"domain labels {len(labels)}: "
        + ", ".join(f"{d} ({int(T[:, j].sum())})" for j, d in enumerate(labels))
    )

    say("\n=== 1. locked folds (boundary errors 1|2 2|3 3|4 4|5) ===")
    Poof = np.zeros(T.shape)
    pred = run_cv(F, E, T, Tsev, y, g, f, collect=Poof)
    for n, p in pred.items():
        d = ci(y, pred["S1"], p, list(g)) if n != "S1" else " " * 26
        say(
            f"{n:5s} MAE {mae(p, y):.3f} {d} macro {macro(p, y):.3f} boundary {boundary_errors(p, y)}"
        )
    say(f"S1d vs S1e: {ci(y, pred['S1e'], pred['S1d'], list(g))}")
    prng = np.random.default_rng(7)
    perm_gain = []
    for r in range(args.perms):
        Tp = T[prng.permutation(len(T))]  # whole multilabel vectors move together
        pp = run_cv(F, E, Tp, Tsev, y, g, f, seed=500 + r, systems=("S1d",))["S1d"]
        perm_gain.append(mae(pred["S1"], y) - mae(pp, y))
    pg = np.array(perm_gain)
    gain = mae(pred["S1"], y) - mae(pred["S1d"], y)
    say(
        f"permutation control ({args.perms} target permutations): gain mean {pg.mean():+.3f} "
        f"p95 {np.percentile(pg, 95):+.3f} | real S1d gain {gain:+.3f} | exceeds p95: {gain > np.percentile(pg, 95)}"
    )
    m34 = np.isin(y, [3, 4])
    for n in ("S1", "S1d", "S1e"):
        say(f"{n} on gold 3|4 rows: MAE {mae(pred[n][m34], y[m34]):.3f} (n={m34.sum()})")

    say("\n=== 2. OOF AUROC of the domain classifiers (outer-fit probabilities) ===")
    for j, d in enumerate(labels):
        if 0 < T[:, j].sum() < len(T):
            say(
                f"{d:40s} n+={int(T[:, j].sum()):3d}  AUROC {roc_auc_score(T[:, j], Poof[:, j]):.3f}"
            )

    say("\n=== 3. group influence of S1d - S1 ===")
    err = np.abs(pred["S1d"] - y) - np.abs(pred["S1"] - y)
    ug = np.unique(g)
    gs = np.array([err[g == u].sum() for u in ug])
    big = ug[np.argmax([np.sum(g == u) for u in ug])]
    top3 = ug[np.argsort(gs)[:3]]
    keep = ~np.isin(g, top3)
    say(
        f"delta {err.mean():+.3f} | without largest group ({big}) {err[g != big].mean():+.3f} | "
        f"groups better/worse {int((gs < 0).sum())}/{int((gs > 0).sum())} | without 3 most helpful groups {err[keep].mean():+.3f}"
    )

    say(f"\n=== 4. {args.splits} random grouped 5-fold partitions ===")
    rng = np.random.default_rng(1)
    dd = {"S1d-S1": [], "S1e-S1": [], "S1d-S1e": []}
    for s in range(args.splits):
        fr = group_partition(g, rng)
        p = run_cv(F, E, T, Tsev, y, g, fr, seed=100 + s)
        a, b, c = mae(p["S1"], y), mae(p["S1d"], y), mae(p["S1e"], y)
        dd["S1d-S1"].append(b - a)
        dd["S1e-S1"].append(c - a)
        dd["S1d-S1e"].append(b - c)
    for k, v in dd.items():
        v = np.array(v)
        say(
            f"{k:9s} mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/"
            f"{np.percentile(v, 95):+.3f} | share < 0: {(v < 0).mean():.2f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
