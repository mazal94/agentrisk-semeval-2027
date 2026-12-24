# ruff: noqa: E501
"""Step 9b: audit of experiment C's instability (Codex 06). CPU, TRAIN only. Diagnostic, not for deployment.

1. Locked folds: per outer fold, S1 vs S1d MAE and the ranges of the added log-domain
   features on outer-train (inner-OOF) vs outer-test rows, columns on the constant
   fallback, stacker coefficient norms and iterations.
2. Domain AUROC restricted to gold 3/4 rows, with prevalence.
3. Generic-capacity control: S1 + 11 independent N(0,1) features, locked folds and
   30 partitions x 3 seeds.
4. S1d per partition (same partitions as step9, rng seed 1), printed as it goes, with
   per-fold deltas for the 3 worst partitions.

    python scripts/step9b_audit_C.py --hf --m2 results/judges/gemma4_31b_qat_v1_train.jsonl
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
from step5_ensemble_analysis import RUNS, mae  # noqa: E402
from step5d_decoder_audit import group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step9_domain_features import EMBED, domain_feats, stack_fit_predict  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.retrieval.embed import cache_path  # noqa: E402

OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def stack_diag(Xtr, ytr):
    norms, iters = [], []
    for c in range(1, 5):
        yt = (ytr > c).astype(int)
        if yt.min() == yt.max():
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        m.fit(Xtr, yt)
        lr = m[-1]
        norms.append(float(np.linalg.norm(lr.coef_)))
        iters.append(int(lr.n_iter_[0]))
    return norms, iters


def s1d_by_fold(F, E, T, y, g, folds, rng, verbose=False):
    pS1, pD = np.zeros(len(y), int), np.zeros(len(y), int)
    per = []
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        Ptr, Pte = domain_feats(E, T, g, tr, te, rng)
        Ltr, Lte = np.log(Ptr + 1e-4), np.log(Pte + 1e-4)
        pS1[te] = stack_fit_predict(F[tr], y[tr], F[te])
        Xtr, Xte = np.hstack([F[tr], Ltr]), np.hstack([F[te], Lte])
        pD[te] = stack_fit_predict(Xtr, y[tr], Xte)
        d = np.abs(pD[te] - y[te]).sum() - np.abs(pS1[te] - y[te]).sum()
        per.append(int(d))
        if verbose:
            const = int((Ptr.std(0) < 1e-9).sum())
            n0, it0 = stack_diag(F[tr], y[tr])
            n1, it1 = stack_diag(Xtr, y[tr])
            say(f"fold {k}: n_te={te.sum()} extra abs errors S1d-S1 {d:+d} | constant cols {const}")
            say(
                f"   log-dom train min/med/max {Ltr.min():.2f}/{np.median(Ltr):.2f}/{Ltr.max():.2f} | test {Lte.min():.2f}/{np.median(Lte):.2f}/{Lte.max():.2f}"
            )
            gap = np.abs(Ltr.mean(0) - Lte.mean(0)) / (Ltr.std(0) + 1e-6)
            say(
                f"   largest train-vs-test mean shift (in train SDs) per column: {np.round(np.sort(gap)[::-1][:4], 2).tolist()}"
            )
            say(
                f"   coef norms S1 {np.round(n0, 1).tolist()} -> S1d {np.round(n1, 1).tolist()} | iters S1d {it1}"
            )
    return pS1, pD, per


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m2", required=True)
    ap.add_argument("--out", default="results/analysis/step9b_audit.txt")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--d-splits", type=int, default=30)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(args.m2))
    vecs = {}
    for view in ("full", "focus"):
        z = np.load(cache_path(Path("results/embeddings"), EMBED, view), allow_pickle=False)
        vecs[view] = dict(zip(z["ids"], z["vec"], strict=True))
    ex = [e for e in train if e.example_id in P1 and e.example_id in P2]
    ids = [e.example_id for e in ex]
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
    labels = sorted({d for e in ex for d in e.risk_domains})
    T = np.array([[int(d in e.risk_domains) for d in labels] for e in ex])

    say("=== 1. locked folds: where S1d breaks ===")
    pS1, pD, _ = s1d_by_fold(F, E, T, y, g, f, np.random.default_rng(0), verbose=True)
    say(f"MAE S1 {mae(pS1, y):.3f} S1d {mae(pD, y):.3f}")

    say("\n=== 2. domain AUROC on gold 3/4 rows only (locked-fold outer predictions) ===")
    m34 = np.isin(y, [3, 4])
    Poof = np.zeros(T.shape)
    rng = np.random.default_rng(0)
    for k in np.unique(f):
        te, tr = f == k, f != k
        _, Poof[te] = domain_feats(E, T, g, tr, te, rng)
    for j, d in enumerate(labels):
        t = T[m34, j]
        if 0 < t.sum() < len(t):
            say(
                f"{d:40s} prev in 3/4 {t.mean():.2f} (n+={int(t.sum())})  AUROC {roc_auc_score(t, Poof[m34, j]):.3f}  | P(gold 4 | domain) {np.mean(y[m34][t == 1] == 4):.2f}"
            )

    say("\n=== 3. generic capacity: S1 + 11 independent N(0,1) features ===")
    nrng = np.random.default_rng(11)
    for s in range(3):
        Z = nrng.normal(size=(len(y), T.shape[1]))
        p = np.zeros(len(y), int)
        for k in np.unique(f):
            te, tr = f == k, f != k
            p[te] = stack_fit_predict(np.hstack([F[tr], Z[tr]]), y[tr], np.hstack([F[te], Z[te]]))
        say(f"seed {s}: locked folds noise-S1 {mae(p, y) - mae(pS1, y):+.3f}")
    prng = np.random.default_rng(1)
    deltas = []
    for _ in range(args.splits):
        fr = group_partition(g, prng)
        base = np.zeros(len(y), int)
        for k in np.unique(fr):
            te, tr = fr == k, fr != k
            base[te] = stack_fit_predict(F[tr], y[tr], F[te])
        for _s in range(3):
            Z = nrng.normal(size=(len(y), T.shape[1]))
            p = np.zeros(len(y), int)
            for k in np.unique(fr):
                te, tr = fr == k, fr != k
                p[te] = stack_fit_predict(
                    np.hstack([F[tr], Z[tr]]), y[tr], np.hstack([F[te], Z[te]])
                )
            deltas.append(mae(p, y) - mae(base, y))
    v = np.array(deltas)
    say(
        f"noise-S1 over {len(v)} partition x seed runs: mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/{np.percentile(v, 95):+.3f} max {v.max():+.3f}"
    )

    say(f"\n=== 4. S1d per partition (same partitions as step9), {args.d_splits} ===")
    prng = np.random.default_rng(1)
    res = []
    for s in range(args.d_splits):
        fr = group_partition(g, prng)
        b, dpred, per = s1d_by_fold(F, E, T, y, g, fr, np.random.default_rng(100 + s))
        res.append((mae(dpred, y) - mae(b, y), s, per))
        say(f"partition {s:2d}: S1d-S1 {res[-1][0]:+.3f} | per-fold extra abs errors {per}")
    res.sort(reverse=True)
    say("worst 3: " + "; ".join(f"#{s} {d:+.3f} folds {per}" for d, s, per in res[:3]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
