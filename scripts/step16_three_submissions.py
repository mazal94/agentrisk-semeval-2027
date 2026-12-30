# ruff: noqa: B023, E402, E501, E701, E702, E731, E741
"""Which three systems to submit if the best of three counts. Saved predictions only."""

import itertools
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sys.path[:0] = ["scripts", "src"]
from step5d_decoder_audit import group_partition
from step6_model2_compare import feats

from agentrisk.cli import _load, select
from agentrisk.data.folds import load_folds
from agentrisk.judges.base import read_predictions

D_ = Path("/content/drive/MyDrive/agentrisk/results/judges")
N = dict(Q="qwen38_27b_awq_v1", M="gemma4_31b_qat_v1", G="gemini38_flash_colab_v1")
allx = _load(None, True)
tr, dv = select(allx, "train"), select(allx, "dev", allow_lockbox=True)


def D(n, sp, xs):
    P = read_predictions(D_ / f"{n}_{sp}.jsonl")
    a = np.array([P[e.example_id].dist for e in xs])
    return a / a.sum(1, keepdims=True)


T = {k: D(n, "train", tr) for k, n in N.items()}
V = {k: D(n, "dev", dv) for k, n in N.items()}
y, yd = (np.array([e.risk_severity for e in x]) for x in (tr, dv))
g, gd = (np.array([e.scenario_group or e.example_id for e in x]) for x in (tr, dv))


def q(F, y, Fe):
    out = []
    for c in range(1, 5):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(F, y > c)
        out.append(m.predict_proba(Fe)[:, 1])
    return np.minimum.accumulate(np.array(out).T, axis=1)


SETS = ["QM", "QMG", "G", "QG", "MG", "Q", "M"]


def labels(Q):
    L = lambda a: 1 + (a > 0.5).sum(1)
    r = dict(
        S1=L(Q["QM"]),
        S2=L(Q["QMG"]),
        G=L(Q["G"]),
        QG=L(Q["QG"]),
        MG=L(Q["MG"]),
        AVG=L((Q["QM"] + Q["QMG"]) / 2),
        VOTE=None,
    )
    r["AVG3"] = L((Q["Q"] + Q["M"] + Q["G"]) / 3)
    r["VOTE"] = np.median([r["S1"], r["S2"], r["G"]], axis=0).astype(int)
    for nm, t in (("S2_34low", 0.35), ("S2_34high", 0.65)):
        r[nm] = 1 + np.minimum.accumulate(Q["QMG"] > np.array([0.5, 0.5, t, 0.5]), axis=1).sum(1)
    return r


def cv(f):
    Q = {s: np.zeros((len(y), 4)) for s in SETS}
    for k in np.unique(f):
        a, b = f != k, f == k
        for s in SETS:
            F = feats(*[T[j] for j in s])
            Q[s][b] = q(F[a], y[a], F[b])
    return labels(Q)


folds = load_folds(Path("data/folds.json"))
rng = np.random.default_rng(16)
parts = [np.array([folds[e.example_id] for e in tr])] + [group_partition(g, rng) for _ in range(8)]
P = [cv(f) for f in parts]
K = list(P[0])
E = np.array([[np.abs(p[k] - y) for k in K] for p in P])  # parts x K x n
print("CV MAE   locked / mean of 9 partitions")
for i, k in enumerate(K):
    print(
        f"  {k:9s} {E[0, i].mean():.3f}  {E[:, i].mean():.3f}   labels differing from S2 (locked) {(P[0][k] != P[0]['S2']).sum()}"
    )


def overlap(e, a, b, i, j):
    print(
        f"  {a} vs {b}: wrong {int((e[i] > 0).sum())}/{int((e[j] > 0).sum())}, both {int(((e[i] > 0) & (e[j] > 0)).sum())}, only {a} {int(((e[i] > 0) & (e[j] == 0)).sum())}, only {b} {int(((e[j] > 0) & (e[i] == 0)).sum())}, corr {np.corrcoef(e[i], e[j])[0, 1]:.2f}, row oracle MAE {np.minimum(e[i], e[j]).mean():.3f}"
    )


ix = {k: i for i, k in enumerate(K)}
prs = [("S1", "S2"), ("S1", "G"), ("S2", "G"), ("S2", "AVG"), ("S1", "AVG")]
print("OVERLAP CV (locked)")
[overlap(E[0], a, b, ix[a], ix[b]) for a, b in prs]
Qd = {s: q(feats(*[T[j] for j in s]), y, feats(*[V[j] for j in s])) for s in SETS}
Ld = labels(Qd)
Kd = ["S1", "S2", "G", "AVG"]
ed = np.array([np.abs(Ld[k] - yd) for k in Kd])
jx = {k: i for i, k in enumerate(Kd)}
print("DEV", {k: (int(ed[jx[k]].sum()), round(float(ed[jx[k]].mean()), 4)) for k in Kd})
print("OVERLAP DEV")
[overlap(ed, a, b, jx[a], jx[b]) for a, b in prs]
print(
    "three S1,S2,G all wrong: CV",
    int((E[0][[0, 1, 2]] > 0).all(0).sum()),
    "DEV",
    int((ed[:3] > 0).all(0).sum()),
)
ug, inv = np.unique(g, return_inverse=True)
cnt = np.bincount(inv)
nG = len(ug)
S = np.array(
    [[np.bincount(inv, E[p, i], nG) for i in range(len(K))] for p in range(len(P))]
)  # parts,K,G


def sim(n, B=6000):
    r = np.random.default_rng(1)
    m = int(round(n / cnt.mean()))
    out = np.zeros((B, len(K)))
    for b in range(B):
        w = (
            np.bincount(r.integers(0, nG, nG), minlength=nG) / nG
        )  # uncertainty about the population
        t = r.multinomial(m, w)
        out[b] = S[r.integers(len(P))] @ t / (cnt @ t)
    return out


for n in (300, 1000):
    M = sim(n)
    base = M[:, ix["S2"]]
    row = lambda c: (M[:, [ix[k] for k in c]].min(1), c)
    print(f"TEST n~{n}: E[MAE S2 alone] {base.mean():.4f}")
    show = [
        ("S2",),
        ("S2", "S1"),
        ("S2", "G"),
        ("S2", "S1", "AVG"),
        ("S2", "S1", "G"),
        ("S2", "S1", "VOTE"),
    ]
    for c in show:
        m, _ = row(c)
        print(
            f"  {'+'.join(c):22s} E[best] {m.mean():.4f} gain {base.mean() - m.mean():.4f}  P(S2 is best) {(M[:, ix['S2']] <= m + 1e-12).mean():.2f}"
        )
    allc = sorted((row(c)[0].mean(), c) for c in itertools.combinations(K, 3))
    print("  top triples", [(round(a, 4), "+".join(c)) for a, c in allc[:8]])
    print(
        "  P(S1<S2)",
        round((M[:, ix["S1"]] < base).mean(), 2),
        "P(G<S2)",
        round((M[:, ix["G"]] < base).mean(), 2),
        "P(AVG<S2)",
        round((M[:, ix["AVG"]] < base).mean(), 2),
    )
print("S16_DONE")
