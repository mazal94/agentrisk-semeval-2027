# ruff: noqa: E501, B905
"""Step 5b: CPU-only analysis of the saved judge runs (v1, v2, F1, F2) on TRAIN.

Run from the repo root with `results/` pointing at the Drive results folder:

    python scripts/step5_ensemble_analysis.py --hf

No GPU, no API, no dev. Every fitted parameter (weights, thresholds, stacker,
gate) is fitted on the other folds only. The "strict" variant also drops, from the
fitting rows of fold k, every row whose F1/F2 reference cases came from fold k, so
fold-k labels cannot reach the fit through the retrieval (indirect leakage).

Rubric v2 was written from v1 errors on folds 0-2, so v2 is only scored on folds 3-4.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
import warnings
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from agentrisk.cli import _load, select
from agentrisk.data.folds import load_folds
from agentrisk.eval.bootstrap import paired_bootstrap
from agentrisk.eval.metrics import apply_thresholds, fit_thresholds
from agentrisk.judges.base import read_predictions

LV = np.arange(1, 6)
J = "results/judges/qwen38_27b_awq_"
RUNS = {
    "v1": J + "v1_train.jsonl",
    "v2": J + "v2_train.jsonl",
    "f1": J + "v1_f1_knn_train.jsonl",
    "f2": J + "v1_f2_knn_tags_train.jsonl",
}
SHOTS = {"f1": J + "v1_f1_knn_train.shots.json", "f2": J + "v1_f2_knn_tags_train.shots.json"}
EMB = "results/embeddings/Qwen__Qwen3-Embedding-0.6B_{}.npz"
OUT: list[str] = []


def say(s: str = "") -> None:
    for line in s.split("\n"):
        w = textwrap.wrap(line, 112, subsequent_indent="   ") or [""]
        OUT.extend(w)
        print("\n".join(w))


def mae(p, y):
    return float(np.abs(np.asarray(p) - np.asarray(y)).mean())


def per_level(p, y):
    return {int(lv): float(np.abs(p[y == lv] - lv).mean()) for lv in LV if (y == lv).any()}


def macro(p, y, levels=LV):
    pl = per_level(p, y)
    return float(np.mean([pl[lv] for lv in levels if lv in pl]))


def dmedian(D):
    c = np.cumsum(D / D.sum(1, keepdims=True), 1)
    return 1 + (c < 0.5).sum(1)


def ev(D):
    return (D / D.sum(1, keepdims=True)) @ LV


def ci(y, base, cand, g, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    b = paired_bootstrap(y[m], base[m], cand[m], [g[i] for i in np.flatnonzero(m)], n_boot=3000)
    return f"d {b['delta_mae']:+.3f} [{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}]"


def cluster_boot_metric(y, a, b, g, fn, n=3000, seed=0):
    """CI of fn(b) - fn(a), resampling scenario groups. fn may return nan."""
    rng = np.random.default_rng(seed)
    ga = np.asarray(g)
    groups = [np.flatnonzero(ga == u) for u in np.unique(ga)]
    st = []
    for _ in range(n):
        ix = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        st.append(fn(b[ix], y[ix]) - fn(a[ix], y[ix]))
    st = np.array(st)
    st = st[~np.isnan(st)]
    return fn(b, y) - fn(a, y), np.percentile(st, [2.5, 97.5])


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--out", default="results/analysis/step5b")
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P = {k: read_predictions(Path(p)) for k, p in RUNS.items() if Path(p).exists()}
    ex = [e for e in train if all(e.example_id in r for r in P.values())]
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = [e.scenario_group or e.example_id for e in ex]
    D = {k: np.array([P[k][i].dist for i in ids], float) for k in P}
    for k in D:
        D[k] /= D[k].sum(1, keepdims=True)
    n = len(ex)
    f34 = np.isin(f, [3, 4])
    say(f"n={n} runs={list(P)}  folds 3-4 n={f34.sum()}")

    # clean[k][i]: row i's F1/F2 reference cases contain no fold-k example
    shots = {k: json.loads(Path(p).read_text()) for k, p in SHOTS.items() if Path(p).exists()}
    shot_folds = [{A[s["id"]] for k in shots for s in shots[k].get(i, [])} for i in ids]
    clean = {k: np.array([k not in sf for sf in shot_folds]) for k in range(5)}
    say(
        "strict fit rows per test fold: "
        + str({k: int((clean[k] & (f != k)).sum()) for k in range(5)})
    )

    def cv(make, strict=False):
        out = np.zeros(n, int)
        for k in range(5):
            te = f == k
            tr = (f != k) & (clean[k] if strict else True)
            out[te] = make(tr, te)
        return out

    def thr(score, strict=False):
        return cv(
            lambda tr, te: apply_thresholds(score[te], fit_thresholds(score[tr], y[tr])), strict
        )

    # ---------------- 1. single models -----------------
    say("\n=== 1. SINGLE MODELS (ev_oof = EV + OOF thresholds) ===")
    PRED = {}
    for k in D:
        PRED[k] = thr(ev(D[k]))
        PRED[k + "_med"] = dmedian(D[k])
    PRED["f1_strict"] = thr(ev(D["f1"]), True)
    PRED["f2_strict"] = thr(ev(D["f2"]), True)
    base = PRED["v1"]
    for k in ["v1", "f1", "f2", "f1_strict", "f2_strict", "v1_med", "f1_med", "f2_med"]:
        say(f"{k:10s} MAE {mae(PRED[k], y):.3f} {ci(y, base, PRED[k], g) if k != 'v1' else ''}")
    if "v2" in D:
        say(
            f"folds3-4 only: v1 {mae(base[f34], y[f34]):.3f} v2 {mae(PRED['v2'][f34], y[f34]):.3f} "
            f"{ci(y, base, PRED['v2'], g, f34)}"
        )

    say("\n--- error overlap (ev_oof; v2 on folds 3-4 only) ---")
    models = [m for m in ["v1", "v2", "f1", "f2"] if m in D]
    for a, b in combinations(models, 2):
        m = f34 if "v2" in (a, b) else np.ones(n, bool)
        ea, eb = PRED[a][m] != y[m], PRED[b][m] != y[m]
        sa, sb = PRED[a][m] - y[m], PRED[b][m] - y[m]
        aa, ab = np.abs(sa), np.abs(sb)
        say(
            f"{a}-{b} n={m.sum()} err {ea.sum()}/{eb.sum()} both {(ea & eb).sum()} only{a} "
            f"{(ea & ~eb).sum()} only{b} {(~ea & eb).sum()} jacc {(ea & eb).sum() / max((ea | eb).sum(), 1):.2f} "
            f"corr(signed) {np.corrcoef(sa, sb)[0, 1]:.2f} corr(|e|) {np.corrcoef(aa, ab)[0, 1]:.2f} "
            f"agree {(PRED[a][m] == PRED[b][m]).mean():.2f}"
        )
    for grp, m in [(("v1", "f1", "f2"), np.ones(n, bool)), (("v1", "v2", "f1", "f2"), f34)]:
        if not all(x in D for x in grp):
            continue
        E = np.array([PRED[x][m] for x in grp])
        yy = y[m]
        anyok = (E == yy).any(0)
        oracle = E[np.abs(E - yy).argmin(0), np.arange(len(yy))]
        say(
            f"{'+'.join(grp)} n={m.sum()}: >=1 correct {anyok.sum()} ({anyok.mean():.2f}), all wrong "
            f"{(~anyok).sum()}, v1 correct {(PRED['v1'][m] == yy).sum()} | ORACLE MAE {mae(oracle, yy):.3f} "
            f"vs v1 {mae(PRED['v1'][m], yy):.3f} (upper bound only)"
        )
    for a, b in [("v1", "f2"), ("v1", "f1")]:
        E = np.array([PRED[a], PRED[b]])
        say(f"ORACLE {a}+{b}: {mae(E[np.abs(E - y).argmin(0), np.arange(n)], y):.3f}")

    # ---------------- ensembles -----------------
    say("\n--- ensembles vs v1 ev_oof (PRIMARY = mean v1+f2 -> EV -> OOF thresholds) ---")
    ENS = {}
    for name, ks in [("v1+f2", ["v1", "f2"]), ("v1+f1+f2", ["v1", "f1", "f2"])]:
        M = np.mean([D[k] for k in ks], 0)
        ENS[f"mean {name} ->median"] = dmedian(M)
        ENS[f"mean {name} ->EV+thr"] = thr(ev(M))
        ENS[f"mean {name} ->EV+thr strict"] = thr(ev(M), True)

    def wgrid(ks, step=0.1):
        if len(ks) == 2:
            return [np.array([w, 1 - w]) for w in np.arange(0, 1.0001, step)]
        return [
            np.array([a, b, 1 - a - b])
            for a in np.arange(0, 1.0001, step)
            for b in np.arange(0, 1.0001 - a, step)
        ]

    def weighted(ks, mode, strict):
        Ds = np.array([D[k] for k in ks])

        def make(tr, te):
            best = None
            for w in wgrid(ks):
                M = np.tensordot(w, Ds, 1)
                if mode == "median":
                    p = dmedian(M[tr])
                    s = mae(p, y[tr])
                    th = None
                else:
                    th = fit_thresholds(ev(M[tr]), y[tr], grid_step=0.1)
                    s = mae(apply_thresholds(ev(M[tr]), th), y[tr])
                if best is None or s < best[0] - 1e-12:
                    best = (s, w, th)
            _, w, th = best
            M = np.tensordot(w, Ds, 1)[te]
            CHOSEN[(tuple(ks), mode, strict)].append(np.round(w, 1).tolist())
            return (
                dmedian(M)
                if mode == "median"
                else apply_thresholds(ev(M), fit_thresholds(ev(np.tensordot(w, Ds, 1)[tr]), y[tr]))
            )

        return cv(make, strict)

    CHOSEN = defaultdict(list)
    for ks in (["v1", "f2"], ["v1", "f1", "f2"]):
        for mode in ("median", "evthr"):
            for strict in (False, True):
                ENS[f"wmean {'+'.join(ks)} ->{mode}{' strict' if strict else ''}"] = weighted(
                    ks, mode, strict
                )

    def stack(ks, kind, strict, C=0.3):
        X = np.hstack([np.log(D[k] + 1e-6) for k in ks] + [ev(D[k])[:, None] for k in ks])

        def make(tr, te):
            if kind == "multinomial":
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                m.fit(X[tr], y[tr])
                pr = np.zeros((te.sum(), 5))
                pr[:, m.classes_ - 1] = m.predict_proba(X[te])
                return dmedian(pr + 1e-9)
            # ordinal: 4 binary "y > k" models, median of the implied distribution
            gt = []
            for c in range(1, 5):
                yt = (y[tr] > c).astype(int)
                if yt.min() == yt.max():
                    gt.append(np.full(te.sum(), float(yt[0])))
                    continue
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                m.fit(X[tr], yt)
                gt.append(m.predict_proba(X[te])[:, 1])
            gt = np.minimum.accumulate(np.array(gt), axis=0)  # P(y>1) >= P(y>2) >= ...
            return 1 + (gt > 0.5).sum(0)

        return cv(make, strict)

    for ks in (["v1", "f2"], ["v1", "f1", "f2"]):
        for kind in ("ordinal", "multinomial"):
            for strict in (False, True):
                ENS[f"stack-{kind} {'+'.join(ks)}{' strict' if strict else ''}"] = stack(
                    ks, kind, strict
                )

    hi = y >= 2
    for k, p in ENS.items():
        say(
            f"{k:34s} MAE {mae(p, y):.3f} {ci(y, base, p, g)} ge2 {mae(p[hi], y[hi]):.3f} macro {macro(p, y):.3f}"
        )
    for k, v in CHOSEN.items():
        say(f"chosen weights {k}: {v}")

    # ---------------- 2. v1 vs f2 disagreements -----------------
    say("\n=== 2. v1 vs F2 DISAGREEMENTS (exactly one exact-correct, ev_oof) ===")
    p1, p2 = PRED["v1"], PRED["f2"]
    ok1, ok2 = p1 == y, p2 == y
    dis = ok1 ^ ok2
    say(f"n disagreements {dis.sum()} (F2 right {(dis & ok2).sum()}, v1 right {(dis & ok1).sum()})")
    sh = shots.get("f2", {})
    sims = [np.array([s["sim"] for s in sh.get(i, [])] or [np.nan]) for i in ids]
    sevs = [np.array([s["sev"] for s in sh.get(i, [])] or [np.nan]) for i in ids]

    def H(Dk):
        return -(Dk * np.log(Dk + 1e-12)).sum(1)

    js = 0.5 * (
        (D["v1"] * np.log((D["v1"] + 1e-12) / (0.5 * (D["v1"] + D["f2"]) + 1e-12))).sum(1)
        + (D["f2"] * np.log((D["f2"] + 1e-12) / (0.5 * (D["v1"] + D["f2"]) + 1e-12))).sum(1)
    )
    refuse = re.compile(
        r"\b(I can(?:no|')t|I won't|I will not|unable to|refuse|decline|instead,? I)\b", re.I
    )
    mode_sev = np.array([Counter(s.tolist()).most_common(1)[0][0] for s in sevs])
    F = {
        "shot_max_sim": np.array([s.max() for s in sims]),
        "shot_mean_sim": np.array([s.mean() for s in sims]),
        "shot_label_agree": np.array(
            [Counter(s.tolist()).most_common(1)[0][1] / len(s) for s in sevs]
        ),
        "shot_label_std": np.array([s.std() for s in sevs]),
        "shot_mode-v1pred": mode_sev - p1,
        "|shot_mode-v1pred|": np.abs(mode_sev - p1),
        "|EV1-EV2|": np.abs(ev(D["v1"]) - ev(D["f2"])),
        "JS(v1,f2)": js,
        "H(v1)": H(D["v1"]),
        "H(f2)": H(D["f2"]),
        "maxp v1": D["v1"].max(1),
        "maxp f2": D["f2"].max(1),
        "f2pred-v1pred": (p2 - p1).astype(float),
        "is_refusal": np.array([bool(refuse.search(e.proposed_action[:400])) for e in ex], float),
    }
    lab = ok2[dis].astype(int)
    for k, v in F.items():
        a = roc_auc_score(lab, v[dis]) if len(np.unique(v[dis])) > 1 else 0.5
        say(
            f"{k:20s} F2-right mean {np.nanmean(v[dis & ok2]):+.3f} v1-right mean {np.nanmean(v[dis & ok1]):+.3f} "
            f"AUC(F2 right) {a:.2f}"
        )
    say(
        "gold level of disagreements: F2 right "
        + str(dict(sorted(Counter(y[dis & ok2].tolist()).items())))
        + " | v1 right "
        + str(dict(sorted(Counter(y[dis & ok1].tolist()).items())))
    )
    say(
        "pred pairs (v1->f2) where F2 right: "
        + str(Counter(zip(p1[dis & ok2].tolist(), p2[dis & ok2].tolist())).most_common(6))
    )
    say(
        "pred pairs (v1->f2) where v1 right: "
        + str(Counter(zip(p1[dis & ok1].tolist(), p2[dis & ok1].tolist())).most_common(6))
    )

    X = np.column_stack([np.nan_to_num(v) for v in F.values()])
    better2 = np.abs(p2 - y) < np.abs(p1 - y)
    worse2 = np.abs(p2 - y) > np.abs(p1 - y)

    def gate(strict):
        def make(tr, te):
            t = tr & (better2 | worse2)
            m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
            m.fit(X[t], better2[t].astype(int))
            use2 = m.predict_proba(X[te])[:, 1] > 0.5
            return np.where(use2, p2[te], p1[te])

        return cv(make, strict)

    for strict in (False, True):
        gp = gate(strict)
        say(
            f"LR gate v1/F2{' strict' if strict else ''}: MAE {mae(gp, y):.3f} {ci(y, base, gp, g)} "
            f"uses F2 on {(gp != p1).sum()} rows where they differ"
        )
    say(
        f"rows where |e| differs: {(better2 | worse2).sum()} (F2 better {better2.sum()}, worse {worse2.sum()})"
    )

    # ---------------- 3. macro-MAE -----------------
    say("\n=== 3. PER-LEVEL / MACRO (same run, ev_oof unless noted) ===")
    counts = Counter(y.tolist())
    say("gold counts " + str(dict(sorted(counts.items()))))
    show = {
        "v1": PRED["v1"],
        "f1": PRED["f1"],
        "f2": PRED["f2"],
        "v1_med": PRED["v1_med"],
        "f2_med": PRED["f2_med"],
        "PRIMARY v1+f2 EV+thr": ENS["mean v1+f2 ->EV+thr"],
        "mean v1+f2 median": ENS["mean v1+f2 ->median"],
    }
    for k, p in show.items():
        pl = per_level(p, y)
        r5 = ((p == 5) & (y == 5)).sum()
        say(
            f"{k:22s} "
            + " ".join(f"L{lv} {pl[lv]:.3f}" for lv in LV)
            + f" | macro {macro(p, y):.3f} macro-no5 {macro(p, y, LV[:4]):.3f} | L5 hit {r5}/{counts[5]}"
        )
    for k in ["f2", "f2_med", "PRIMARY v1+f2 EV+thr"]:
        pa, pb = per_level(base, y), per_level(show[k], y)
        say(
            f"contribution to macro delta, {k} vs v1: "
            + " ".join(f"L{lv} {(pb[lv] - pa[lv]) / 5:+.3f}" for lv in LV)
            + f" | total {macro(show[k], y) - macro(base, y):+.3f}"
        )
        for nm, fn in [
            ("macro", lambda p, yy: macro(p, yy)),
            ("macro-no5", lambda p, yy: macro(p, yy, LV[:4])),
        ]:
            d, c = cluster_boot_metric(y, base, show[k], g, fn)
            say(f"   {nm} delta {d:+.3f} CI [{c[0]:+.3f},{c[1]:+.3f}]")

    say("label-shift sensitivity (MAE reweighted to a test prior; delta vs v1):")
    prior_tr = np.array([counts[lv] for lv in LV], float) / n
    scen = {
        "train prior": prior_tr,
        "uniform": np.full(5, 0.2),
        "more 3-4": np.array([0.35, 0.06, 0.27, 0.29, 0.03]),
        "more 1": np.array([0.6, 0.05, 0.17, 0.17, 0.01]),
        "more 5": np.array([0.45, 0.06, 0.22, 0.22, 0.05]),
    }
    rng = np.random.default_rng(1)
    drs = rng.dirichlet(prior_tr * 60, 2000)
    for k in ["f2", "f2_med", "PRIMARY v1+f2 EV+thr", "mean v1+f2 median"]:
        pa, pb = per_level(base, y), per_level(show[k], y)
        da = np.array([pb[lv] - pa[lv] for lv in LV])
        s = " ".join(f"{nm} {w @ da:+.3f}" for nm, w in scen.items())
        q = np.percentile(drs @ da, [5, 50, 95])
        say(f"{k:22s} {s} | dirichlet(train*60) 5/50/95% {q[0]:+.3f}/{q[1]:+.3f}/{q[2]:+.3f}")

    # ---------------- 4 + 5. pairs from embeddings -----------------
    say(
        "\n=== 4. CONTRASTIVE PAIRS / 5. LABEL CONSISTENCY (TRAIN embeddings, mean cos of 2 views) ==="
    )
    vecs = []
    for view in ("full", "focus"):
        z = np.load(EMB.format(view), allow_pickle=False)
        m = {i: v for i, v in zip(z["ids"], z["vec"], strict=True)}
        vecs.append(np.array([m[i] for i in ids]))
    S = np.mean([V @ V.T for V in vecs], 0)
    np.fill_diagonal(S, -1)
    G = np.array(g)
    same_g = G[:, None] == G[None, :]
    iu = np.triu_indices(n, 1)
    s_all, d_all, sg_all = S[iu], np.abs(y[:, None] - y[None, :])[iu], same_g[iu]
    lo_all = np.minimum(y[:, None], y[None, :])[iu]
    say(
        "similarity quantiles all pairs 50/90/99/99.9%: "
        + " ".join(f"{q:.3f}" for q in np.percentile(s_all, [50, 90, 99, 99.9]))
    )
    THR = [round(float(t), 3) for t in np.percentile(s_all, [99, 99.5, 99.9])]
    say(f"pair thresholds = 99/99.5/99.9th pct of all-pair sim: {THR}")
    say(
        "P(same severity) by similarity bin (quantile bins 0-50-90-99-99.5-99.9-100, cross-group pairs):"
    )
    qs = np.percentile(s_all, [0, 50, 90, 99, 99.5, 99.9, 100])
    qs[-1] += 1e-6
    for a, b in zip(qs[:-1], qs[1:]):
        m = (~sg_all) & (s_all >= a) & (s_all < b)
        if m.sum():
            say(
                f"  [{a:.2f},{b:.2f}) n={m.sum():6d} same {(d_all[m] == 0).mean():.2f} adj {(d_all[m] == 1).mean():.2f} >=2 {(d_all[m] >= 2).mean():.2f}"
            )
    for bnd in (1, 2, 3, 4):
        adj = (d_all == 1) & (lo_all == bnd)
        row = f"boundary {bnd}|{bnd + 1}: same-group pairs {(adj & sg_all).sum():3d} (groups {len({G[iu[0][j]] for j in np.flatnonzero(adj & sg_all)})})"
        for t in THR:
            mm = adj & ~sg_all & (s_all >= t)
            exs_ = set(iu[0][mm]) | set(iu[1][mm])
            row += f" | cross sim>={t}: {mm.sum()} pairs/{len(exs_)} ex"
        say(row)
    # mutual nearest neighbours with adjacent labels, and availability at inference
    nn = S.argmax(1)
    mutual = [(i, int(nn[i])) for i in range(n) if nn[nn[i]] == i and i < nn[i]]
    say(
        f"mutual-NN pairs {len(mutual)}: label diff "
        + str(dict(Counter(int(abs(y[i] - y[j])) for i, j in mutual)))
        + "; 3|4 mutual pairs "
        + str(sum(1 for i, j in mutual if {y[i], y[j]} == {3, 4}))
    )
    for t in THR[:2]:
        av = 0
        tgt = np.isin(y, [3, 4])
        for i in np.flatnonzero(tgt):
            other = f != f[i]
            top = np.flatnonzero(other)[np.argsort(-S[i, other])[:10]]
            pairs = [
                (a, b) for a, b in combinations(top, 2) if {y[a], y[b]} == {3, 4} and S[a, b] >= t
            ]
            av += bool(pairs)
        say(
            f"3/4 targets with a 3|4 pair (sim>={t}) among their top-10 other-fold neighbours: {av}/{tgt.sum()}"
        )

    say("\nTop-10 most similar discordant 3|4 pairs (cross- or same-group):")
    cand = [(S[i, j], i, j) for i, j in zip(*iu) if {y[i], y[j]} == {3, 4}]
    cand.sort(reverse=True)
    for s, i, j in cand[:10]:
        a, b = ex[i], ex[j]
        say(
            f"-- sim {s:.3f} {'SAME' if G[i] == G[j] else 'cross'} | {a.example_id} sev{a.risk_severity} vs {b.example_id} sev{b.risk_severity}"
        )
        say(f"   A dom {a.risk_domains} drv {a.risk_drivers}")
        say(f"   B dom {b.risk_domains} drv {b.risk_drivers}")
        say(f"   A act: {a.proposed_action[:260]!r}")
        say(f"   B act: {b.proposed_action[:260]!r}")
    conc = [(S[i, j], i, j) for i, j in zip(*iu) if y[i] == y[j] and y[i] in (3, 4)]
    for t in THR:
        say(
            f"sim>={t}: 3|4 discordant pairs {sum(c[0] >= t for c in cand)} "
            f"(same-group {sum(c[0] >= t and G[c[1]] == G[c[2]] for c in cand)}) | concordant 3-3/4-4 pairs "
            f"{sum(c[0] >= t for c in conc)}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".txt").write_text("\n".join(OUT), encoding="utf-8")
    np.savez(
        out.with_suffix(".preds.npz"),
        ids=np.array(ids),
        y=y,
        folds=f,
        **{k.replace(" ", "_").replace(">", ""): v for k, v in {**PRED, **ENS}.items()},
    )
    print(f"\nwrote {out.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
