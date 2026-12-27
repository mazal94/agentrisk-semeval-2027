# ruff: noqa: E501
"""Step 13: does a third model family add to S1 = stack(Qwen v1 + Gemma off)? CPU, TRAIN only.

Pre-registered 2026-12-24 (Codex 08; Mazal approved one GPU run), before any model-3
prediction exists. Model 3 = GLM-4.7-Flash (fallback Mistral Small 3.2 only on a technical
pilot failure). Same frozen stacker (4 L2 LRs, C=0.3, standardized, cumulative-min).
- Primary:   S1 + model-3 full block (log P(1..5) + EV), like Gemma entered
- Secondary: S1 + model-3 boundary-specific (classifier k gets only log P3(Y>k))
- Control:   S1 + Gemma block duplicated (more features, no new information)
- Diagnostic: model 3 alone
ADOPT the primary only if ALL hold: locked-fold gain >= 0.008; mean partition gain
>= 0.005; >= 24/30 partitions improve; gain > 0 without the 3 most helpful groups;
worst partition > -0.020; primary beats the control on locked folds. Otherwise S1 stays.
The secondary is reported but cannot be adopted by this run.

    python scripts/step13_model3_compare.py --hf --m3 results/judges/glm47_flash_v1_train.jsonl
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
from step5_ensemble_analysis import RUNS, ci, macro, mae  # noqa: E402
from step5d_decoder_audit import boundary_errors, group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

G = "results/judges/gemma4_31b_qat_v1_train.jsonl"
OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def fit_predict(F, extra, y, tr, te):
    """Frozen stacker; extra[k] (n x m) is appended only to classifier k (or None)."""
    gt = []
    for i, c in enumerate(range(1, 5)):
        X = F if extra is None else np.hstack([F, extra[i]])
        yt = (y[tr] > c).astype(int)
        if yt.min() == yt.max():
            gt.append(np.full(te.sum(), float(yt[0])))
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        m.fit(X[tr], yt)
        gt.append(m.predict_proba(X[te])[:, 1])
    q = np.minimum.accumulate(np.array(gt).T, axis=1)
    return 1 + (q > 0.5).sum(1)


def cv(F, extra, y, folds):
    p = np.zeros(len(y), int)
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        p[te] = fit_predict(F, extra, y, tr, te)
    return p


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m3", required=True)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--out", default="results/analysis/step13_model3.txt")
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P = {
        "v1": read_predictions(Path(RUNS["v1"])),
        "g": read_predictions(Path(G)),
        "m3": read_predictions(Path(args.m3)),
    }
    ex = [e for e in train if all(e.example_id in p for p in P.values())]
    say(f"rows with all three judges: {len(ex)} of {len(train)}")
    registered = len(ex) == len(train) == 568 and args.splits == 30
    if not registered:
        say(
            "NOTE: incomplete coverage or --splits != 30 -> diagnostic run, no pre-registered decision"
        )
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D = {}
    for k, p in P.items():
        d = np.array([p[i].dist for i in ids], float)
        D[k] = d / d.sum(1, keepdims=True)
    m3 = P["m3"]
    parsed = np.array([m3[i].parsed_severity for i in ids], dtype=object)
    say(
        f"model 3 sanity: parsed severity {sum(v is not None for v in parsed)}/{len(ids)} | "
        f"argmax==parsed {sum(1 for i, v in zip(ids, parsed, strict=True) if v is not None and int(np.argmax(m3[i].dist)) + 1 == v)} | "
        f"near-uniform {int((D['m3'].max(1) - D['m3'].min(1) < 0.05).sum())}"
    )

    S1 = feats(D["v1"], D["g"])
    full = feats(D["v1"], D["g"], D["m3"])
    ctrl = feats(D["v1"], D["g"], D["g"])
    cum = np.cumsum(D["m3"][:, ::-1], 1)[:, ::-1]  # cum[:, c] = P(Y >= c+1)
    bnd = [np.log(cum[:, c][:, None] + 1e-6) for c in range(1, 5)]  # P(Y > c), c=1..4
    sysx = {
        "S1": (S1, None),
        "primary S1+m3 full": (full, None),
        "secondary S1+m3 boundary": (S1, bnd),
        "control S1+gemma dup": (ctrl, None),
        "m3 alone": (feats(D["m3"]), None),
    }
    say("\n=== 1. locked grouped folds (boundary errors 1|2 2|3 3|4 4|5) ===")
    pred = {n: cv(X, e, y, f) for n, (X, e) in sysx.items()}
    for n, p in pred.items():
        d = ci(y, pred["S1"], p, list(g)) if n != "S1" else " " * 26
        say(
            f"{n:26s} MAE {mae(p, y):.3f} {d} macro {macro(p, y):.3f} boundary {boundary_errors(p, y)}"
        )
    say(
        f"primary vs control: {ci(y, pred['control S1+gemma dup'], pred['primary S1+m3 full'], list(g))}"
    )
    locked = mae(pred["S1"], y) - mae(pred["primary S1+m3 full"], y)
    beats_ctrl = mae(pred["primary S1+m3 full"], y) < mae(pred["control S1+gemma dup"], y)

    err = np.abs(pred["primary S1+m3 full"] - y) - np.abs(pred["S1"] - y)
    ug = np.unique(g)
    gs = np.array([err[g == u].sum() for u in ug])
    top3 = ug[np.argsort(gs)[:3]]
    keep = ~np.isin(g, top3)
    gain_wo = -err[keep].mean()
    say(
        f"\n=== 2. group influence === groups better/worse {int((gs < 0).sum())}/{int((gs > 0).sum())} | gain without 3 most helpful groups {gain_wo:+.3f}"
    )

    say(f"\n=== 3. {args.splits} random grouped partitions (gain = S1 - system) ===")
    rng = np.random.default_rng(13)
    gains = {
        k: [] for k in ("primary S1+m3 full", "secondary S1+m3 boundary", "control S1+gemma dup")
    }
    for s in range(args.splits):
        fr = group_partition(g, rng)
        b = mae(cv(S1, None, y, fr), y)
        for k in gains:
            X, e = sysx[k]
            gains[k].append(b - mae(cv(X, e, y, fr), y))
        say(
            f"  partition {s + 1:2d}: "
            + " ".join(f"{k.split()[0]} {v[-1]:+.3f}" for k, v in gains.items())
        )
    for k, v in gains.items():
        v = np.array(v)
        say(
            f"{k:26s} mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/{np.percentile(v, 95):+.3f} improve {(v > 0).sum()}/{len(v)} worst {v.min():+.3f}"
        )
    v = np.array(gains["primary S1+m3 full"])
    adopt = (
        registered
        and locked >= 0.008
        and v.mean() >= 0.005
        and (v > 0).sum() >= 24
        and gain_wo > 0
        and v.min() > -0.020
        and beats_ctrl
    )
    say(
        f"\nPRE-REGISTERED DECISION (primary): {'ADOPT -> S2 = S1 + model 3' if adopt else ('REJECT -> S1 stays' if registered else 'NONE (diagnostic run)')}"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"wrote {out}")


if __name__ == "__main__":
    main()
