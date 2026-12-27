# ruff: noqa: E501
"""Step 15: does Gemini add to S1? CPU, TRAIN only, ONE pre-registered run for ONE model.

Fixed 2026-12-26 (Codex 10 and 11), before any Gemini prediction exists. The model is
either Gemini 3.8 Flash (free in Colab) or Gemini 4 Hydrogen (paid), chosen by the team
on cost before any result, never by comparing the two here.
- Primary:   S1 + Gemini boundary-specific: classifier k also gets P_gemini(Y>k)
- Control:   S1 + Gemma's own P(Y>k) in the same place (same form, no new information)
- Reported only, cannot be adopted: S1 + full Gemini block; Gemini alone (stacked, and raw)
ADOPT only if ALL hold: locked-fold gain >= 0.012; mean gain over 30 partitions >= 0.008;
>= 24/30 partitions improve; gain > 0 without the 3 most helpful groups; worst partition
> -0.020; primary beats the control on the locked folds. Otherwise S1 stays.
Rows without a usable Gemini answer (at most 5, else no decision) keep S1's label and are
left out of the primary's fitting rows; the same rule would apply on test.

    python scripts/step15_gemini_compare.py --hf --m3 results/judges/<name>_train.jsonl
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
MAX_MISSING = 5
OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def above(D):
    """P(Y > k) for k = 1..4, one column each."""
    return np.cumsum(D[:, ::-1], 1)[:, ::-1][:, 1:]


def fit_predict(F, extra, y, tr, te):
    """Frozen S1 stacker; extra (n x 4) adds column k only to the P(Y>k) classifier."""
    gt = []
    for i, c in enumerate(range(1, 5)):
        X = F if extra is None else np.hstack([F, extra[:, i : i + 1]])
        yt = (y[tr] > c).astype(int)
        if yt.min() == yt.max():
            gt.append(np.full(te.sum(), float(yt[0])))
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        m.fit(X[tr], yt)
        gt.append(m.predict_proba(X[te])[:, 1])
    q = np.minimum.accumulate(np.array(gt).T, axis=1)
    return 1 + (q > 0.5).sum(1)


def cv(F, extra, y, folds, ok=None, fallback=None):
    """Grouped CV. Rows with ok=False are not fitted on and keep the fallback label."""
    ok = np.ones(len(y), bool) if ok is None else ok
    p = np.zeros(len(y), int) if fallback is None else fallback.copy()
    for k in np.unique(folds):
        te, tr = (folds == k) & ok, (folds != k) & ok
        if te.any():
            p[te] = fit_predict(F, extra, y, tr, te)
    return p


def decide(registered, locked, part, gain_wo, beats_ctrl):
    part = np.asarray(part)
    return bool(
        registered
        and locked >= 0.012
        and part.mean() >= 0.008
        and (part > 0).sum() >= 24
        and gain_wo > 0
        and part.min() > -0.020
        and beats_ctrl
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--m3", required=True)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("results/analysis/step15_gemini.txt"))
    args = ap.parse_args()

    train = select(_load(args.data_dir, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1, P2, P3 = (read_predictions(Path(p)) for p in (RUNS["v1"], G, args.m3))
    ids = [e.example_id for e in train]
    lost = [i for i in ids if i not in P1 or i not in P2]
    if lost:
        raise SystemExit(f"S1 judges are missing {len(lost)} rows")
    y = np.array([e.risk_severity for e in train])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in train])
    ok = np.array([i in P3 for i in ids])

    def dist(P):
        d = np.array([P[i].dist if i in P else [0.2] * 5 for i in ids], float)
        return d / d.sum(1, keepdims=True)

    D1, D2, D3 = dist(P1), dist(P2), dist(P3)
    registered = len(ids) == 568 and (~ok).sum() <= MAX_MISSING and args.splits == 30
    say(f"m3 = {args.m3}")
    say(f"rows {len(ids)}, without a Gemini answer {(~ok).sum()}")
    if not registered:
        say("NOTE: coverage or --splits differ from the protocol -> diagnostic run, no decision")

    S1 = feats(D1, D2)
    sysx = {
        "primary S1+gemini P(Y>k)": (S1, above(D3), ok),
        "control S1+gemma P(Y>k)": (S1, above(D2), None),
        "report S1+gemini full": (feats(D1, D2, D3), None, ok),
        "report gemini stacked": (feats(D3), None, ok),
    }

    def run(folds, names):
        base = cv(S1, None, y, folds)
        return base, {n: cv(*sysx[n][:2], y, folds, sysx[n][2], base) for n in names}

    say("\n=== 1. locked grouped folds (boundary errors 1|2 2|3 3|4 4|5) ===")
    base, pred = run(f, sysx)
    raw = np.where(ok, 1 + (above(D3) > 0.5).sum(1), base)
    for n, p in {"S1": base, **pred, "report gemini raw median": raw}.items():
        say(
            f"{n:26s} MAE {mae(p, y):.3f} {ci(y, base, p, list(g)) if n != 'S1' else ' ' * 26} "
            f"macro {macro(p, y):.3f} boundary {boundary_errors(p, y)}"
        )
    prim, ctrl = pred["primary S1+gemini P(Y>k)"], pred["control S1+gemma P(Y>k)"]
    say(f"primary vs control: {ci(y, ctrl, prim, list(g))}")
    locked = mae(base, y) - mae(prim, y)

    err = np.abs(prim - y) - np.abs(base - y)
    ug = np.unique(g)
    gs = np.array([err[g == u].sum() for u in ug])
    gain_wo = -err[~np.isin(g, ug[np.argsort(gs)[:3]])].mean()
    say(
        f"\n=== 2. groups better/worse {int((gs < 0).sum())}/{int((gs > 0).sum())} | "
        f"gain without the 3 most helpful groups {gain_wo:+.3f}"
    )

    say(f"\n=== 3. {args.splits} random grouped partitions (gain = S1 - system) ===")
    rng = np.random.default_rng(15)
    names = ["primary S1+gemini P(Y>k)", "control S1+gemma P(Y>k)"]
    gains = {n: [] for n in names}
    for _ in range(args.splits):
        b, pr = run(group_partition(g, rng), names)
        for n in names:
            gains[n].append(mae(b, y) - mae(pr[n], y))
    for n, v in gains.items():
        v = np.array(v)
        say(
            f"{n:26s} mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/"
            f"{np.percentile(v, 95):+.3f} improve {(v > 0).sum()}/{len(v)} worst {v.min():+.3f}"
        )
    adopt = decide(registered, locked, gains[names[0]], gain_wo, mae(prim, y) < mae(ctrl, y))
    verdict = "ADOPT -> S1 + Gemini" if adopt else "REJECT -> S1 stays"
    say(f"\nPRE-REGISTERED DECISION: {verdict if registered else 'NONE (diagnostic run)'}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
