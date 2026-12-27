# ruff: noqa: E501
"""Step 15c: how strong is the evidence for S1 + full Gemini block? CPU, TRAIN only.

Post-hoc by construction: the block was report-only in step 15 and drew attention because
of its 0.190. The four conditions below were stated to the user before this was run:
mean gain over 30 partitions >= 0.008; >= 24/30 improve; gain > 0 without the 3 most
helpful groups (locked folds); beats a control that repeats Gemma's block (locked folds
and partition mean). Also: what can a dev set of 143 rows tell us?

    python scripts/step15_gemini_evidence.py --hf
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_ensemble_analysis import ci, mae  # noqa: E402
from step5d_decoder_audit import boundary_errors, group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step15_gemini_compare import cv  # noqa: E402
from step15_gemini_dev import NAMES, dists  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402

OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def group_sums(d, g):
    ug, inv = np.unique(g, return_inverse=True)
    return np.bincount(inv, d, len(ug)), np.bincount(inv, minlength=len(ug)), ug


def boot(d, g, rng, n_rows=None, n=10000):
    """Mean of d in group resamples; with n_rows, groups are drawn until n_rows is reached."""
    s, c, _ = group_sums(d, g)
    k = len(s) if n_rows is None else round(len(s) * n_rows / len(d))
    i = rng.integers(0, len(s), (n, k))
    return s[i].sum(1) / c[i].sum(1)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("results/analysis/step15_evidence.txt"))
    args = ap.parse_args()
    train = select(_load(args.data_dir, args.hf), "train")
    ids = [e.example_id for e in train]
    A = load_folds(Path("data/folds.json"))
    y = np.array([e.risk_severity for e in train])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in train])
    Q, M, H = (dists(n, "train", ids) for n in NAMES)
    X = {"S1": feats(Q, M), "full": feats(Q, M, H), "control": feats(Q, M, M)}

    say("=== 1. locked folds ===")
    p = {k: cv(F, None, y, f) for k, F in X.items()}
    for k, v in p.items():
        say(f"{k:8s} MAE {mae(v, y):.4f} {ci(y, p['S1'], v, list(g))} {boundary_errors(v, y)}")
    say(f"full vs control {ci(y, p['control'], p['full'], list(g))}")
    d = np.abs(p["S1"] - y) - np.abs(p["full"] - y)  # > 0: Gemini is better
    s, _, ug = group_sums(d.astype(float), g)
    top = ug[np.argsort(-s)[:3]]
    wo3 = d[~np.isin(g, top)].mean()
    changed = p["S1"] != p["full"]
    say(
        f"changed labels {changed.sum()}: better {int((d > 0).sum())} worse {int((d < 0).sum())} | "
        f"gain by fold {[round(float(d[f == k].mean()), 3) for k in range(5)]} | without top 3 groups {wo3:+.4f}"
    )

    say(f"\n=== 2. {args.splits} grouped partitions, gain over S1 ===")
    rng = np.random.default_rng(15)
    gains = {"full": [], "control": []}
    for _ in range(args.splits):
        fr = group_partition(g, rng)
        base = mae(cv(X["S1"], None, y, fr), y)
        for k in gains:
            gains[k].append(base - mae(cv(X[k], None, y, fr), y))
    gains = {k: np.array(v) for k, v in gains.items()}
    for k, v in gains.items():
        say(
            f"{k:8s} mean {v.mean():+.4f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/{np.percentile(v, 95):+.3f} "
            f"improve {(v > 0).sum()}/{len(v)} worst {v.min():+.3f}"
        )

    say("\n=== 3. conditions stated in advance ===")
    F = gains["full"]
    cond = {
        "partition mean >= 0.008": F.mean() >= 0.008,
        ">= 24/30 improve": (F > 0).mean() >= 0.8,
        "gain without top 3 groups > 0": wo3 > 0,
        "beats the control": mae(p["full"], y) < mae(p["control"], y)
        and F.mean() > gains["control"].mean(),
    }
    for k, v in cond.items():
        say(f"{'PASS' if v else 'FAIL'}  {k}")
    say(f"ALL: {'PASS' if all(cond.values()) else 'FAIL'}")

    say("\n=== 4. how sure can we be? (cluster bootstrap over scenario groups) ===")
    rng = np.random.default_rng(0)
    b = boot(d.astype(float), g, rng)
    say(
        f"train, 568 rows: gain {d.mean():+.4f}, SE {b.std():.4f}, share of resamples > 0: {(b > 0).mean():.2f}"
    )
    for prior in (0.005, 0.010, 0.020):  # prior gain ~ N(0, prior^2)
        w = prior**2 / (prior**2 + b.std() ** 2)
        sd = prior * np.sqrt(1 - w)
        z = rng.normal(w * d.mean(), sd, 200000)
        say(
            f"  shrunk, prior sd {prior:.3f}: expected gain {w * d.mean():+.4f}, P(true gain > 0) {(z > 0).mean():.2f}"
        )
    e = boot(d.astype(float), g, rng, n_rows=143)
    say(f"dev-sized samples (143 rows): SE {e.std():.4f}")
    for true in (0.0, 0.005, float(d.mean())):
        t = e - e.mean() + true
        say(
            f"  if the true gain is {true:.3f}: Gemini looks better {(t > 1e-9).mean():.2f}, "
            f"looks better by 0.02 or more {(t >= 0.02).mean():.2f}, looks worse by 0.02 or more {(t <= -0.02).mean():.2f}"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
