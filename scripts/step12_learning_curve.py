# ruff: noqa: E501
"""Step 12 (Codex 08): does the frozen S1 stacker gain from ~25% more training rows?

Proxy for refitting the final stacker on train+dev (568 -> 711 rows, +25%), using
TRAIN only and saved judge outputs. For each of --splits random grouped 5-fold
partitions and each outer fold: fit S1 on ALL outer-train rows ("big", ~454) and on
--reps grouped subsets holding 80% of the outer-train groups ("small", ~363), and
score both on the held-out fold. Reported: paired gain (small - big MAE), boundary
errors, share of held-out predictions that switch, spread across partitions.

Decision (fixed before running): refit on train+dev is recommended if the mean gain
is >= 0 and the gain is >= -0.002 in at least 25/30 partitions (i.e. more data does
not hurt); it is never validated on dev in-sample.

    python scripts/step12_learning_curve.py --hf
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_ensemble_analysis import RUNS, mae  # noqa: E402
from step5d_decoder_audit import boundary_errors, group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step9_domain_features import stack_fit_predict  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

G = "results/judges/gemma4_31b_qat_v1_train.jsonl"
OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--frac", type=float, default=0.8)
    ap.add_argument("--out", default="results/analysis/step12_learning_curve.txt")
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(G))
    ex = [e for e in train if e.example_id in P1 and e.example_id in P2]
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D1 = np.array([P1[i].dist for i in ids], float)
    D2 = np.array([P2[i].dist for i in ids], float)
    F = feats(D1 / D1.sum(1, keepdims=True), D2 / D2.sum(1, keepdims=True))
    say(
        f"rows {len(ex)} | splits {args.splits} | small = {args.frac:.0%} of outer-train groups x {args.reps} reps"
    )

    rng = np.random.default_rng(12)
    gains, switch, n_small, n_big = [], [], [], []
    bnd_big = np.zeros(4)
    bnd_small = np.zeros(4)
    for s in range(args.splits):
        fr = group_partition(g, rng)
        pb = np.zeros(len(y), int)
        ps = np.zeros((args.reps, len(y)), int)
        for k in np.unique(fr):
            te, tr = fr == k, fr != k
            pb[te] = stack_fit_predict(F[tr], y[tr], F[te])
            ug = np.unique(g[tr])
            n_big.append(int(tr.sum()))
            for r in range(args.reps):
                keep = rng.choice(ug, size=int(round(args.frac * len(ug))), replace=False)
                sub = tr & np.isin(g, keep)
                n_small.append(int(sub.sum()))
                ps[r, te] = stack_fit_predict(F[sub], y[sub], F[te])
        small = np.mean([mae(p, y) for p in ps])
        big = mae(pb, y)
        gains.append(small - big)
        switch.append(float(np.mean([(p != pb).mean() for p in ps])))
        bnd_big += boundary_errors(pb, y)
        bnd_small += np.mean([boundary_errors(p, y) for p in ps], axis=0)
        say(
            f"partition {s + 1:2d}: small {small:.3f} big {big:.3f} gain {small - big:+.3f} | switch {switch[-1]:.3f}"
        )

    v = np.array(gains)
    say(
        f"\nrows per fit: small ~{np.mean(n_small):.0f}, big ~{np.mean(n_big):.0f} (+{np.mean(n_big) / np.mean(n_small) - 1:.0%})"
    )
    say(
        f"gain (small - big MAE): mean {v.mean():+.4f} p5/p50/p95 {np.percentile(v, 5):+.4f}/{np.median(v):+.4f}/"
        f"{np.percentile(v, 95):+.4f} | >0 in {(v > 0).sum()}/{len(v)} | >=-0.002 in {(v >= -0.002).sum()}/{len(v)}"
    )
    say(f"mean switch rate {np.mean(switch):.3f}")
    say(
        f"boundary errors per partition (1|2 2|3 3|4 4|5): small {np.round(bnd_small / len(v), 1)} big {np.round(bnd_big / len(v), 1)}"
    )
    ok = len(ex) == len(train) and args.splits == 30 and v.mean() >= 0 and (v >= -0.002).sum() >= 25
    say(
        f"PRE-REGISTERED: refit on train+dev {'RECOMMENDED (if rules allow)' if ok else 'NOT RECOMMENDED'}"
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"wrote {out}")


if __name__ == "__main__":
    main()
