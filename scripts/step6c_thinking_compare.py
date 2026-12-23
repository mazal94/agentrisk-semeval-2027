# ruff: noqa: E501
"""Step 6c: does Gemma with thinking add to S1 = stacker(Qwen v1 + Gemma off)? (CPU, TRAIN only)

Pre-registered in Codex consultation 04 (2026-12-23), one run, no sweeps:
- Primary:   stack(v1 + off + on)  vs S1
- Secondary: stack(v1 + on)        vs S1
- Control:   stack(v1 + off + off) vs S1  (adding features without new information)
Same frozen stacker, locked grouped folds, paired cluster bootstrap, plus 30 random
grouped partitions. Adopt only if the primary beats both S1 and the control robustly.

    python scripts/step6c_thinking_compare.py --hf \
        --off results/judges/gemma4_31b_qat_v1_train.jsonl \
        --on results/judges/gemma4_31b_qat_v1_think_train.jsonl
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_ensemble_analysis import RUNS, ci, macro, mae  # noqa: E402
from step5d_decoder_audit import boundary_errors, cv, group_partition  # noqa: E402
from step6_model2_compare import feats, stacker  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

OUT: list[str] = []


def say(s: str = "") -> None:
    print(s)
    OUT.append(s)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--off", required=True, help="Gemma thinking-off predictions (TRAIN)")
    ap.add_argument("--on", required=True, help="Gemma thinking-on predictions (TRAIN)")
    ap.add_argument("--out", default="results/analysis/step6c_thinking.txt")
    ap.add_argument("--splits", type=int, default=30)
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P = {
        "v1": read_predictions(Path(RUNS["v1"])),
        "off": read_predictions(Path(args.off)),
        "on": read_predictions(Path(args.on)),
    }
    ex = [e for e in train if all(e.example_id in p for p in P.values())]
    say(f"rows with all three judges: {len(ex)} of {len(train)}")
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D = {}
    for k, p in P.items():
        d = np.array([p[i].dist for i in ids], float)
        D[k] = d / d.sum(1, keepdims=True)

    systems = {
        "S1 stack(v1+off)": feats(D["v1"], D["off"]),
        "primary stack(v1+off+on)": feats(D["v1"], D["off"], D["on"]),
        "secondary stack(v1+on)": feats(D["v1"], D["on"]),
        "control stack(v1+off+off)": feats(D["v1"], D["off"], D["off"]),
        "on alone stack(on)": feats(D["on"]),
    }
    say("\n=== 1. locked grouped folds, deltas vs S1 (boundary errors 1|2 2|3 3|4 4|5) ===")
    pred = {n: cv(stacker(X), None, y, f) for n, X in systems.items()}
    base = pred["S1 stack(v1+off)"]
    for n, p in pred.items():
        d = ci(y, base, p, list(g)) if p is not base else " " * 26
        say(
            f"{n:27s} MAE {mae(p, y):.3f} {d} macro {macro(p, y):.3f} boundary {boundary_errors(p, y)}"
        )
    say(
        f"primary vs control: {ci(y, pred['control stack(v1+off+off)'], pred['primary stack(v1+off+on)'], list(g))}"
    )

    say(f"\n=== 2. {args.splits} random grouped 5-fold partitions, deltas vs S1 ===")
    rng = np.random.default_rng(0)
    keys = ["primary stack(v1+off+on)", "secondary stack(v1+on)", "control stack(v1+off+off)"]
    deltas = {k: [] for k in keys}
    for _ in range(args.splits):
        fr = group_partition(g, rng)
        b = mae(cv(stacker(systems["S1 stack(v1+off)"]), None, y, fr), y)
        for k in keys:
            deltas[k].append(mae(cv(stacker(systems[k]), None, y, fr), y) - b)
    for k, v in deltas.items():
        v = np.array(v)
        say(
            f"{k:27s} mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/"
            f"{np.percentile(v, 95):+.3f} | share < 0: {(v < 0).mean():.2f}"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
