"""Step 15d: the two dev conditions fixed (Codex 12) before the Gemini dev score was known.

Reads dev labels, so it prints aggregates only: no ids, no levels, no error analysis.
Adoption of S1 + full Gemini needs dev error units <= 27 (Codabench: 26), paired
scenario-group bootstrap P(better) >= 0.90, and a gain without the most helpful group.

    python scripts/step15_dev_paired_check.py --hf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from agentrisk.cli import _load, select
from agentrisk.submit.write import read_submission, validate_predictions


def check(gain: np.ndarray, groups: np.ndarray, n: int = 20000, seed: int = 0) -> dict:
    """gain > 0 means the new system is closer to the label on that row."""
    ug, inv = np.unique(groups, return_inverse=True)
    s, c = np.bincount(inv, gain, len(ug)), np.bincount(inv, minlength=len(ug))
    i = np.random.default_rng(seed).integers(0, len(ug), (n, len(ug)))
    b = s[i].sum(1) / c[i].sum(1)
    top = s.argmax()
    return {
        "gain": float(gain.mean()),
        "ci95": [float(v) for v in np.percentile(b, [2.5, 97.5])],
        "p_better": float((b > 0).mean()),
        "gain_without_top_group": float((s.sum() - s[top]) / (c.sum() - c[top])),
        "rows_better": int((gain > 0).sum()),
        "rows_worse": int((gain < 0).sum()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--old", type=Path, default=Path("results/submissions/s1_dev.zip"))
    ap.add_argument("--new", type=Path, default=Path("results/submissions/s1_gemini_full_dev.zip"))
    args = ap.parse_args()
    dev = select(_load(args.data_dir, args.hf), "dev", allow_lockbox=True)
    ids = [e.example_id for e in dev]
    y = np.array([e.risk_severity for e in dev])
    g = np.array([e.scenario_group or e.example_id for e in dev])
    err = []
    for path in (args.old, args.new):
        p = read_submission(path)
        validate_predictions(p, ids)
        err.append(np.abs(np.array([p[i] for i in ids]) - y))
        print(f"{path.name}: error units {err[-1].sum()}, MAE {err[-1].mean():.4f}")
    r = check((err[0] - err[1]).astype(float), g)
    print(r)
    ok = err[1].sum() <= 27 and r["p_better"] >= 0.90 and r["gain_without_top_group"] > 0
    print(f"DEV CONDITIONS: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
