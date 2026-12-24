"""Step 7: one approved dev submission of the frozen system (judge v1 + ordinal stacker).

Approved by Mazal on 2026-12-23: run once, submit once, change nothing based on the score.

The stacker (4 L2 LRs on log-dist + EV, C=0.3, monotone via cumulative min) is fit on
all 568 TRAIN rows and applied to dev judge outputs. Dev labels are never read here:
the script loads dev with labels stripped and computes no metric, so the only score
is the one Codabench returns.

    python scripts/step7_dev_submit.py --hf \
        --train results/judges/qwen38_27b_awq_v1_train.jsonl \
        --dev results/judges/qwen38_27b_awq_v1_dev.jsonl \
        --out outputs/v1_stack_dev.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_ensemble_analysis import ev  # noqa: E402
from step5d_decoder_audit import make_stack  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.load import strip_labels  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.submit.write import read_submission, write_submission  # noqa: E402


def dists(preds: dict, ids: list[str]) -> np.ndarray:
    D = np.array([preds[i].dist for i in ids], float)
    return D / D.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--train", default="results/judges/qwen38_27b_awq_v1_train.jsonl")
    ap.add_argument("--dev", default="results/judges/qwen38_27b_awq_v1_dev.jsonl")
    ap.add_argument("--out", default="outputs/v1_stack_dev.zip")
    args = ap.parse_args()

    allx = _load(None, args.hf)
    train = select(allx, "train")
    dev = strip_labels(select(allx, "dev", allow_lockbox=True))
    Ptr, Pdv = read_predictions(Path(args.train)), read_predictions(Path(args.dev))

    tr_ids = [e.example_id for e in train if e.example_id in Ptr]
    dv_ids = [e.example_id for e in dev]
    missing = [i for i in dv_ids if i not in Pdv]
    if missing:
        raise SystemExit(f"{len(missing)} dev ids have no judge output, e.g. {missing[:3]}")
    y = np.array([e.risk_severity for e in train if e.example_id in Ptr])

    D = np.vstack([dists(Ptr, tr_ids), dists(Pdv, dv_ids)])
    tr = np.r_[np.ones(len(tr_ids), bool), np.zeros(len(dv_ids), bool)]
    yy = np.r_[y, np.zeros(len(dv_ids), int)]  # dev slots are placeholders, never used in fit
    pred = make_stack([D])(None, yy, tr, ~tr)

    out = Path(args.out)
    write_submission(dict(zip(dv_ids, pred.tolist(), strict=True)), dv_ids, out)
    back = read_submission(out)
    assert len(back) == len(dv_ids) and set(back.values()) <= {1, 2, 3, 4, 5}
    side = {
        "n_train_fit": len(tr_ids),
        "n_dev": len(dv_ids),
        "pred_counts": {
            int(k): int(v) for k, v in zip(*np.unique(pred, return_counts=True), strict=True)
        },
        "dev_ev_mean": round(float(ev(D[~tr]).mean()), 3),
        "zip": str(out),
    }
    out.with_suffix(".json").write_text(json.dumps(side, indent=1), encoding="utf-8")
    print(json.dumps(side, indent=1))


if __name__ == "__main__":
    main()
