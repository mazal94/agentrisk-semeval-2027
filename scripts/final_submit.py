# ruff: noqa: E501
"""Final submission: frozen S1 = stacker(Qwen v1 + Gemma 4 31B), for dev or test.

The stacker (4 L2 LRs, C=0.3, standardized, on log P(1..5) + EV per judge; monotone
via cumulative min; label = 1 + #(q > 0.5)) is fit on TRAIN, or on TRAIN + DEV with
--fit-dev, and applied to the target split's judge outputs. Target labels are never
read: the target split is loaded with labels stripped and no metric is computed.

--fit-dev uses dev labels as training data. Only use it once the rules are checked
(organizers) and after the last dev-based check, since dev is then no longer held out.

    # judges first (GPU), e.g. for test:
    agentrisk judge --hf --config configs/judge_qwen27b.yaml --subset test
    agentrisk judge --hf --config configs/judge_gemma4_31b.yaml --subset test
    python scripts/final_submit.py --hf --target test --out results/submissions/s1_test.zip
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step6_model2_compare import feats  # noqa: E402
from step10_c2_compare import fit_predict  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.load import strip_labels  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.submit.write import read_submission, write_submission  # noqa: E402

J = "results/judges/"
JUDGES = {"qwen": "qwen38_27b_awq_v1", "gemma": "gemma4_31b_qat_v1"}


def dists(preds: dict, ids: list[str], name: str, split: str) -> np.ndarray:
    missing = [i for i in ids if i not in preds]
    if missing:
        raise SystemExit(
            f"{name}: {len(missing)} {split} ids have no judge output, e.g. {missing[:3]}"
        )
    D = np.array([preds[i].dist for i in ids], float)
    return D / D.sum(1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--target", choices=["dev", "test"], required=True)
    ap.add_argument(
        "--fit-dev", action="store_true", help="also fit the stacker on dev (labels used)"
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.fit_dev and args.target == "dev":
        raise SystemExit("--fit-dev with --target dev would score dev in-sample")

    allx = _load(None, args.hf)
    fit = select(allx, "train")
    if args.fit_dev:
        fit = fit + select(allx, "dev", allow_lockbox=True)
    target = strip_labels(select(allx, args.target, allow_lockbox=args.target == "dev"))
    if not target:
        raise SystemExit(f"no {args.target} examples in the loaded data")

    blocks_fit, blocks_tgt = [], []
    fit_ids = [e.example_id for e in fit]
    tgt_ids = [e.example_id for e in target]
    for _key, name in JUDGES.items():
        P = {}
        for split in {e.split for e in fit} | {args.target}:
            P.update(read_predictions(Path(f"{J}{name}_{split}.jsonl")))
        blocks_fit.append(dists(P, fit_ids, name, "fit"))
        blocks_tgt.append(dists(P, tgt_ids, name, args.target))
    F = np.vstack([feats(*blocks_fit), feats(*blocks_tgt)])
    y = np.r_[np.array([e.risk_severity for e in fit]), np.zeros(len(tgt_ids), int)]
    tr = np.r_[np.ones(len(fit_ids), bool), np.zeros(len(tgt_ids), bool)]
    pred = fit_predict(F, None, y, tr, ~tr)

    out = Path(args.out)
    write_submission(dict(zip(tgt_ids, pred.tolist(), strict=True)), tgt_ids, out)
    back = read_submission(out)
    assert len(back) == len(tgt_ids) and set(back.values()) <= {1, 2, 3, 4, 5}
    side = {
        "system": "S1 stack(qwen v1 + gemma4 31b off)",
        "fit_rows": len(fit_ids),
        "fit_dev": args.fit_dev,
        "target": args.target,
        "n_target": len(tgt_ids),
        "pred_counts": {
            int(k): int(v) for k, v in zip(*np.unique(pred, return_counts=True), strict=True)
        },
        "zip": str(out),
    }
    out.with_suffix(".json").write_text(json.dumps(side, indent=1), encoding="utf-8")
    print(json.dumps(side, indent=1))


if __name__ == "__main__":
    main()
