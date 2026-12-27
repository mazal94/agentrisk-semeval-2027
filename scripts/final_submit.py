# ruff: noqa: E501
"""Final submission, for dev or test. Frozen systems:

    S2 (default) = stacker(Qwen v1 + Gemma 4 31B + Gemini 3.8 Flash)
    S1 (fallback) = stacker(Qwen v1 + Gemma 4 31B)

An S2 run writes the S1 ZIP first, next to it (<out>_s1_fallback.zip). If Gemini is not
complete for every example, S2 is refused and S1 is submitted as a whole: the systems are
never mixed row by row.

The stacker (4 L2 LRs, C=0.3, standardized, on log P(1..5) + EV per judge; monotone
via cumulative min; label = 1 + #(q > 0.5)) is fit on TRAIN, or on TRAIN + DEV with
--fit-dev, and applied to the target split's judge outputs. Target labels are never
read: the target split is loaded with labels stripped and no metric is computed.

--fit-dev uses dev labels as training data. Only use it once the rules are checked
(organizers) and after the last dev-based check, since dev is then no longer held out.

    # judges first (GPU), e.g. for test:
    agentrisk judge --hf --config configs/judge_qwen27b.yaml --subset test
    agentrisk judge --hf --config configs/judge_gemma4_31b.yaml --subset test
    # then Gemini, in the notebook kernel: %run scripts/gemini_collect.py --hf --subset test
    python scripts/final_submit.py --hf --target test --out results/submissions/s2_test.zip
    # test released as a local file (no split column, no manifest):
    python scripts/final_submit.py --hf --test-dir data/test --target test --out ...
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
JUDGES = {
    "qwen": "qwen38_27b_awq_v1",
    "gemma": "gemma4_31b_qat_v1",
    "gemini": "gemini38_flash_colab_v1",
}
SYSTEMS = {"s1": ["qwen", "gemma"], "s2": ["qwen", "gemma", "gemini"]}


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
    ap.add_argument("--hf", action="store_true", help="train (and dev) from the pinned HF revision")
    ap.add_argument("--test-dir", type=Path, help="local folder with the unlabeled test file(s)")
    ap.add_argument("--target", choices=["dev", "test"], required=True)
    ap.add_argument(
        "--fit-dev", action="store_true", help="also fit the stacker on dev (labels used)"
    )
    ap.add_argument("--system", choices=list(SYSTEMS), default="s2")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.fit_dev and args.target == "dev":
        raise SystemExit("--fit-dev with --target dev would score dev in-sample")

    allx = _load(None, True) if args.hf else []
    if args.test_dir is not None:
        if args.target != "test":
            raise SystemExit("--test-dir only makes sense with --target test")
        allx = [e for e in allx if e.split != "test"] + _load(args.test_dir, False, "test")
    fit_splits = ["train", "dev"] if args.fit_dev else ["train"]
    by_split = {sp: select(allx, sp, allow_lockbox=sp == "dev") for sp in fit_splits}
    target = strip_labels(select(allx, args.target, allow_lockbox=args.target == "dev"))
    if not by_split["train"]:
        raise SystemExit("no train examples: pass --hf")
    if not target:
        raise SystemExit(f"no {args.target} examples in the loaded data")
    id_sets = {sp: {e.example_id for e in xs} for sp, xs in by_split.items()}
    id_sets[args.target] = {e.example_id for e in target}
    names = list(id_sets)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if n := len(id_sets[a] & id_sets[b]):
                # safe: predictions are read per split below, never merged by id
                print(f"WARNING: {n} example_ids shared by {a} and {b}; kept apart per split")

    fit = [e for sp in fit_splits for e in by_split[sp]]
    fit_ids = [e.example_id for e in fit]
    tgt_ids = [e.example_id for e in target]
    y = np.r_[np.array([e.risk_severity for e in fit]), np.zeros(len(tgt_ids), int)]
    tr = np.r_[np.ones(len(fit_ids), bool), np.zeros(len(tgt_ids), bool)]

    def block(name: str) -> np.ndarray:
        # one dict per split, so equal ids in different splits can never overwrite
        parts = [(sp, [e.example_id for e in by_split[sp]]) for sp in fit_splits]
        parts.append((args.target, tgt_ids))
        return np.vstack(
            [dists(read_predictions(Path(f"{J}{name}_{sp}.jsonl")), i, name, sp) for sp, i in parts]
        )

    def build(system: str, out: Path) -> np.ndarray:
        F = feats(*[block(JUDGES[j]) for j in SYSTEMS[system]])
        pred = fit_predict(F, None, y, tr, ~tr)
        write_submission(dict(zip(tgt_ids, pred.tolist(), strict=True)), tgt_ids, out)
        back = read_submission(out)
        assert len(back) == len(tgt_ids) and set(back.values()) <= {1, 2, 3, 4, 5}
        side = {
            "system": f"{system.upper()} stack({' + '.join(JUDGES[j] for j in SYSTEMS[system])})",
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
        return pred

    out = Path(args.out)
    if args.system == "s1":
        build("s1", out)
        return
    fallback = out.with_name(f"{out.stem}_s1_fallback.zip")
    out.unlink(missing_ok=True)  # a stale S2 ZIP must not survive a refused run
    s1 = build("s1", fallback)
    try:
        s2 = build("s2", out)
    except SystemExit as err:
        raise SystemExit(f"S2 NOT built: {err}. Finish Gemini, or submit {fallback}") from err
    print(f"S2 changes {int((s1 != s2).sum())} of {len(tgt_ids)} labels vs S1")


if __name__ == "__main__":
    main()
