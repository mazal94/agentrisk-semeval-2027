# ruff: noqa: E501
"""Final submission, for dev or test. Frozen systems:

    S2 (default) = stacker(Qwen v1 + Gemma 4 31B + Gemini 3.8 Flash)
    S1 (fallback) = stacker(Qwen v1 + Gemma 4 31B)

    MEAN          = per example, the mean of the P(Y>k) of S1 and S2, then the same > 0.5 rule

An S2 run writes three ZIPs: S1 first (<out>_s1_fallback.zip), then S2 (<out>) and MEAN
(<out>_mean.zip). If Gemini is not complete for every example, S2 and MEAN are refused and
S1 is submitted as a whole: rows are never taken from different systems. Every example is
decided on its own; nothing is fitted on, or calibrated to, the target rows.

If the best of three submissions counts, submit S1, MEAN, S2, in this order.

The stacker (4 L2 LRs, C=0.3, standardized, on log P(1..5) + EV per judge; monotone
via cumulative min; label = 1 + #(q > 0.5)) is fit on TRAIN, or on TRAIN + DEV with
--fit-dev, and applied to the target split's judge outputs. Target labels are never
read: the target split is loaded with labels stripped and no metric is computed.

--fit-dev uses dev labels as training data. Only use it once the rules are checked
(organizers) and after the last dev-based check, since dev is then no longer held out.

    pip install -e ".[hf,gpu]" -c constraints-testday.txt
    # data/test holds only the released test file; judges first (GPU):
    agentrisk judge --data-dir data/test --config configs/judge_qwen27b.yaml --subset test
    agentrisk judge --data-dir data/test --config configs/judge_gemma4_31b.yaml --subset test
    # S1 now, before Gemini, so that a complete submission exists early:
    python scripts/final_submit.py --hf --test-dir data/test --target test --system s1 --out ...
    # then Gemini, in the notebook kernel: %run scripts/gemini_collect.py ...
    python scripts/final_submit.py --hf --test-dir data/test --target test --out ...
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step6_model2_compare import feats  # noqa: E402
from step10_c2_compare import fit_q  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.load import load_test_dir, strip_labels  # noqa: E402
from agentrisk.data.schema import Example  # noqa: E402
from agentrisk.judges.base import check_inputs, read_predictions  # noqa: E402
from agentrisk.submit.write import read_submission, write_submission  # noqa: E402

J = "results/judges/"
JUDGES = {
    "qwen": "qwen38_27b_awq_v1",
    "gemma": "gemma4_31b_qat_v1",
    "gemini": "gemini38_flash_colab_v1",
}
N_TRAIN = 568
SYSTEMS = {"s1": ["qwen", "gemma"], "s2": ["qwen", "gemma", "gemini"]}


def dists(path: Path, examples: list[Example], name: str, split: str) -> np.ndarray:
    """P(1..5) per example, after checking that the file is this judge's and complete."""
    preds, ids = read_predictions(path), [e.example_id for e in examples]
    missing = [i for i in ids if i not in preds]
    if missing:
        raise SystemExit(
            f"{name}: {len(missing)} {split} ids have no judge output, e.g. {missing[:3]}"
        )
    if wrong := {preds[i].judge for i in ids} - {name}:
        raise SystemExit(f"{path} holds answers of another judge: {sorted(wrong)}")
    check_inputs(preds, examples, str(path), required=split == "test")
    if any(len(preds[i].dist) != 5 for i in ids):
        raise SystemExit(f"{path}: a distribution without 5 levels")
    D = np.array([preds[i].dist for i in ids], float)
    if not np.isfinite(D).all() or (D < 0).any() or (np.abs(D.sum(1) - 1) > 1e-3).any():
        raise SystemExit(f"{path}: invalid distributions")
    if n := int((np.ptp(D, axis=1) < 1e-9).sum()):
        print(f"WARNING: {path}: {n} uniform rows, where the judge gave no level")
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

    if args.test_dir is not None and args.target != "test":
        raise SystemExit("--test-dir only makes sense with --target test")
    if args.test_dir is None and args.target == "test":
        raise SystemExit("--target test needs --test-dir")
    allx = _load(None, True) if args.hf else []  # test rows never enter this list
    fit_splits = ["train", "dev"] if args.fit_dev else ["train"]
    by_split = {sp: select(allx, sp, allow_lockbox=sp == "dev") for sp in fit_splits}
    if args.target == "test":
        target = load_test_dir(args.test_dir)
    else:
        target = strip_labels(select(allx, "dev", allow_lockbox=True))
    if len(by_split["train"]) != N_TRAIN:
        raise SystemExit(f"{len(by_split['train'])} train examples, not {N_TRAIN}: pass --hf")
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
        parts = [*((sp, by_split[sp]) for sp in fit_splits), (args.target, target)]
        return np.vstack([dists(Path(f"{J}{name}_{sp}.jsonl"), xs, name, sp) for sp, xs in parts])

    def stack(system: str) -> np.ndarray:
        return fit_q(feats(*[block(JUDGES[j]) for j in SYSTEMS[system]]), None, y, tr, ~tr)

    def write(system: str, q: np.ndarray, out: Path) -> np.ndarray:
        used = SYSTEMS["s2" if system == "mean" else system]
        what = " + ".join(JUDGES[j] for j in used)
        pred = 1 + (q > 0.5).sum(1)
        labels = dict(zip(tgt_ids, pred.tolist(), strict=True))
        tmp = out.with_suffix(".tmp")  # a ZIP gets its final name only once it reads back right
        write_submission(labels, tgt_ids, tmp)
        if read_submission(tmp) != labels:
            raise SystemExit(f"{tmp} does not read back as written")
        side = {
            "system": f"MEAN of S1 and S2 ({what})"
            if system == "mean"
            else f"{system.upper()} stack({what})",
            "fit_rows": len(fit_ids),
            "fit_dev": args.fit_dev,
            "target": args.target,
            "n_target": len(tgt_ids),
            "pred_counts": {
                int(k): int(v) for k, v in zip(*np.unique(pred, return_counts=True), strict=True)
            },
            "judge_files_sha256": {
                f"{JUDGES[j]}_{sp}": hashlib.sha256(
                    Path(f"{J}{JUDGES[j]}_{sp}.jsonl").read_bytes()
                ).hexdigest()
                for j in used
                for sp in [*fit_splits, args.target]
            },
            "zip": str(out),
        }
        out.with_suffix(".json").write_text(json.dumps(side, indent=1), encoding="utf-8")
        tmp.replace(out)
        print(json.dumps(side, indent=1))
        return pred

    out = Path(args.out)
    fallback = out.with_name(f"{out.stem}_s1_fallback.zip")
    mean = out.with_name(f"{out.stem}_mean.zip")
    for old in (out, fallback, mean):  # nothing from an earlier run may survive a refused one
        old.unlink(missing_ok=True)
        old.with_suffix(".json").unlink(missing_ok=True)
    if args.system == "s1":
        write("s1", stack("s1"), out)
        return
    q1 = stack("s1")
    s1 = write("s1", q1, fallback)
    try:
        q2 = stack("s2")
        s2 = write("s2", q2, out)
        avg = write("mean", (q1 + q2) / 2, mean)
    except (SystemExit, ValueError) as err:
        raise SystemExit(f"S2 NOT built: {err}. Finish Gemini, or submit {fallback}") from err
    for name, p in (("S2", s2), ("MEAN", avg)):
        print(f"{name} changes {int((s1 != p).sum())} of {len(tgt_ids)} labels vs S1")


if __name__ == "__main__":
    main()
