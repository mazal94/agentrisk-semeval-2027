# ruff: noqa: E501
"""Label-free consistency check of the two dev submissions (dev labels are stripped and never used).

Rebuilds S0 (Qwen only) and S1 (Qwen + Gemma) dev predictions with BOTH code paths -
step 7's make_stack and final_submit's feats + fit_predict - and compares them with the
submitted ZIPs. Any mismatch means a pipeline bug, not a modelling result.

    python scripts/check_dev_zip_repro.py --hf
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5d_decoder_audit import make_stack  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step10_c2_compare import fit_predict  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.load import strip_labels  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.submit.write import read_submission, validate_predictions  # noqa: E402

J = "results/judges/"
NAMES = ["qwen38_27b_awq_v1", "gemma4_31b_qat_v1"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--s0", default="results/submissions/v1_stack_dev.zip")
    ap.add_argument("--s1", default="results/submissions/s1_dev.zip")
    args = ap.parse_args()
    allx = _load(None, args.hf)
    train = select(allx, "train")
    dev = strip_labels(select(allx, "dev", allow_lockbox=True))
    tr_ids, dv_ids = [e.example_id for e in train], [e.example_id for e in dev]
    y = np.array([e.risk_severity for e in train])
    Ds = []
    for n in NAMES:
        Pt, Pd = (
            read_predictions(Path(f"{J}{n}_train.jsonl")),
            read_predictions(Path(f"{J}{n}_dev.jsonl")),
        )
        D = np.array([Pt[i].dist for i in tr_ids] + [Pd[i].dist for i in dv_ids], float)
        Ds.append(D / D.sum(1, keepdims=True))
    tr = np.r_[np.ones(len(tr_ids), bool), np.zeros(len(dv_ids), bool)]
    yy = np.r_[y, np.zeros(len(dv_ids), int)]
    bad = 0
    for name, k, zp in (("S0", 1, args.s0), ("S1", 2, args.s1)):
        a = make_stack(Ds[:k])(None, yy, tr, ~tr)
        b = fit_predict(feats(*Ds[:k]), None, yy, tr, ~tr)
        if not Path(zp).exists():
            print(f"{name}: ZIP {zp} MISSING")
            bad += 1
            continue
        z = read_submission(Path(zp))
        validate_predictions(z, dv_ids)  # raises on missing/extra ids or non-int labels
        zz = np.array([z[i] for i in dv_ids], dtype=int)
        bad += (not np.array_equal(a, b)) + (not np.array_equal(a, zz))
        print(
            f"{name}: make_stack vs fit_predict identical {int((a == b).sum())}/{len(a)} | vs submitted ZIP {zp}: {int((a == zz).sum())}/{len(a)} identical"
        )
    s0 = make_stack(Ds[:1])(None, yy, tr, ~tr)
    s1 = make_stack(Ds)(None, yy, tr, ~tr)
    ch = s0 != s1
    print(
        f"S0 -> S1 changed predictions on dev: {int(ch.sum())}/{len(s0)} | transitions: "
        + ", ".join(
            f"{u}->{v}: {int(((s0 == u) & (s1 == v)).sum())}"
            for u in range(1, 6)
            for v in range(1, 6)
            if u != v and ((s0 == u) & (s1 == v)).any()
        )
    )
    if bad:
        raise SystemExit(f"FAILED: {bad} mismatch(es)")
    print("OK: both ZIPs reproduced exactly by both code paths")


if __name__ == "__main__":
    main()
