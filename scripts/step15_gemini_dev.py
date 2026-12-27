# ruff: noqa: E501
"""Step 15b: partitions for the full Gemini block, and dev ZIPs with Gemini. CPU.

Decided by the user on 2026-12-26, AFTER the pre-registered step 15 run said REJECT, so
whatever comes out of this is post-hoc. The stackers are fitted on TRAIN only. Dev labels
are stripped and no dev metric is computed here; Codabench gives the only dev score.

    python scripts/step15_gemini_dev.py --hf
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_ensemble_analysis import mae  # noqa: E402
from step5d_decoder_audit import group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step15_gemini_compare import above, cv, fit_predict  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.load import strip_labels  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.submit.write import read_submission, write_submission  # noqa: E402

J = Path("results/judges")
NAMES = ("qwen38_27b_awq_v1", "gemma4_31b_qat_v1", "gemini38_flash_colab_v1")


def dists(name: str, split: str, ids: list[str]) -> np.ndarray:
    P = read_predictions(J / f"{name}_{split}.jsonl")
    if missing := [i for i in ids if i not in P]:
        raise SystemExit(f"{name} {split}: {len(missing)} ids missing, e.g. {missing[:3]}")
    D = np.array([P[i].dist for i in ids], float)
    return D / D.sum(1, keepdims=True)


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--out", type=Path, default=Path("results/submissions"))
    args = ap.parse_args()
    allx = _load(args.data_dir, args.hf)
    train = select(allx, "train")
    dev = strip_labels(select(allx, "dev", allow_lockbox=True))
    tr_ids, dv_ids = [e.example_id for e in train], [e.example_id for e in dev]
    y = np.array([e.risk_severity for e in train])
    g = np.array([e.scenario_group or e.example_id for e in train])
    T = [dists(n, "train", tr_ids) for n in NAMES]

    print(f"=== full block, the same {args.splits} grouped partitions as step 15 ===")
    rng, gains = np.random.default_rng(15), []
    for _ in range(args.splits):
        fr = group_partition(g, rng)
        gains.append(mae(cv(feats(*T[:2]), None, y, fr), y) - mae(cv(feats(*T), None, y, fr), y))
    v = np.array(gains)
    print(
        f"gain mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/{np.median(v):+.3f}/"
        f"{np.percentile(v, 95):+.3f} improve {(v > 0).sum()}/{len(v)} worst {v.min():+.3f}"
    )

    D = [np.vstack([t, dists(n, "dev", dv_ids)]) for n, t in zip(NAMES, T, strict=True)]
    is_tr = np.r_[np.ones(len(tr_ids), bool), np.zeros(len(dv_ids), bool)]
    yy = np.r_[y, np.zeros(len(dv_ids), int)]  # dev slots are placeholders, never fitted on
    S1 = feats(*D[:2])
    pred = {
        "s1": fit_predict(S1, None, yy, is_tr, ~is_tr),
        "s1_gemini_boundary": fit_predict(S1, above(D[2]), yy, is_tr, ~is_tr),
        "s1_gemini_full": fit_predict(feats(*D), None, yy, is_tr, ~is_tr),
    }
    old = args.out / "s1_dev.zip"
    if old.exists():
        prev = read_submission(old)
        same = sum(prev[i] == p for i, p in zip(dv_ids, pred["s1"].tolist(), strict=True))
        print(f"S1 rebuilt here vs the submitted ZIP: {same}/{len(dv_ids)} equal")
        if same != len(dv_ids):
            raise SystemExit("S1 is not reproduced: fix this before submitting anything")
    for name in ("s1_gemini_boundary", "s1_gemini_full"):
        p = pred[name]
        path = args.out / f"{name}_dev.zip"
        write_submission(dict(zip(dv_ids, p.tolist(), strict=True)), dv_ids, path)
        assert read_submission(path) == dict(zip(dv_ids, p.tolist(), strict=True))
        info = {
            "zip": str(path),
            "n": len(p),
            "pred_counts": {int(k): int((p == k).sum()) for k in range(1, 6)},
            "changed_vs_s1": int((p != pred["s1"]).sum()),
        }
        path.with_suffix(".json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(json.dumps(info))


if __name__ == "__main__":
    main()
