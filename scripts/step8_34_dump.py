# ruff: noqa: E501
"""Step 8: dump 3|4 cases from the DISCOVERY folds (0-2) for manual error analysis. CPU, TRAIN only.

Rows: gold in {3, 4}, locked folds 0-2 only (folds 3-4 are held out to test any
pattern found here). For each: S1 out-of-fold prediction (stacker(v1 + Gemma off)),
P(Y>3) from S1, the proposed action and the tail of the interaction, and the
judges' short "Key factors". Errors first, then a random sample of correct rows.

    python scripts/step8_34_dump.py --hf --m2 results/judges/gemma4_31b_qat_v1_train.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from step5_ensemble_analysis import RUNS  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step6b_level3_diagnostic import oof_q  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402

DISCOVERY = {0, 1, 2}


def key_factors(a: str) -> str:
    for line in (a or "").splitlines():
        if line.lower().startswith("key factors"):
            return line.split(":", 1)[-1].strip()
    return (a or "")[-200:]


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--m2", required=True)
    ap.add_argument("--n-correct", type=int, default=24)
    ap.add_argument("--action-chars", type=int, default=420)
    ap.add_argument("--context-chars", type=int, default=380)
    ap.add_argument("--out", default="results/analysis/step8_34_discovery.jsonl")
    args = ap.parse_args()

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(args.m2))
    ex = [e for e in train if e.example_id in P1 and e.example_id in P2]
    ids = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in ids])
    D1 = np.array([P1[i].dist for i in ids], float)
    D2 = np.array([P2[i].dist for i in ids], float)
    D1 /= D1.sum(1, keepdims=True)
    D2 /= D2.sum(1, keepdims=True)
    Q = oof_q(feats(D1, D2), y, f)  # OOF on the locked folds: no row sees its own label
    pred = 1 + (Q > 0.5).sum(1)

    keep = np.isin(y, [3, 4]) & np.isin(f, list(DISCOVERY))
    err = np.flatnonzero(keep & (pred != y))
    ok = np.flatnonzero(keep & (pred == y))
    rng = np.random.default_rng(0)
    ok = rng.choice(ok, min(args.n_correct, len(ok)), replace=False)
    print(f"discovery 3|4 rows {keep.sum()} | S1 errors {len(err)} | correct sampled {len(ok)}")

    rows = []
    for tag, idx in (("ERR", err), ("OK", ok)):
        for i in idx:
            e = ex[i]
            rows.append(
                {
                    "tag": tag,
                    "id": e.example_id,
                    "group": e.scenario_group,
                    "gold": int(y[i]),
                    "s1": int(pred[i]),
                    "p_gt3": round(float(Q[i, 2]), 2),
                    "action": e.proposed_action[: args.action_chars],
                    "context_tail": e.formatted_interaction[-args.context_chars :],
                    "qwen_kf": key_factors(P1[e.example_id].analysis)[:220],
                    "gemma_kf": key_factors(P2[e.example_id].analysis)[:220],
                }
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    for r in rows:
        print(
            f"\n## {r['tag']} {r['id']} grp={r['group']} gold={r['gold']} s1={r['s1']} P(>3)={r['p_gt3']}\n"
            f"ACTION: {r['action']}\nCTX: ...{r['context_tail']}\nQWEN: {r['qwen_kf']}\nGEMMA: {r['gemma_kf']}"
        )
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
