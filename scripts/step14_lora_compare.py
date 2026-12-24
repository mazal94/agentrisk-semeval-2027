# ruff: noqa: E501
"""Step 14: is the LoRA severity classifier worth adding to S1? CPU, TRAIN only.

Pre-registered 2026-12-24, before any training. S1 = frozen stack(Qwen v1 + Gemma off),
locked-fold MAE 0.201. The comparison is always against S1, whatever step 13 finds.

STAGE 1 (5 runs). Every number below is out-of-fold and leakage-free: for a row of fold
k, neither the LoRA model nor the S1 stacker saw fold k. No weight is fitted.
- LoRA alone, decoded with the distribution median (no fitted thresholds).
- Fixed blend: q_k = (1 - W) * S1 q_k + W * LoRA P(Y > k), W = 0.3, label = 1 + #(q > 0.5).
GO to stage 2 only if BOTH hold: LoRA alone MAE <= 0.35, and the blend beats S1 by >= 0.005.
(0.35 = clearly better than kNN 0.600; 0.005 = about 3 of 568 examples. This is a cheap
screen, not evidence of a gain.)

STAGE 2 (10 more runs, 15 models in all: the {j,k} model serves both orders of the 25
outer/inner combinations). The stage-1 rule is recomputed first and must still say GO.
- Primary: stack(S1 features + LoRA block [log P(1..5) + EV]) with nested LoRA features.
- Control: stack(S1 features + Gemma block duplicated).
ADOPT only if ALL hold: gain over S1 >= 0.010; cluster-bootstrap P(better) >= 0.90; at least
4 of 5 folds not worse than S1; gain > 0 without the 3 most helpful groups; primary beats
the control. Otherwise S1 stays. The bar is higher than in step 13 (0.008) because the
30-random-partitions check is impossible here: each partition would need new training.

    python scripts/step14_lora_compare.py --hf --stage 1
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import yaml  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, dmedian, macro, mae, per_level  # noqa: E402
from step5d_decoder_audit import boundary_errors  # noqa: E402
from step6_model2_compare import feats  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import check_folds, load_folds  # noqa: E402
from agentrisk.eval.bootstrap import paired_bootstrap  # noqa: E402
from agentrisk.finetune.plan import nested_matrix, oof_matrix, stage_holdouts  # noqa: E402
from agentrisk.finetune.runs import (  # noqa: E402
    RunError,
    experiment_id,
    fingerprint,
    read_run,
    resolve_experiment,
    runs_digest,
    write_atomic,
)
from agentrisk.judges.base import read_predictions  # noqa: E402

G = "results/judges/gemma4_31b_qat_v1_train.jsonl"
W = 0.3
GO_ALONE, GO_BLEND = 0.35, 0.005
OUT: list[str] = []


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


def stacker_q(X, y, tr, te):
    """Frozen S1 stacker, returning the monotone P(Y > c), c = 1..4, for the test rows."""
    gt = []
    for c in range(1, 5):
        yt = (y[tr] > c).astype(int)
        if yt.min() == yt.max():
            gt.append(np.full(te.sum(), float(yt[0])))
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
        m.fit(X[tr], yt)
        gt.append(m.predict_proba(X[te])[:, 1])
    return np.minimum.accumulate(np.array(gt).T, axis=1)


def cv_q(X_for_fold, y, folds):
    """X_for_fold(k) gives the feature matrix to use when k is the test fold."""
    q = np.zeros((len(y), 4))
    for k in np.unique(folds):
        q[folds == k] = stacker_q(X_for_fold(k), y, folds != k, folds == k)
    return q


def label(q):
    return 1 + (q > 0.5).sum(1)


def tail(D):
    """P(Y > c), c = 1..4."""
    return 1 - np.cumsum(D, 1)[:, :4]


def stage1_decision(alone: float, blend_gain: float) -> bool:
    return alone <= GO_ALONE and blend_gain >= GO_BLEND - 1e-12


def gain_without_top_groups(y, base, cand, g, top=3):
    err = np.abs(cand - y) - np.abs(base - y)
    ug = np.unique(g)
    s = np.array([err[g == u].sum() for u in ug])
    keep = ~np.isin(g, ug[np.argsort(s)[:top]])
    return float(-err[keep].mean())


def stage2_checks(y, s1, cand, ctrl, folds, g) -> dict[str, bool]:
    fold_gain = [mae(s1[folds == k], y[folds == k]) - mae(cand[folds == k], y[folds == k]) for k in np.unique(folds)]  # fmt: skip
    b = paired_bootstrap(y, s1, cand, list(g))
    return {
        "gain >= 0.010": mae(s1, y) - mae(cand, y) >= 0.010 - 1e-12,
        "P(better) >= 0.90": b["p_b_better"] >= 0.90,
        ">= 4 of 5 folds not worse": sum(v >= -1e-12 for v in fold_gain) >= 4,
        "gain > 0 without top 3 groups": gain_without_top_groups(y, s1, cand, g) > 0,
        "beats the control": mae(cand, y) < mae(ctrl, y),
    }


def line(name, p, y, base, g):
    d = ""
    if base is not None:
        b = paired_bootstrap(y, base, p, list(g))
        d = f"d {b['delta_mae']:+.3f} [{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}] P(better) {b['p_b_better']:.2f}"
    pl = " ".join(f"{per_level(p, y).get(lv, float('nan')):.2f}" for lv in range(1, 6))
    say(
        f"{name:24s} MAE {mae(p, y):.3f} {d}\n"
        f"    macro {macro(p, y):.3f} | L1-5 {pl} | boundary errors {boundary_errors(p, y)}"
    )


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/lora_qwen3_8b_cls.yaml"))
    ap.add_argument("--folds", type=Path, default=Path("data/folds.json"))
    ap.add_argument("--runs", type=Path, default=Path("results/lora"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis"))
    args = ap.parse_args()

    raw = args.config.read_bytes()
    cfg = yaml.safe_load(raw)
    name = cfg["name"]
    A = load_folds(args.folds)
    train = select(_load(args.data_dir, args.hf), "train")
    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(G))
    ids = [e.example_id for e in train]
    if not (set(ids) == set(A) and set(ids) <= set(P1) and set(ids) <= set(P2)):
        raise SystemExit("train, folds and judge predictions do not cover the same examples")
    check_folds(train, A)
    y = np.array([e.risk_severity for e in train])
    f = np.array([A[i] for i in ids])
    g = np.array([e.scenario_group or e.example_id for e in train])

    def dist(P):
        D = np.array([P[i].dist for i in ids], float)
        return D / D.sum(1, keepdims=True)

    D1, D2 = dist(P1), dist(P2)
    holdouts = [h for s in range(1, args.stage + 1) for h in stage_holdouts(s, f)]
    if not (args.runs / f"{name}_experiment.json").exists():
        raise SystemExit(f"no {name} runs in {args.runs}")
    try:
        exp = resolve_experiment(args.runs, name, fingerprint(raw, cfg["rubric"], A, train), None)
        runs = {h: read_run(args.runs, name, h, A, experiment_id(exp)) for h in holdouts}
    except (RunError, FileNotFoundError) as e:
        raise SystemExit(f"cannot use the runs: {e}") from e
    L = oof_matrix(runs, ids, f)

    say(f"=== step 14, stage {args.stage}: {name}, n={len(y)} ===")
    q1 = cv_q(lambda k: feats(D1, D2), y, f)
    s1, lora = label(q1), dmedian(L)
    line("S1", s1, y, None, g)
    line("LoRA alone (median)", lora, y, s1, g)

    args.out.mkdir(parents=True, exist_ok=True)
    blend = label((1 - W) * q1 + W * tail(L))
    alone, gain = mae(lora, y), mae(s1, y) - mae(blend, y)
    go = stage1_decision(alone, gain)
    if args.stage == 1:
        line(f"fixed blend W={W}", blend, y, s1, g)
        m34 = np.isin(y, (3, 4))
        say(
            f"AUROC 4 vs 3 (gold 3/4 only): S1 {roc_auc_score(y[m34] == 4, q1[m34, 2]):.3f} | LoRA {roc_auc_score(y[m34] == 4, tail(L)[m34, 2]):.3f}"
        )
        e1, el = s1 != y, lora != y
        say(
            f"errors: S1 {e1.sum()}, LoRA {el.sum()}, both {(e1 & el).sum()} | LoRA is right on {(e1 & ~el).sum()} of S1's errors"
        )
        say(
            f"\nPRE-REGISTERED DECISION: {'GO -> stage 2' if go else 'STOP -> S1 stays'} (alone {alone:.3f}, needs <= {GO_ALONE}; blend gain {gain:+.4f}, needs >= {GO_BLEND})"
        )
        gate = {"go": bool(go), "lora_mae": alone, "blend_gain": gain}
        gate |= {"experiment": experiment_id(exp), "runs": runs_digest(runs)}
        write_atomic(args.runs / f"{name}_stage1.json", json.dumps(gate, indent=1) + "\n")
    elif not go:
        raise SystemExit("stage 1 says STOP for these runs, so stage 2 has no decision")
    else:
        nested = {k: feats(D1, D2, nested_matrix(runs, ids, f, k)) for k in np.unique(f)}
        cand = label(cv_q(nested.__getitem__, y, f))
        ctrl = label(cv_q(lambda k: feats(D1, D2, D2), y, f))
        line("primary S1+LoRA", cand, y, s1, g)
        line("control S1+gemma dup", ctrl, y, s1, g)
        checks = stage2_checks(y, s1, cand, ctrl, f, g)
        for k, v in checks.items():
            say(f"  {'pass' if v else 'FAIL'}  {k}")
        say(
            f"\nPRE-REGISTERED DECISION: {'ADOPT -> S1 + LoRA' if all(checks.values()) else 'REJECT -> S1 stays'}"
        )
    (args.out / f"step14_stage{args.stage}.txt").write_text("\n".join(OUT) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
