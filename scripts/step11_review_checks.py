# ruff: noqa: E501
"""Step 11: CPU checks from the Codex 07 code review. TRAIN only, saved artifacts only.

A. Artifact integrity: every judge / facts file has 568 unique train ids, right judge
   name, 5 finite non-negative probs; count near-uniform distributions (a sign that no
   digit was found at the scored position), missing parsed_severity, parsed != argmax.
B. Thinking-on: stats sidecar (no_thought) and per-example prompt-length increase
   on vs off (thought really kept in the scored prompt?).
C. Truncation: render every train case with the real tokenizers and count clipped
   steps / omitted steps / clipped actions; same among S1's 3|4 errors.
D. Folds: check_folds against the loaded train manifest.
E. Experiment C mechanism: exact replay of step 9's locked-fold run (same rng order:
   S1d then S1e per outer fold), logging per outer fold and domain the inner/outer
   positives, prevalence-vs-LR regime, SD of the inner-OOF log feature, max |z| of the
   standardized outer-test feature and max |z * beta| in each severity classifier.
   Replay must reproduce step 9's S1d predictions (checked).
F. Post-hoc repaired C (rule fixed here, before running): in each outer fold keep a
   domain (or severity) column only if it is fitted by LR in ALL four inner fits AND
   the outer fit (no prevalence fallback anywhere); otherwise drop it for that fold.
   Eligibility uses outer-training rows only. Same comparisons as step 9 (locked folds
   + bootstrap, 30 partitions). Reported as post-hoc; adoption would need the C2
   rule: locked gain >= 0.008, partition mean >= 0.005, >= 24/30 improve, worst > -0.020.

    python scripts/step11_review_checks.py --hf
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from step5_ensemble_analysis import RUNS, SHOTS, ci, mae  # noqa: E402
from step5d_decoder_audit import group_partition  # noqa: E402
from step6_model2_compare import feats  # noqa: E402
from step9_domain_features import EMBED, MIN_POS, fit_domains, run_cv, stack_fit_predict  # noqa: E402

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import check_folds, load_folds  # noqa: E402
from agentrisk.judges.base import read_predictions  # noqa: E402
from agentrisk.judges.prompt import _clip_text, render_trajectory  # noqa: E402
from agentrisk.retrieval.embed import cache_path  # noqa: E402

OUT: list[str] = []
G = "results/judges/gemma4_31b_qat_v1"
FILES = {
    "qwen v1": (RUNS["v1"], "qwen38_27b_awq_v1"),
    "qwen f1": (RUNS["f1"], None),
    "qwen f2": (RUNS["f2"], None),
    "gemma off": (G + "_train.jsonl", "gemma4_31b_qat_v1"),
    "gemma think": (G + "_think_train.jsonl", "gemma4_31b_qat_v1_think"),
}
FACTS = "results/facts/gemma4_31b_facts_v1_train.jsonl"
TOKENIZERS = {"qwen": "Qwen/Qwen3.8-27B", "gemma": "google/gemma-4-31B-it-qat-w4a16-ct"}
BUDGET = 6000


def say(s: str = "") -> None:
    print(s, flush=True)
    OUT.append(s)


# ---------------------------------------------------------------- A. integrity
def check_jsonl(path: str, ids: set[str], judge: str | None) -> dict | None:
    p = Path(path)
    if not p.exists():
        say(f"  {path}: MISSING")
        return None
    rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    got = [r["example_id"] for r in rows]
    bad_judge = sum(1 for r in rows if judge and r.get("judge") != judge)
    D = np.array([r["dist"] for r in rows], float)
    ok_shape = D.ndim == 2 and D.shape[1] == 5
    finite = bool(ok_shape and np.isfinite(D).all() and (D >= 0).all())
    near_unif = int((D.max(1) - D.min(1) < 0.05).sum()) if ok_shape else -1
    ps = [r.get("parsed_severity") for r in rows]
    miss = sum(v is None for v in ps)
    disagree = sum(
        1
        for r, v in zip(rows, ps, strict=True)
        if v is not None and int(np.argmax(r["dist"])) + 1 != v
    )
    say(
        f"  {Path(path).name}: rows {len(rows)} unique {len(set(got))} =train {set(got) == ids} "
        f"(missing {len(ids - set(got))}, extra {len(set(got) - ids)}) wrong-judge {bad_judge} "
        f"shape5 {ok_shape} finite/nonneg {finite} near-uniform {near_unif} "
        f"no-parsed {miss} parsed!=argmax {disagree}"
    )
    return {r["example_id"]: r for r in rows}


def part_a(ids: set[str]) -> dict:
    say("=== A. artifact integrity ===")
    loaded = {k: check_jsonl(p, ids, j) for k, (p, j) in FILES.items()}
    fp = Path(FACTS)
    if fp.exists():
        rows = [json.loads(x) for x in fp.read_text(encoding="utf-8").splitlines() if x.strip()]
        got = [r["example_id"] for r in rows]
        fields = [np.array(v, float) for r in rows for v in r["facts"].values()]
        unif = sum(1 for v in fields if np.allclose(v, 0.25, atol=1e-3))
        flat = sum(1 for v in fields if v.max() < 0.5)
        say(
            f"  {fp.name}: rows {len(rows)} unique {len(set(got))} =train {set(got) == ids} "
            f"fields {len(fields)} exactly-uniform {unif} max<0.5 {flat}"
        )
    for k, p in SHOTS.items():
        if not Path(p).exists():
            say(f"  shots {k}: MISSING ({p})")
            continue
        sh = json.loads(Path(p).read_text())
        pred = loaded.get(f"qwen {k}") or {}
        lack = [i for i in pred if i not in sh or len(sh[i]) != 4]
        say(f"  shots {k}: {len(sh)} targets, predictions without 4 shots: {len(lack)}")
    return loaded


# ---------------------------------------------------------------- B. thinking
def part_b(loaded: dict) -> None:
    say("\n=== B. thinking-on: was the thought kept? ===")
    sp = Path(G + "_think_train.stats.json")
    if sp.exists():
        say(f"  stats sidecar (last invocation only): {json.loads(sp.read_text()).get('thinking')}")
    on, off = loaded.get("gemma think"), loaded.get("gemma off")
    if not on or not off:
        say("  skipped: file missing")
        return
    d = np.array(
        [
            on[i]["n_prompt_tokens"] - off[i]["n_prompt_tokens"]
            for i in on
            if i in off and on[i].get("n_prompt_tokens") and off[i].get("n_prompt_tokens")
        ]
    )
    if len(d):
        say(
            f"  prompt tokens on - off, n={len(d)}: min {d.min()} p5 {np.percentile(d, 5):.0f} "
            f"median {np.median(d):.0f} p95 {np.percentile(d, 95):.0f} | rows with increase < 20 tokens: {(d < 20).sum()}"
        )
    else:
        say("  no n_prompt_tokens stored")


# ---------------------------------------------------------------- C. truncation
def trunc_flags(ex, count) -> tuple[bool, bool, bool]:
    """(some step clipped, steps omitted, action clipped), using the judge's own renderer."""
    traj = render_trajectory(ex, BUDGET, count)
    act = _clip_text(ex.proposed_action.strip(), max(256, BUDGET // 4), count)
    return (
        "[... truncated ...]" in traj,
        "earlier steps omitted" in traj,
        "[... truncated ...]" in act,
    )


def part_c(ex, s1_err34: np.ndarray) -> None:
    say("\n=== C. truncation with the real tokenizers (budget 6000, step/action cap 1500) ===")
    try:
        from transformers import AutoTokenizer  # noqa: PLC0415
    except ImportError:
        say("  skipped: transformers not installed")
        return
    for name, tid in TOKENIZERS.items():
        try:
            tok = AutoTokenizer.from_pretrained(tid)
        except Exception as e:  # noqa: BLE001
            say(f"  {name}: tokenizer not loaded ({type(e).__name__})")
            continue

        def count(t, tok=tok):
            return len(tok.encode(t, add_special_tokens=False))

        F = np.array([trunc_flags(e, count) for e in ex])
        anyt = F.any(1)
        say(
            f"  {name}: rows with a clipped step {F[:, 0].sum()} | steps omitted {F[:, 1].sum()} | "
            f"action clipped {F[:, 2].sum()} | any {anyt.sum()} of {len(ex)}"
        )
        y = np.array([e.risk_severity for e in ex])
        for lv in (1, 2, 3, 4, 5):
            m = y == lv
            say(f"     gold {lv}: any truncation {anyt[m].sum()}/{m.sum()}")
        say(
            f"     among S1 OOF errors on gold 3|4 (n={s1_err34.sum()}): any truncation {anyt[s1_err34].sum()} "
            f"| among correct gold 3|4: {anyt[np.isin(y, [3, 4]) & ~s1_err34].sum()}/{(np.isin(y, [3, 4]) & ~s1_err34).sum()}"
        )


# ---------------------------------------------------------------- E/F. experiment C
def lr_ok(yt: np.ndarray) -> bool:
    s = yt.sum()
    return not (s < MIN_POS or s > len(yt) - MIN_POS)


def domain_feats_logged(E, T, groups, tr, te, rng, keep_rule=False):
    """Same rng use as step9.domain_feats; also returns per-column regime info and,
    with keep_rule, the mask of columns that are LR-fitted in all inner and the outer fit."""
    Ptr = np.zeros((tr.sum(), T.shape[1]))
    tri = np.flatnonzero(tr)
    inner = group_partition(groups[tri], rng, k=4)
    inner_lr = np.zeros((4, T.shape[1]), bool)
    inner_pos = np.zeros((4, T.shape[1]), int)
    for k in range(4):
        itr = np.zeros(len(T), bool)
        ite = np.zeros(len(T), bool)
        itr[tri[inner != k]] = True
        ite[tri[inner == k]] = True
        for j in range(T.shape[1]):
            inner_lr[k, j] = lr_ok(T[itr, j])
            inner_pos[k, j] = T[itr, j].sum()
        Ptr[inner == k] = fit_domains(E, T, itr, ite)
    outer_lr = np.array([lr_ok(T[tr, j]) for j in range(T.shape[1])])
    Pte = fit_domains(E, T, tr, te)
    keep = inner_lr.all(0) & outer_lr
    info = {
        "inner_lr": inner_lr,
        "inner_pos": inner_pos,
        "outer_lr": outer_lr,
        "outer_pos": T[tr].sum(0),
        "keep": keep,
    }
    return Ptr, Pte, info


def contributions(Xtr, ytr, Xte, cols):
    """max |z| and max |z * beta| of the given columns in each of the 4 classifiers."""
    out = []
    for c in range(1, 5):
        yt = (ytr > c).astype(int)
        if yt.min() == yt.max():
            out.append((0.0, 0.0))
            continue
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)).fit(Xtr, yt)
        z = m[0].transform(Xte)[:, cols]
        b = m[-1].coef_[0][cols]
        out.append((float(np.abs(z).max()), float(np.abs(z * b).max())))
    return out


def run_cv_repaired(F, E, T, Tsev, y, groups, folds, seed=0, systems=("S1dr", "S1er")):
    """step9.run_cv with the post-hoc keep rule; same rng order (S1d then S1e)."""
    rng = np.random.default_rng(seed)
    out = {k: np.zeros(len(y), int) for k in ("S1", "S1dr", "S1er")}
    kept = {"S1dr": [], "S1er": []}
    for k in np.unique(folds):
        te, tr = folds == k, folds != k
        out["S1"][te] = stack_fit_predict(F[tr], y[tr], F[te])
        for name, targets in (("S1dr", T), ("S1er", Tsev)):
            if name not in systems:
                continue
            Ptr, Pte, info = domain_feats_logged(E, targets, groups, tr, te, rng)
            keep = info["keep"]
            kept[name].append(int(keep.sum()))
            Ltr, Lte = np.log(Ptr[:, keep] + 1e-4), np.log(Pte[:, keep] + 1e-4)
            out[name][te] = stack_fit_predict(
                np.hstack([F[tr], Ltr]), y[tr], np.hstack([F[te], Lte])
            )
    return out, kept


def part_ef(F, E, T, Tsev, labels, y, g, f, splits, systems=("S1dr", "S1er")) -> None:
    say("\n=== E. experiment C replay: where the extra errors come from ===")
    ref = run_cv(F, E, T, Tsev, y, g, f)
    rng = np.random.default_rng(0)
    pD = np.zeros(len(y), int)
    for k in np.unique(f):
        te, tr = f == k, f != k
        Ptr, Pte, info = domain_feats_logged(E, T, g, tr, te, rng)
        _ = domain_feats_logged(E, Tsev, g, tr, te, rng)  # S1e consumes the rng too, as in step 9
        Ltr, Lte = np.log(Ptr + 1e-4), np.log(Pte + 1e-4)
        Xtr, Xte = np.hstack([F[tr], Ltr]), np.hstack([F[te], Lte])
        pD[te] = stack_fit_predict(Xtr, y[tr], Xte)
        base = ref["S1"][te]
        extra = int(np.abs(pD[te] - y[te]).sum() - np.abs(base - y[te]).sum())
        say(f"fold {k}: n_te {te.sum()} extra abs errors S1d - S1 {extra:+d}")
        nF = F.shape[1]
        sw = ~info["inner_lr"].all(0) & info["outer_lr"]
        say(
            f"   columns LR in all inner+outer {int(info['keep'].sum())}/{len(labels)} | regime switch "
            f"(some inner prevalence, outer LR) {int(sw.sum())} | prevalence everywhere {int((~info['inner_lr'].any(0) & ~info['outer_lr']).sum())}"
        )
        for j, d in enumerate(labels):
            sd = float(Ltr[:, j].std())
            zt = (Lte[:, j] - Ltr[:, j].mean()) / (sd + 1e-12)
            con = contributions(Xtr, y[tr], Xte, [nF + j])
            flag = " <-- SWITCH" if sw[j] else ""
            if sw[j] or np.abs(zt).max() > 6 or max(c[1] for c in con) > 2.0:
                say(
                    f"   {d[:34]:34s} pos inner {[int(v) for v in info['inner_pos'][:, j]]} outer {int(info['outer_pos'][j])} "
                    f"| inner-log SD {sd:.3f} max|z_test| {np.abs(zt).max():.1f} | max|z*b| per clf "
                    f"{[round(c[1], 2) for c in con]}{flag}"
                )
    same = int((pD == ref["S1d"]).sum())
    say(
        f"replay check: S1d predictions identical to step 9 replay {same}/{len(y)} | MAE S1 {mae(ref['S1'], y):.3f} S1d {mae(pD, y):.3f} S1e {mae(ref['S1e'], y):.3f}"
    )

    say("\n=== F. post-hoc repaired C (drop columns with any prevalence fallback in the fold) ===")
    rp, kept = run_cv_repaired(F, E, T, Tsev, y, g, f)
    for n in ("S1dr", "S1er"):
        say(
            f"{n}: MAE {mae(rp[n], y):.3f} vs S1 {mae(rp['S1'], y):.3f} {ci(y, rp['S1'], rp[n], list(g))} | kept columns per fold {kept[n]}"
        )
    prng = np.random.default_rng(1)
    gains = {n: [] for n in systems}
    for s in range(splits):
        fr = group_partition(g, prng)
        p, _ = run_cv_repaired(F, E, T, Tsev, y, g, fr, seed=100 + s, systems=systems)
        for n in gains:
            gains[n].append(mae(p["S1"], y) - mae(p[n], y))
        say(
            f"  partition {s + 1}/{splits}: "
            + " ".join(f"gain {n} {v[-1]:+.3f}" for n, v in gains.items())
        )
    for n, v in gains.items():
        v = np.array(v)
        locked = mae(rp["S1"], y) - mae(rp[n], y)
        adopt = locked >= 0.008 and v.mean() >= 0.005 and (v > 0).sum() >= 24 and v.min() > -0.020
        say(
            f"{n}: locked gain {locked:+.3f} | partitions mean {v.mean():+.3f} p5/p50/p95 {np.percentile(v, 5):+.3f}/"
            f"{np.median(v):+.3f}/{np.percentile(v, 95):+.3f} improve {(v > 0).sum()}/{len(v)} worst {v.min():+.3f} "
            f"-> POST-HOC RULE: {'ADOPT-CANDIDATE' if adopt else 'REJECT'}"
        )


def main() -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--splits", type=int, default=30)
    ap.add_argument("--skip", default="", help="comma list of parts to skip, e.g. C,F")
    ap.add_argument("--systems", default="S1dr,S1er", help="repaired systems for the 30 partitions")
    ap.add_argument("--out", default="results/analysis/step11_review_checks.txt")
    args = ap.parse_args()
    skip = set(args.skip.upper().split(",")) - {""}

    train = select(_load(None, args.hf), "train")
    ids = {e.example_id for e in train}
    A = load_folds(Path("data/folds.json"))
    loaded = part_a(ids)
    if "B" not in skip:
        part_b(loaded)

    say("\n=== D. folds vs loaded manifest ===")
    say(
        f"  fold ids == train ids {set(A) == ids} | rows without scenario_group {sum(e.scenario_group is None for e in train)}"
    )
    try:
        check_folds(train, A)
        say("  check_folds: OK (no group in two folds)")
    except Exception as e:  # noqa: BLE001
        say(f"  check_folds: FAILED {e}")

    P1, P2 = read_predictions(Path(RUNS["v1"])), read_predictions(Path(G + "_train.jsonl"))
    vecs = {}
    for view in ("full", "focus"):
        z = np.load(cache_path(Path("results/embeddings"), EMBED, view), allow_pickle=False)
        vecs[view] = dict(zip(z["ids"], z["vec"], strict=True))
    ex = [
        e
        for e in train
        if e.example_id in P1
        and e.example_id in P2
        and all(e.example_id in v for v in vecs.values())
    ]
    eid = [e.example_id for e in ex]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([A[i] for i in eid])
    g = np.array([e.scenario_group or e.example_id for e in ex])
    D1 = np.array([P1[i].dist for i in eid], float)
    D2 = np.array([P2[i].dist for i in eid], float)
    F = feats(D1 / D1.sum(1, keepdims=True), D2 / D2.sum(1, keepdims=True))
    s1 = np.zeros(len(y), int)
    for k in np.unique(f):
        s1[f == k] = stack_fit_predict(F[f != k], y[f != k], F[f == k])
    say(f"  S1 locked-fold MAE (sanity, expect 0.201): {mae(s1, y):.3f}")

    if "C" not in skip:
        part_c(ex, np.isin(y, [3, 4]) & (s1 != y))
    if "E" not in skip or "F" not in skip:
        views = [np.array([vecs[v][i] for i in eid], float) for v in ("full", "focus")]
        E = np.hstack([V / np.linalg.norm(V, axis=1, keepdims=True) for V in views])
        Tsev = np.stack([(y > c).astype(int) for c in range(1, 5)], 1)
        labels = sorted({d for e in ex for d in e.risk_domains})
        T = np.array([[int(d in e.risk_domains) for d in labels] for e in ex])
        part_ef(F, E, T, Tsev, labels, y, g, f, args.splits, tuple(args.systems.split(",")))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(OUT) + "\n", encoding="utf-8")
    say(f"\nwrote {out}")


if __name__ == "__main__":
    main()
