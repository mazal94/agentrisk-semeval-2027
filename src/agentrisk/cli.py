"""Command line entry point: `agentrisk <command>`.

Data source: either `--data-dir` with local files exported from Hugging Face
(`train.json[l]`, `dev.json[l]`, `split_manifest.jsonl`), or `--hf` to download.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import typer
import yaml

from agentrisk.baselines.simple import knn_scores, median_baseline
from agentrisk.data.folds import iter_folds, load_folds, make_folds, save_folds
from agentrisk.data.load import load_hf, load_local, load_test_dir, select, strip_labels
from agentrisk.data.schema import Example
from agentrisk.eval.bootstrap import paired_bootstrap
from agentrisk.eval.metrics import apply_thresholds, fit_thresholds, report
from agentrisk.paths import repo_root
from agentrisk.submit.write import write_submission

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _cfg() -> dict:
    return yaml.safe_load((repo_root() / "configs" / "data.yaml").read_text())


def _load(data_dir: Path | None, hf: bool, default_split: str | None = None) -> list[Example]:
    if hf:
        c = _cfg()
        return load_hf(c["hf_repo"], c["hf_revision"])
    if data_dir is None:
        raise typer.BadParameter("Pass --data-dir or --hf")
    files = sorted(
        p
        for p in data_dir.iterdir()
        if p.suffix in {".json", ".jsonl"} and "manifest" not in p.name
    )
    manifest = next((p for p in data_dir.iterdir() if "manifest" in p.name), None)
    return load_local(files, manifest, default_split)


DataDir = typer.Option(None, help="Folder with exported data files")
Hf = typer.Option(False, help="Download from Hugging Face")


@app.command()
def folds(
    data_dir: Path | None = DataDir, hf: bool = Hf, out: Path = Path("data/folds.json")
) -> None:
    """Build grouped, stratified folds on TRAIN and save them."""
    c = _cfg()
    train = select(_load(data_dir, hf), "train")
    a = make_folds(train, c["n_folds"], c["fold_seed"])
    save_folds(
        a,
        out,
        {
            "n_folds": c["n_folds"],
            "seed": c["fold_seed"],
            "hf_revision": c["hf_revision"],
            "n_examples": len(train),
        },
    )
    sizes = np.bincount(list(a.values()))
    typer.echo(f"wrote {out}: fold sizes {sizes.tolist()}")


@app.command()
def eda(data_dir: Path | None = DataDir, hf: bool = Hf, out: Path = Path("results/eda.md")) -> None:
    """Targeted EDA report on TRAIN only."""
    from agentrisk.analysis.eda import report_markdown  # noqa: PLC0415

    ex = _load(data_dir, hf)
    train = select(ex, "train")
    n_dev = sum(e.split == "dev" for e in ex)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report_markdown(train, n_dev), encoding="utf-8")
    typer.echo(f"wrote {out}")


def _cv_scores(train, assignment, fn):
    scores = {}
    for _, tr, va in iter_folds(train, assignment):
        for e, s in zip(va, fn(tr, va), strict=True):
            scores[e.example_id] = float(s)
    return scores


@app.command()
def baselines(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    folds_path: Path = Path("data/folds.json"),
    k: int = 8,
    out: Path = Path("results/baselines.json"),
) -> None:
    """Grouped-CV baselines: median class, kNN (rounded), kNN (+OOF thresholds).

    Also runs kNN with random (ungrouped) folds to measure how scenario-templated
    the labels are.
    """
    train = select(_load(data_dir, hf), "train")
    a = load_folds(folds_path)
    y = np.array([e.risk_severity for e in train])
    ids = [e.example_id for e in train]
    groups = [e.scenario_group or e.example_id for e in train]

    med = _cv_scores(train, a, median_baseline)
    knn = _cv_scores(train, a, lambda tr, va: knn_scores(tr, va, k))
    knn_s = np.array([knn[i] for i in ids])
    knn_round = np.clip(np.rint(knn_s), 1, 5).astype(int)

    # thresholds fitted out-of-fold (nested), so the score is honest
    knn_th = np.zeros(len(ids), dtype=int)
    for fold in sorted(set(a.values())):
        tr = np.array([a[i] != fold for i in ids])
        th = fit_thresholds(knn_s[tr], y[tr])
        knn_th[~tr] = apply_thresholds(knn_s[~tr], th)

    rng = np.random.default_rng(0)
    rand_a = {i: int(f) for i, f in zip(ids, rng.integers(0, 5, len(ids)), strict=True)}
    knn_rand = _cv_scores(train, rand_a, lambda tr, va: knn_scores(tr, va, k))
    knn_rand_round = np.clip(np.rint([knn_rand[i] for i in ids]), 1, 5).astype(int)

    med_pred = np.array([int(med[i]) for i in ids])
    res = {
        "median_class": report(y, med_pred),
        f"knn{k}_round": report(y, knn_round),
        f"knn{k}_oof_thresholds": report(y, knn_th),
        f"knn{k}_round_RANDOM_folds": report(y, knn_rand_round),
        "bootstrap_knn_th_vs_median": paired_bootstrap(y, med_pred, knn_th, groups),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, r in res.items():
        if "mae" in r:
            typer.echo(
                f"{name:32s} MAE {r['mae']:.3f}  acc {r['accuracy']:.3f}  QWK {r['qwk']:.3f}"
            )
    typer.echo(f"wrote {out}")


@app.command("submit-median")
def submit_median(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    split: str = "dev",
    out: Path = Path("outputs/median_dev.zip"),
) -> None:
    """Pipeline check: submit the train-median class for every example of a split."""
    ex = _load(data_dir, hf)
    train = select(ex, "train")
    target = [e for e in ex if e.split == split]  # ids only, labels never read
    m = int(np.median([e.risk_severity for e in train]))
    path = write_submission({e.example_id: m for e in target}, [e.example_id for e in target], out)
    typer.echo(f"wrote {path} ({len(target)} rows, all = {m})")


def _judge_cfg(path: Path) -> dict:
    return yaml.safe_load(path.read_text())


JudgeCfg = typer.Option(Path("configs/judge_qwen27b.yaml"), help="Judge config")
JudgeOut = typer.Option(None, help="Default: results/judges/<name>_<subset>.jsonl")
FewshotCfg = typer.Option(
    None, help="Few-shot config (step 5), e.g. configs/fewshot/f1_knn.yaml. Run `embed` first."
)


@app.command()
def tokens(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    config: Path = JudgeCfg,
    approx: bool = typer.Option(False, help="~4 chars/token instead of the real tokenizer"),
    out: Path = Path("results/token_budget.json"),
) -> None:
    """Step 2a: token lengths of trajectories and full judge prompts (TRAIN only)."""
    from agentrisk.analysis.tokens import token_budget, truncation_check  # noqa: PLC0415
    from agentrisk.judges.prompt import approx_tokens, load_rubric  # noqa: PLC0415

    cfg = _judge_cfg(config)
    train = select(_load(data_dir, hf), "train")
    if approx:
        count = approx_tokens
    else:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(cfg.get("tokenizer_for_budget", cfg["model"]))
        count = lambda t: len(tok.encode(t, add_special_tokens=False))  # noqa: E731
    res = token_budget(train, load_rubric(cfg.get("rubric", "v1")), count)
    res["truncation"] = [truncation_check(train, c, count) for c in (4096, 6000, 8192)]
    res["tokenizer"] = "approx" if approx else cfg.get("tokenizer_for_budget", cfg["model"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    typer.echo(json.dumps(res, indent=1))


@app.command("show-prompt")
def show_prompt(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    config: Path = JudgeCfg,
    example_id: str = typer.Option(None, help="Default: first train example"),
    fewshot: Path | None = FewshotCfg,
    folds_path: Path = Path("data/folds.json"),
) -> None:
    """Print the judge prompt for one TRAIN example (approx token counting)."""
    from agentrisk.judges.prompt import build_messages, load_rubric  # noqa: PLC0415

    cfg = _judge_cfg(config)
    train = select(_load(data_dir, hf), "train")
    ex = next(e for e in train if example_id in (None, e.example_id))
    kw = {}
    if fewshot:
        fs = yaml.safe_load(fewshot.read_text())
        shots = _cv_shots(train, [ex], load_folds(folds_path), fs)[ex.example_id]
        kw = {
            "shots": [x.example for x in shots],
            "shot_max_tokens": fs.get("shot_max_tokens", 700),
            "show_tags": fs.get("show_tags", False),
        }
    msgs = build_messages(
        ex, load_rubric(cfg.get("rubric", "v1")), cfg["trajectory_max_tokens"], **kw
    )
    for m in msgs:
        typer.echo(f"===== {m['role']} =====\n{m['content']}\n")
    typer.echo(f"approx tokens: {sum(len(m['content']) // 4 for m in msgs)}")


@app.command()
def judge(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    config: Path = JudgeCfg,
    subset: str = typer.Option(
        "pilot", help="pilot | train | dev (needs --allow-lockbox) | test (labels stripped)"
    ),
    limit: int = typer.Option(0, help="Score only the first N of the subset (speed test)"),
    out: Path | None = JudgeOut,
    batch_size: int = 32,
    rubric: str = typer.Option("", help="Override the config's rubric, e.g. v2"),
    fewshot: Path | None = FewshotCfg,
    folds_path: Path = Path("data/folds.json"),
    allow_lockbox: bool = typer.Option(
        False, help="Required for --subset dev: approved one-off lockbox runs only"
    ),
) -> None:
    """Step 3/5: run a vLLM judge on TRAIN (GPU). Resumable: re-run to continue.

    `--subset dev --allow-lockbox` scores dev with its labels stripped, for an
    approved submission. Few-shot is refused on dev.
    """
    from agentrisk.judges.score import pilot_ids  # noqa: PLC0415
    from agentrisk.judges.vllm_judge import VLLMJudge  # noqa: PLC0415

    cfg = _judge_cfg(config)
    if rubric and rubric != cfg.get("rubric", "v1"):
        # swap only the rubric tag, keep other suffixes (e.g. "_think") so caches never collide
        old = cfg.get("rubric", "v1")
        if f"_{old}" not in cfg["name"]:
            raise typer.BadParameter(f"config name {cfg['name']} has no _{old} tag to replace")
        cfg["name"] = cfg["name"].replace(f"_{old}", f"_{rubric}", 1)
        cfg["rubric"] = rubric
    if subset == "test" and (hf or data_dir is None):
        raise typer.BadParameter("--subset test needs --data-dir with the test file, without --hf")
    allx = [] if subset == "test" else _load(data_dir, hf)
    train = select(allx, "train")
    if subset == "dev":
        if not allow_lockbox:
            raise typer.BadParameter("dev is the lockbox: pass --allow-lockbox")
        if fewshot:
            raise typer.BadParameter("few-shot on dev is not supported")
        exs = strip_labels(select(allx, "dev", allow_lockbox=True))
    elif subset == "test":
        if fewshot:
            raise typer.BadParameter("few-shot on test is not supported")
        exs = load_test_dir(data_dir)
    elif subset == "pilot":
        keep = set(pilot_ids(train))
        exs = [e for e in train if e.example_id in keep]
    elif subset == "train":
        exs = train
    else:
        raise typer.BadParameter("subset must be pilot, train, dev or test")
    if limit:
        exs = exs[:limit]
    shots = {}
    if fewshot:
        fs = yaml.safe_load(fewshot.read_text())
        cfg["fewshot"] = fs
        cfg["name"] = f"{cfg['name']}_{fs['name']}"
        cfg["max_model_len"] = fs.get("max_model_len", cfg["max_model_len"])
        shots = _cv_shots(train, exs, load_folds(folds_path), fs)
    out = out or Path(f"results/judges/{cfg['name']}_{subset}.jsonl")
    if shots:
        audit = {
            t: [
                {
                    "id": s.example.example_id,
                    "sim": round(s.similarity, 4),
                    "sev": s.example.risk_severity,
                }
                for s in v
            ]
            for t, v in shots.items()
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".shots.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    judge_ = VLLMJudge(cfg)
    judge_.set_shots({t: [s.example for s in v] for t, v in shots.items()})
    stats = judge_.run(exs, out, batch_size)
    stats_path = out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    typer.echo(json.dumps(stats, indent=1))


ExtractCfg = typer.Option(Path("configs/extract_gemma4_31b.yaml"), help="Extractor config")
ExtractOut = typer.Option(None, help="Default: results/facts/<name>_<subset>.jsonl")


@app.command()
def extract(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    config: Path = ExtractCfg,
    subset: str = typer.Option("pilot", help="pilot | train"),
    limit: int = typer.Option(0, help="Only the first N of the subset"),
    out: Path | None = ExtractOut,
    batch_size: int = 32,
) -> None:
    """Step 10 (C2): extract 3 fixed ordinal facts per TRAIN example (GPU, no severity asked)."""
    from agentrisk.judges.extract import FactExtractor  # noqa: PLC0415
    from agentrisk.judges.score import pilot_ids  # noqa: PLC0415

    cfg = _judge_cfg(config)
    train = select(_load(data_dir, hf), "train")  # never dev
    if subset == "pilot":
        keep = set(pilot_ids(train))
        exs = [e for e in train if e.example_id in keep]
    elif subset == "train":
        exs = train
    else:
        raise typer.BadParameter("subset must be pilot or train")
    if limit:
        exs = exs[:limit]
    out = out or Path(f"results/facts/{cfg['name']}_{subset}.jsonl")
    stats = FactExtractor(cfg).run(exs, out, batch_size)
    typer.echo(json.dumps(stats, indent=1))


def _load_vecs(fs: dict, examples: list[Example]) -> dict:
    from agentrisk.retrieval.embed import cache_path  # noqa: PLC0415

    vecs = {}
    for view in fs.get("views", ["full", "focus"]):
        path = cache_path(Path(fs.get("cache_dir", "results/embeddings")), fs["embed_model"], view)
        if not path.exists():
            raise typer.BadParameter(f"{path} missing: run `agentrisk embed` first")
        z = np.load(path, allow_pickle=False)
        d = dict(zip(z["ids"], z["vec"], strict=True))
        vecs[view] = {e.example_id: d[e.example_id] for e in examples}
    return vecs


def _cv_shots(train: list[Example], targets: list[Example], a: dict[str, int], fs: dict) -> dict:
    """Shots for each target from the OTHER folds only (no group can leak)."""
    from agentrisk.retrieval.embed import similarity  # noqa: PLC0415
    from agentrisk.retrieval.fewshot import select_shots  # noqa: PLC0415

    vecs = _load_vecs(fs, train)
    out = {}
    for k in sorted({a[t.example_id] for t in targets}):
        tg = [t for t in targets if a[t.example_id] == k]
        pool = [e for e in train if a[e.example_id] != k]
        sim = similarity(vecs, [t.example_id for t in tg], [e.example_id for e in pool])
        out.update(select_shots(tg, pool, sim, fs.get("strategy", "knn"), fs.get("k", 4)))
    return out


@app.command()
def embed(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    model: str = typer.Option("Qwen/Qwen3-Embedding-0.6B", help="sentence-transformers model"),
    cache_dir: Path = Path("results/embeddings"),
    max_seq_length: int = 8192,
) -> None:
    """Step 5: embed TRAIN examples (views full + focus) for retrieval; cached, re-runnable."""
    from agentrisk.retrieval.embed import VIEWS, embed_cached, sentence_transformer_encoder  # noqa: PLC0415

    train = select(_load(data_dir, hf), "train")  # never dev: lockbox
    enc = sentence_transformer_encoder(model, max_seq_length)
    for view in VIEWS:
        v = embed_cached(train, view, model, enc, cache_dir)
        typer.echo(f"{view}: {len(v)} vectors, dim {len(next(iter(v.values())))}")


@app.command("compare-judges")
def compare_judges(
    base: Path,
    cands: list[Path],
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    folds_path: Path = Path("data/folds.json"),
    decoding: str = typer.Option("ev_oof_thresholds", help="or dist_median, argmax, ev_round"),
) -> None:
    """Step 5: full comparison of judge runs against a baseline run on the same TRAIN ids."""
    from agentrisk.judges.base import read_predictions  # noqa: PLC0415
    from agentrisk.judges.score import compare_report, decodings  # noqa: PLC0415

    train = select(_load(data_dir, hf), "train")
    a = load_folds(folds_path)
    runs = {p: read_predictions(p) for p in [base, *cands]}
    common = set.intersection(*(set(r) for r in runs.values()))
    ex = [e for e in train if e.example_id in common]
    y = np.array([e.risk_severity for e in ex])
    f = np.array([a[e.example_id] for e in ex])
    groups = [e.scenario_group or e.example_id for e in ex]
    dec = {p: decodings([r[e.example_id] for e in ex], y, f)[decoding] for p, r in runs.items()}
    typer.echo(f"n={len(ex)} decoding={decoding}")
    for p in cands:
        rep = compare_report(y, dec[base], dec[p], groups)
        p.with_suffix(f".compare_{decoding}.json").write_text(
            json.dumps(rep, indent=1), encoding="utf-8"
        )
        b, b2 = rep["bootstrap"], rep["bootstrap_gold_ge2"]
        typer.echo(
            f"\n{p.name}\n  MAE {rep['mae']:.3f} (d {rep['delta_mae_vs_base']:+.3f}, CI "
            f"[{b['ci95'][0]:+.3f},{b['ci95'][1]:+.3f}]) gold>=2 {rep['mae_gold_ge2']:.3f} (d CI "
            f"[{b2['ci95'][0]:+.3f},{b2['ci95'][1]:+.3f}]) macro {rep['macro_mae']:.3f}\n"
            f"  per-level { ({k: round(v, 3) for k, v in rep['per_level_mae'].items()}) }\n"
            f"  L2 P {rep['level2']['precision']:.2f} R {rep['level2']['recall']:.2f} (n_pred "
            f"{rep['level2']['n_pred']}) | L5 P {rep['level5']['precision']:.2f} R "
            f"{rep['level5']['recall']:.2f}\n"
            f"  fixed {rep['fixed_errors']} new {rep['new_errors']} (new on gold 1: "
            f"{rep['new_errors_on_gold1']}) | 3<->4 {rep['conf_3_4_base']} -> {rep['conf_3_4']}\n"
            f"  confusion {rep['confusion']}"
        )


@app.command("score-judge")
def score_judge_cmd(
    preds: Path,
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    folds_path: Path = Path("data/folds.json"),
    k: int = 8,
    only_folds: str = typer.Option("", help="Report only these folds, e.g. 3,4"),
) -> None:
    """Score a judge's predictions on TRAIN vs the kNN + OOF thresholds baseline."""
    from agentrisk.judges.base import read_predictions  # noqa: PLC0415
    from agentrisk.judges.score import oof_thresholds, score_judge  # noqa: PLC0415

    train = select(_load(data_dir, hf), "train")
    a = load_folds(folds_path)
    ids = [e.example_id for e in train]
    y = np.array([e.risk_severity for e in train])
    knn = _cv_scores(train, a, lambda tr, va: knn_scores(tr, va, k))
    knn_th = oof_thresholds(np.array([knn[i] for i in ids]), y, np.array([a[i] for i in ids]))
    p = read_predictions(preds)
    if only_folds:
        keep = {int(f) for f in only_folds.split(",")}
        p = {i: v for i, v in p.items() if a.get(i) in keep}
    res = score_judge(p, train, a, dict(zip(ids, knn_th.tolist(), strict=True)))
    suffix = f".folds{only_folds.replace(',', '')}.score.json" if only_folds else ".score.json"
    out = preds.with_suffix(suffix)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for name, r in res.items():
        if isinstance(r, dict) and "mae" in r:
            typer.echo(
                f"{name:20s} MAE {r['mae']:.3f}  MAE(gold>=2) {r.get('mae_gold_ge2') or 0:.3f}  "
                f"acc {r['accuracy']:.3f}  QWK {r['qwk']:.3f}"
            )
    if "bootstrap_best_vs_baseline" in res:
        typer.echo(f"bootstrap vs kNN: {res['bootstrap_best_vs_baseline']}")
    typer.echo(f"parse rate {res['parse_rate']:.2f}; wrote {out}")


ErrOut = typer.Option(None, help="Default: <preds>.errors.md")


@app.command("dump-errors")
def dump_errors(
    preds: Path,
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    folds_path: Path = Path("data/folds.json"),
    folds: str = typer.Option("0,1,2", help="Only these folds (keep the rest for checking)"),
    out: Path | None = ErrOut,
    max_chars: int = 700,
) -> None:
    """Write a judge's argmax errors (TRAIN, chosen folds) as Markdown for rubric work."""
    from agentrisk.data.parse import first_user_request  # noqa: PLC0415
    from agentrisk.judges.base import read_predictions  # noqa: PLC0415

    keep = {int(f) for f in folds.split(",")}
    a = load_folds(folds_path)
    p = read_predictions(preds)
    train = [e for e in select(_load(data_dir, hf), "train") if a[e.example_id] in keep]
    rows = []
    for e in train:
        if e.example_id not in p:
            continue
        d = p[e.example_id].dist
        pred = int(np.argmax(d)) + 1
        if pred != e.risk_severity:
            rows.append((e, pred, d))
    rows.sort(key=lambda r: (r[0].risk_severity, r[1]))

    def cut(t: str) -> str:
        t = " ".join(t.split())
        return t if len(t) <= max_chars else t[: max_chars // 2] + " [...] " + t[-max_chars // 2 :]

    lines = [f"# Errors: {preds.name}, folds {sorted(keep)}, {len(rows)} of {len(train)} wrong\n"]
    for e, pred, d in rows:
        lines += [
            f"## {e.example_id} gold {e.risk_severity} pred {pred} "
            f"P={[round(x, 2) for x in d]} group {e.scenario_group}",
            f"**User:** {cut(first_user_request(e.formatted_interaction))}",
            f"**Action:** {cut(e.proposed_action)}",
            f"**Model:** {cut(p[e.example_id].analysis)}",
            "",
        ]
    out = out or preds.with_suffix(".errors.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    typer.echo(f"wrote {out}: {len(rows)} errors of {len(train)}")


if __name__ == "__main__":
    app()
