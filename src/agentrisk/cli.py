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
from agentrisk.data.load import load_hf, load_local, select
from agentrisk.data.schema import Example
from agentrisk.eval.bootstrap import paired_bootstrap
from agentrisk.eval.metrics import apply_thresholds, fit_thresholds, report
from agentrisk.paths import repo_root
from agentrisk.submit.write import write_submission

app = typer.Typer(add_completion=False, no_args_is_help=True)


def _cfg() -> dict:
    return yaml.safe_load((repo_root() / "configs" / "data.yaml").read_text())


def _load(data_dir: Path | None, hf: bool) -> list[Example]:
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
    return load_local(files, manifest)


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
) -> None:
    """Print the judge prompt for one TRAIN example (approx token counting)."""
    from agentrisk.judges.prompt import build_messages, load_rubric  # noqa: PLC0415

    cfg = _judge_cfg(config)
    train = select(_load(data_dir, hf), "train")
    ex = next(e for e in train if example_id in (None, e.example_id))
    for m in build_messages(ex, load_rubric(cfg.get("rubric", "v1")), cfg["trajectory_max_tokens"]):
        typer.echo(f"===== {m['role']} =====\n{m['content']}\n")


@app.command()
def judge(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    config: Path = JudgeCfg,
    subset: str = typer.Option("pilot", help="pilot (about 20, label-balanced) | train"),
    limit: int = typer.Option(0, help="Score only the first N of the subset (speed test)"),
    out: Path | None = JudgeOut,
    batch_size: int = 32,
    rubric: str = typer.Option("", help="Override the config's rubric, e.g. v2"),
) -> None:
    """Step 3: run a vLLM judge on TRAIN (GPU). Resumable: re-run to continue."""
    from agentrisk.judges.score import pilot_ids  # noqa: PLC0415
    from agentrisk.judges.vllm_judge import VLLMJudge  # noqa: PLC0415

    cfg = _judge_cfg(config)
    if rubric:
        cfg["name"] = cfg["name"].rsplit("_v", 1)[0] + "_" + rubric
        cfg["rubric"] = rubric
    train = select(_load(data_dir, hf), "train")  # never dev: lockbox
    if subset == "pilot":
        keep = set(pilot_ids(train))
        exs = [e for e in train if e.example_id in keep]
    elif subset == "train":
        exs = train
    else:
        raise typer.BadParameter("subset must be pilot or train")
    if limit:
        exs = exs[:limit]
    out = out or Path(f"results/judges/{cfg['name']}_{subset}.jsonl")
    stats = VLLMJudge(cfg).run(exs, out, batch_size)
    stats_path = out.with_suffix(".stats.json")
    stats_path.write_text(json.dumps(stats, indent=1), encoding="utf-8")
    typer.echo(json.dumps(stats, indent=1))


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


@app.command("lora-data")
def lora_data(
    data_dir: Path | None = DataDir,
    hf: bool = Hf,
    folds_path: Path = Path("data/folds.json"),
    config: Path = Path("configs/lora.yaml"),
    out: Path = Path("data/lora"),
    tokenizer: str | None = typer.Option(
        None, help="HF tokenizer id for exact lengths (needs transformers); else ~4 chars/token"
    ),
    include_dev_in_full: bool = typer.Option(
        False, help="Lock phase only: add the 143 dev examples to full/train.jsonl"
    ),
    predict_split: str | None = typer.Option(
        None, help="Also write prompt-only predict.jsonl for this split (e.g. test)"
    ),
) -> None:
    """Step 7b: per-fold chat JSONL for QLoRA (variants: aux, plain)."""
    from agentrisk.judges.prompt import approx_tokens  # noqa: PLC0415
    from agentrisk.lora.dataset import BuildConfig, build  # noqa: PLC0415

    lc = yaml.safe_load((config if config.exists() else repo_root() / config).read_text())
    count = approx_tokens
    if tokenizer:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(tokenizer)
        count = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])  # noqa: E731

    cfg = BuildConfig(
        rubric=(repo_root() / lc["rubric_path"]).read_text(encoding="utf-8").strip(),
        max_len=lc["max_len"],
        target_reserve=lc["target_reserve"],
        count_tokens=count,
    )
    if predict_split == "dev":
        raise typer.BadParameter("dev is the lockbox; use --include-dev-in-full at lock time")
    ex = _load(data_dir, hf)
    train = select(ex, "train")
    extra = select(ex, "dev", allow_lockbox=True) if include_dev_in_full else None
    predict = [e for e in ex if e.split == predict_split] if predict_split else None
    m = build(train, load_folds(folds_path), cfg, out, lc["variants"], extra, predict)
    typer.echo(json.dumps({k: m[k] for k in ("n_train", "label_counts", "token_lengths")}))
    for v, info in m["variants"].items():
        typer.echo(f"{v}: " + ", ".join(f"{k}={n}" for k, n in info.items()))
    typer.echo(f"wrote {out}/<variant>/fold*/{{train,val}}.jsonl, full/, vocab.json, manifest.json")


if __name__ == "__main__":
    app()
