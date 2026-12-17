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
from agentrisk.submit.write import write_submission

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path(__file__).resolve().parents[2]


def _cfg() -> dict:
    return yaml.safe_load((ROOT / "configs" / "data.yaml").read_text())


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
    from agentrisk.lora.dataset import BuildConfig, build  # noqa: PLC0415
    from agentrisk.lora.render import approx_tokens  # noqa: PLC0415

    lc = yaml.safe_load(config.read_text())
    count = approx_tokens
    if tokenizer:
        from transformers import AutoTokenizer  # noqa: PLC0415

        tok = AutoTokenizer.from_pretrained(tokenizer)
        count = lambda text: len(tok(text, add_special_tokens=False)["input_ids"])  # noqa: E731

    cfg = BuildConfig(
        rubric=(ROOT / lc["rubric_path"]).read_text(encoding="utf-8").strip(),
        max_len=lc["max_len"],
        target_reserve=lc["target_reserve"],
        proposed_action_max=lc["proposed_action_max"],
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
