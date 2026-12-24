"""Step 14: train the LoRA severity classifier on the locked folds. GPU, TRAIN only.

    python scripts/step14_lora_train.py --hf --preflight          # memory and gradient check
    python scripts/step14_lora_train.py --hf --stage 1            # 5 runs, one per fold
    python scripts/step14_lora_train.py --hf --stage 1 --only 0   # just fold 0
    python scripts/step14_lora_train.py --hf --stage 2            # 10 nested runs, only after GO

Each run writes <out>/<name>_holdout<folds>.jsonl (Prediction records) and .meta.json.
Finished runs are skipped and unreadable ones are set aside and trained again, so the
command can be repeated after a disconnect. Stage 2 refuses to start unless
step14_lora_compare.py --stage 1 recorded a GO for exactly these stage-1 runs.
"""

from __future__ import annotations

import argparse
import gc
import json
from importlib.metadata import version
from pathlib import Path

import yaml

from agentrisk.cli import _load
from agentrisk.data.folds import check_folds, load_folds
from agentrisk.data.load import select, strip_labels
from agentrisk.finetune.plan import run_name, split_ids, stage_holdouts
from agentrisk.finetune.runs import (
    RunError,
    experiment_id,
    fingerprint,
    quarantine,
    read_run,
    resolve_experiment,
    runs_digest,
    write_run,
)
from agentrisk.paths import repo_root


def model_revision(model: str) -> str:
    if Path(model).is_dir():
        return "local"
    from huggingface_hub import HfApi  # noqa: PLC0415

    return HfApi().model_info(model).sha


def require_go(out: Path, name: str, folds: list[int], assignment: dict, exp_id: str) -> None:
    gate_path = out / f"{name}_stage1.json"
    if not gate_path.exists():
        raise SystemExit(f"stage 2 needs a stage-1 GO in {gate_path}")
    gate = json.loads(gate_path.read_text())
    runs = {h: read_run(out, name, h, assignment, exp_id) for h in stage_holdouts(1, folds)}
    if gate.get("experiment") != exp_id or gate.get("runs") != runs_digest(runs):
        raise SystemExit("the recorded stage-1 decision belongs to other runs; repeat the compare")
    if gate.get("go") is not True:
        raise SystemExit("stage 1 said STOP")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--config", type=Path, default=repo_root() / "configs/lora_qwen3_8b_cls.yaml")
    ap.add_argument("--folds", type=Path, default=repo_root() / "data/folds.json")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", type=int, choices=(1, 2))
    mode.add_argument("--preflight", action="store_true")
    ap.add_argument("--only", help="held-out folds of a single run, e.g. 0 or 0-3")
    ap.add_argument("--out", type=Path, default=Path("results/lora"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    raw = args.config.read_bytes()
    cfg = yaml.safe_load(raw)
    name = cfg["name"]
    assignment = load_folds(args.folds)
    train = select(_load(args.data_dir, args.hf), "train")
    level = {e.example_id: e.risk_severity for e in train}
    if set(level) != set(assignment):
        raise SystemExit("the train examples do not match the folds file")
    check_folds(train, assignment)
    exp = resolve_experiment(
        args.out,
        name,
        fingerprint(raw, cfg["rubric"], assignment, train),
        lambda: model_revision(cfg["model"]),
    )
    exp_id = experiment_id(exp)
    if exp["model_revision"] != "local":
        cfg["revision"] = exp["model_revision"]

    todo = []
    if args.stage:
        folds = list(assignment.values())
        if args.stage == 2:
            require_go(args.out, name, folds, assignment, exp_id)
        todo = stage_holdouts(args.stage, folds)
        if args.only:
            one = tuple(sorted(int(k) for k in args.only.split("-")))
            if one not in todo:
                raise SystemExit(f"--only {args.only} is not a stage-{args.stage} run")
            todo = [one]

    import torch
    from transformers import AutoTokenizer

    from agentrisk.finetune.train import encode, preflight, train_and_predict

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg.get("revision"))
    # Every prompt is built and length-checked before any training, from unlabelled rows.
    rows = dict(zip(level, encode(strip_labels(train), cfg, tokenizer), strict=True))
    if args.preflight:
        print(json.dumps(preflight(list(rows.values()), cfg, tokenizer, args.device)))
        return

    versions = {p: version(p) for p in ("torch", "transformers", "peft")}
    for holdout in todo:
        run = run_name(name, holdout)
        try:
            read_run(args.out, name, holdout, assignment, exp_id)
            print(f"{run}: done, skipping", flush=True)
            continue
        except FileNotFoundError:
            pass
        except RunError as e:
            print(f"{e}; set aside, training again", flush=True)
            quarantine(args.out, name, holdout)
        tr, va = split_ids(assignment, holdout)
        print(f"{run}: train {len(tr)}, predict {len(va)}", flush=True)
        dist, meta = train_and_predict(
            [rows[i] for i in tr],
            [level[i] for i in tr],
            [rows[i] for i in va],
            cfg,
            tokenizer,
            args.device,
        )
        meta |= {"experiment": exp_id, "n_train": len(tr), "versions": versions}
        write_run(args.out, name, holdout, va, dist, meta)
        print(f"{run}: finished in {meta['minutes']} min", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
