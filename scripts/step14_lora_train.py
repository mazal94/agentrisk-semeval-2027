"""Step 14: train the LoRA severity classifier on the locked folds. GPU, TRAIN only.

    python scripts/step14_lora_train.py --hf --stage 1            # 5 runs, one per fold
    python scripts/step14_lora_train.py --hf --stage 1 --only 0   # just fold 0
    python scripts/step14_lora_train.py --hf --stage 2            # 10 nested runs, only after GO

Each run writes <out>/<name>_holdout<folds>.jsonl (Prediction records) and .meta.json.
Finished runs are skipped, so the command can be repeated after a disconnect. Stage 2
refuses to start unless step14_lora_compare.py --stage 1 recorded a GO.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path

import yaml

from agentrisk.cli import _load
from agentrisk.data.folds import check_folds, load_folds
from agentrisk.data.load import select
from agentrisk.finetune.plan import run_name, split_ids, stage_holdouts
from agentrisk.judges.base import Prediction, read_predictions
from agentrisk.paths import repo_root


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--config", type=Path, default=repo_root() / "configs/lora_qwen3_8b_cls.yaml")
    ap.add_argument("--folds", type=Path, default=repo_root() / "data/folds.json")
    ap.add_argument("--stage", type=int, choices=(1, 2), required=True)
    ap.add_argument("--only", help="held-out folds of a single run, e.g. 0 or 0-3")
    ap.add_argument("--out", type=Path, default=Path("results/lora"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    raw = args.config.read_bytes()
    cfg, sha = yaml.safe_load(raw), hashlib.sha256(raw).hexdigest()[:16]
    if args.stage == 2:
        gate = args.out / f"{cfg['name']}_stage1.json"
        if not gate.exists() or not json.loads(gate.read_text())["go"]:
            raise SystemExit(f"stage 2 needs a stage-1 GO in {gate}")

    assignment = load_folds(args.folds)
    by_id = {e.example_id: e for e in select(_load(args.data_dir, args.hf), "train")}
    if set(by_id) != set(assignment):
        raise SystemExit("the train examples do not match data/folds.json")
    check_folds(list(by_id.values()), assignment)

    todo = stage_holdouts(args.stage, list(assignment.values()))
    if args.only:
        one = tuple(sorted(int(k) for k in args.only.split("-")))
        if one not in todo:
            raise SystemExit(f"--only {args.only} is not a stage-{args.stage} run")
        todo = [one]

    import torch
    from transformers import AutoTokenizer

    from agentrisk.finetune.train import train_and_predict

    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    args.out.mkdir(parents=True, exist_ok=True)
    for holdout in todo:
        name = run_name(cfg["name"], holdout)
        path, meta_path = args.out / f"{name}.jsonl", args.out / f"{name}.meta.json"
        tr_ids, va_ids = split_ids(assignment, holdout)
        if path.exists() and meta_path.exists():
            if json.loads(meta_path.read_text())["config_sha"] != sha:
                raise SystemExit(f"{path} was made with a different config")
            if set(read_predictions(path)) == set(va_ids):
                print(f"{name}: done, skipping", flush=True)
                continue
        print(f"{name}: train {len(tr_ids)}, predict {len(va_ids)}", flush=True)
        dist, meta = train_and_predict(
            [by_id[i] for i in tr_ids], [by_id[i] for i in va_ids], cfg, tokenizer, args.device
        )
        lines = [
            Prediction(example_id=i, dist=list(map(float, d)), judge=name).model_dump_json()
            for i, d in zip(va_ids, dist, strict=True)
        ]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        meta |= {"holdout": list(holdout), "config_sha": sha, "n_train": len(tr_ids)}
        meta_path.write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        print(f"{name}: wrote {path} ({meta['minutes']} min)", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
