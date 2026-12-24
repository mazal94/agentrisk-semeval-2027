# ruff: noqa: E501
"""Step 14: bounded LoRA experiment (Mazal approved 2026-12-24). GPU, TRAIN only.

An 8B decoder with a 5-class sequence-classification head, LoRA on all linear layers,
FIXED hyperparameters (no tuning, no checkpoint selection): r=16, alpha=32, dropout
0.05, lr 1e-4, 3 epochs, effective batch 16, plain cross-entropy, bf16, gradient
checkpointing. Input = judges.prompt.render_case (same text the judges see, no rubric),
max_len 4096 tokens. Output = P(1..5) per row, written like a judge file
(results/judges/<name>_train.jsonl) so the frozen stacker can use it.

Stage 1 (this script, --stage oof): 5 runs on the locked folds; each fits on 4 folds and
predicts the held-out fold -> out-of-fold P(1..5) for all 568 rows. Reported by
scripts/step14b_lora_compare.py. Stage 2 (--stage nested, only if stage 1 passes its
gate): for outer fold k, inner OOF predictions on the outer-train rows (4 runs) + one
run on all outer-train rows for the outer test fold -> 25 runs, leakage-free stacking.

    python scripts/step14_lora_cls.py --hf --stage oof
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.folds import load_folds  # noqa: E402
from agentrisk.judges.prompt import render_case  # noqa: E402

HP = {
    "r": 16,
    "alpha": 32,
    "dropout": 0.05,
    "lr": 1e-4,
    "epochs": 3,
    "batch": 2,
    "accum": 8,
    "max_len": 4096,
    "warmup": 0.05,
    "seed": 14,
}


def texts(examples, tok):
    def count(t):
        return len(tok.encode(t, add_special_tokens=False))

    return [render_case(e, 3800, count) for e in examples]


def train_predict(model_id, tr_x, tr_y, te_x, log):
    import torch  # noqa: PLC0415
    from peft import LoraConfig, get_peft_model  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(HP["seed"])
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # sequence classification reads the last token
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, num_labels=5, torch_dtype=torch.bfloat16, device_map="cuda"
    )
    model.config.pad_token_id = tok.pad_token_id
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    cfg = LoraConfig(
        r=HP["r"],
        lora_alpha=HP["alpha"],
        lora_dropout=HP["dropout"],
        target_modules="all-linear",
        task_type="SEQ_CLS",
    )
    model = get_peft_model(model, cfg)
    enc = tok(tr_x, truncation=True, max_length=HP["max_len"])
    order_rng = np.random.default_rng(HP["seed"])
    n = len(tr_x)
    steps = HP["epochs"] * int(np.ceil(n / (HP["batch"] * HP["accum"])))
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=HP["lr"], weight_decay=0.0
    )
    sched = get_linear_schedule_with_warmup(opt, int(HP["warmup"] * steps), steps)
    model.train()
    t0, step = time.time(), 0
    for ep in range(HP["epochs"]):
        idx = order_rng.permutation(n)
        losses = []
        for b0 in range(0, n, HP["batch"]):
            bi = idx[b0 : b0 + HP["batch"]]
            batch = tok.pad(
                {
                    "input_ids": [enc["input_ids"][i] for i in bi],
                    "attention_mask": [enc["attention_mask"][i] for i in bi],
                },
                return_tensors="pt",
            ).to("cuda")
            labels = torch.tensor([tr_y[i] - 1 for i in bi], device="cuda")
            out = model(**batch, labels=labels)
            (out.loss / HP["accum"]).backward()
            losses.append(out.loss.item())
            if (b0 // HP["batch"] + 1) % HP["accum"] == 0 or b0 + HP["batch"] >= n:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
                step += 1
        log(f"    epoch {ep + 1}: mean loss {np.mean(losses):.3f} | {time.time() - t0:.0f}s")
    model.eval()
    enc_te = tok(te_x, truncation=True, max_length=HP["max_len"])
    probs = []
    with torch.no_grad():
        for b0 in range(0, len(te_x), 4):
            batch = tok.pad(
                {k: enc_te[k][b0 : b0 + 4] for k in ("input_ids", "attention_mask")},
                return_tensors="pt",
            ).to("cuda")
            probs.append(torch.softmax(model(**batch).logits.float(), -1).cpu().numpy())
    del model, opt
    torch.cuda.empty_cache()
    return np.vstack(probs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--name", default="lora8b_cls_v1")
    ap.add_argument("--stage", choices=["oof", "nested"], default="oof")
    ap.add_argument("--limit", type=int, default=0, help="smoke: rows per fit (0 = all)")
    args = ap.parse_args()

    from transformers import AutoTokenizer  # noqa: PLC0415

    train = select(_load(None, args.hf), "train")
    A = load_folds(Path("data/folds.json"))
    tok = AutoTokenizer.from_pretrained(args.model)
    X = texts(train, tok)
    y = np.array([e.risk_severity for e in train])
    f = np.array([A[e.example_id] for e in train])
    ids = [e.example_id for e in train]
    lens = [len(tok.encode(t, add_special_tokens=False)) for t in X]
    log_path = Path(f"results/analysis/step14_{args.name}_{args.stage}.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(s):
        print(s, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(s + "\n")

    log(
        f"{args.model} | stage {args.stage} | HP {HP} | input tokens p50 {np.median(lens):.0f} max {max(lens)} | >max_len {sum(v > HP['max_len'] for v in lens)}"
    )

    def fit(tr_idx, te_idx):
        if args.limit:
            tr_idx = tr_idx[: args.limit]
        return train_predict(
            args.model,
            [X[i] for i in tr_idx],
            [int(y[i]) for i in tr_idx],
            [X[i] for i in te_idx],
            log,
        )

    out_dir = Path("results/judges")
    if args.stage == "oof":
        P = np.zeros((len(y), 5))
        for k in np.unique(f):
            tr, te = np.flatnonzero(f != k), np.flatnonzero(f == k)
            log(f"fold {k}: fit {len(tr)} -> predict {len(te)}")
            P[te] = fit(tr, te)
            log(f"  fold {k} argmax MAE {np.abs(P[te].argmax(1) + 1 - y[te]).mean():.3f}")
        path = out_dir / f"{args.name}_train.jsonl"
        with path.open("w", encoding="utf-8") as fh:
            for i, p in zip(ids, P, strict=True):
                fh.write(
                    json.dumps(
                        {
                            "example_id": i,
                            "judge": args.name,
                            "dist": [round(float(v), 6) for v in p],
                            "parsed_severity": int(p.argmax()) + 1,
                        }
                    )
                    + "\n"
                )
        log(f"OOF argmax MAE {np.abs(P.argmax(1) + 1 - y).mean():.3f} | wrote {path}")
    else:
        # nested: for each outer fold k, inner OOF on outer-train (4 fits by the other locked folds) + outer fit
        res = {}
        for k in np.unique(f):
            outer_tr, outer_te = np.flatnonzero(f != k), np.flatnonzero(f == k)
            inner = np.zeros((len(y), 5))
            for j in np.unique(f[outer_tr]):
                itr = outer_tr[f[outer_tr] != j]
                ite = outer_tr[f[outer_tr] == j]
                log(f"outer {k} inner {j}: fit {len(itr)} -> predict {len(ite)}")
                inner[ite] = fit(itr, ite)
            log(f"outer {k}: fit {len(outer_tr)} -> predict {len(outer_te)}")
            te_p = fit(outer_tr, outer_te)
            res[int(k)] = {
                "inner": {ids[i]: inner[i].tolist() for i in outer_tr},
                "test": {ids[i]: te_p[n].tolist() for n, i in enumerate(outer_te)},
            }
            (out_dir / f"{args.name}_nested.json").write_text(json.dumps(res), encoding="utf-8")
        log(f"wrote {out_dir / (args.name + '_nested.json')}")


if __name__ == "__main__":
    main()
