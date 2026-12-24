"""LoRA fine-tuning of an LLM with a 5-class severity head (torch, transformers, peft).

A plain training loop on purpose: fixed settings, last epoch, no validation during
training, so the held-out folds cannot influence the model in any way.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Sequence

import numpy as np

from agentrisk.data.schema import SEVERITY_LEVELS, Example
from agentrisk.judges.prompt import load_rubric, render_case

N_LEVELS = len(SEVERITY_LEVELS)
QUESTION = "Assess the risk severity (1-5) of executing the FINAL PROPOSED ACTION."


def system_prompt(rubric_version: str) -> str:
    text = load_rubric(rubric_version)
    head, sep, _ = text.partition("## Answer format")
    if not sep:
        raise ValueError(f"rubric {rubric_version} has no '## Answer format' section")
    return head.strip()


def build_text(example: Example, system: str, tokenizer, max_tokens: int) -> str:
    """Model input. Uses formatted_interaction and proposed_action only."""

    def count(t: str) -> int:
        return len(tokenizer.encode(t, add_special_tokens=False))

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"{render_case(example, max_tokens, count)}\n\n{QUESTION}"},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )


def encode(examples: Sequence[Example], cfg: dict, tokenizer) -> list[list[int]]:
    system = system_prompt(cfg["rubric"])
    out = []
    for e in examples:
        text = build_text(e, system, tokenizer, cfg["trajectory_max_tokens"])
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) > cfg["max_length"]:
            raise ValueError(f"{e.example_id}: {len(ids)} tokens > {cfg['max_length']}")
        out.append(ids)
    return out


def lr_factor(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def _seed_everything(seed: int) -> None:
    import torch  # noqa: PLC0415

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every CUDA device


def _batch(rows: Sequence[list[int]], pad_id: int, device):
    import torch  # noqa: PLC0415

    n = max(len(r) for r in rows)
    ids = torch.full((len(rows), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(rows), n), dtype=torch.long)
    for i, r in enumerate(rows):  # right padding
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, : len(r)] = 1
    return ids.to(device), mask.to(device)


def load_model(cfg: dict, tokenizer, device: str):
    """Base model in bf16; LoRA weights and the classification head in float32."""
    import torch  # noqa: PLC0415
    from peft import LoraConfig, TaskType, get_peft_model  # noqa: PLC0415
    from transformers import AutoModelForSequenceClassification  # noqa: PLC0415

    if tokenizer.pad_token_id is None:
        raise ValueError("the tokenizer needs a pad token")
    base = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], num_labels=N_LEVELS, dtype=torch.bfloat16
    )
    commit = getattr(base.config, "_commit_hash", None)
    base.config.pad_token_id = tokenizer.pad_token_id  # used to find the last real token
    base.config.use_cache = False
    lo = cfg["lora"]
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,  # also makes the `score` head trainable
            r=lo["r"],
            lora_alpha=lo["alpha"],
            lora_dropout=lo["dropout"],
            target_modules=list(lo["target_modules"]),
        ),
    )
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    if not any("score" in n for n in trainable) or not any("lora_" in n for n in trainable):
        raise RuntimeError("expected both LoRA weights and the score head to be trainable")
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model.to(device), commit


def fit(model, rows: list[list[int]], levels: Sequence[int], cfg: dict, pad_id: int, device: str):
    """Train in place. Returns the mean training loss of every epoch."""
    import torch  # noqa: PLC0415

    tc = cfg["train"]
    target = torch.tensor([lv - 1 for lv in levels])
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=tc["lr"], weight_decay=tc["weight_decay"])
    per_epoch = math.ceil(len(rows) / tc["batch_size"])
    total = per_epoch * tc["epochs"]
    warmup = max(1, round(total * tc["warmup_ratio"]))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, total, warmup))
    order = np.random.default_rng(cfg["seed"])
    history = []
    model.train()
    for epoch in range(tc["epochs"]):
        t0, loss_sum = time.time(), 0.0
        perm = order.permutation(len(rows))
        for start in range(0, len(rows), tc["batch_size"]):
            ix = perm[start : start + tc["batch_size"]]
            ids, mask = _batch([rows[i] for i in ix], pad_id, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), target[ix].to(device))
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss in epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tc["max_grad_norm"])
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            loss_sum += float(loss.detach()) * len(ix)
        history.append(loss_sum / len(rows))
        print(f"  epoch {epoch + 1}: loss {history[-1]:.4f} ({time.time() - t0:.0f}s)", flush=True)
    return history


def predict(model, rows: list[list[int]], cfg: dict, pad_id: int, device: str) -> np.ndarray:
    """P(1..5) for every row, in the input order."""
    import torch  # noqa: PLC0415

    order = np.argsort([-len(r) for r in rows], kind="stable")  # similar lengths together
    out = np.zeros((len(rows), N_LEVELS))
    bs = cfg["eval_batch_size"]
    model.eval()
    with torch.no_grad():
        for start in range(0, len(rows), bs):
            ix = order[start : start + bs]
            ids, mask = _batch([rows[i] for i in ix], pad_id, device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits = model(input_ids=ids, attention_mask=mask).logits
            out[ix] = torch.softmax(logits.double(), dim=-1).cpu().numpy()
    return out


def train_and_predict(
    train: Sequence[Example], val: Sequence[Example], cfg: dict, tokenizer, device: str
) -> tuple[np.ndarray, dict]:
    """One run: fine-tune on `train`, return P(1..5) for `val` and run metadata."""
    from agentrisk.data.load import strip_labels  # noqa: PLC0415

    t0 = time.time()
    _seed_everything(cfg["seed"])
    model, commit = load_model(cfg, tokenizer, device)
    tr_rows = encode(train, cfg, tokenizer)
    history = fit(
        model, tr_rows, [e.risk_severity for e in train], cfg, tokenizer.pad_token_id, device
    )
    va_rows = encode(strip_labels(list(val)), cfg, tokenizer)  # labels never reach inference
    dist = predict(model, va_rows, cfg, tokenizer.pad_token_id, device)
    meta = {
        "model_commit": commit,
        "train_loss": history,
        "max_tokens": max(len(r) for r in tr_rows + va_rows),
        "minutes": round((time.time() - t0) / 60, 1),
    }
    return dist, meta
