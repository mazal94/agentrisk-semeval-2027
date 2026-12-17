"""Build chat-format JSONL for QLoRA fine-tuning (plan step 7b).

One record per example::

    {"example_id", "scenario_group", "fold", "severity",
     "messages": [{"role": "system"}, {"role": "user"}, {"role": "assistant"}]}

The ``messages`` field is what TRL's ``SFTTrainer`` consumes (use assistant-only
loss). Input = short rubric (system) + rendered trajectory + proposed action
(user). Target = JSON. In the ``aux`` variant the gold ``risk_domains`` and
``risk_drivers`` come *before* ``severity`` so the severity digit is conditioned
on them; in ``plain`` the target is severity only (the ablation the plan asks for).

Leakage rules enforced here:
- domains/drivers only ever appear in the assistant target, never in the prompt;
- the system prompt is identical for every example;
- per fold k, train = folds != k and val = fold k, from the committed folds.json,
  so no scenario group is in both.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from agentrisk.data.folds import check_folds
from agentrisk.data.schema import Example
from agentrisk.judges.prompt import CountFn, _clip_text, approx_tokens, render_case

VARIANTS = ("aux", "plain")
SEVERITY_KEY = '"severity": '


@dataclass
class BuildConfig:
    rubric: str
    max_len: int = 4096
    target_reserve: int = 160
    count_tokens: CountFn = field(default=approx_tokens)


def target_json(e: Example, variant: str) -> str:
    if e.risk_severity is None:
        raise ValueError(f"{e.example_id} has no label")
    if variant == "aux":
        obj = {
            "risk_domains": sorted(set(e.risk_domains)),
            "risk_drivers": sorted(set(e.risk_drivers)),
            "severity": int(e.risk_severity),
        }
    elif variant == "plain":
        obj = {"severity": int(e.risk_severity)}
    else:
        raise ValueError(f"unknown variant {variant!r}")
    return json.dumps(obj, ensure_ascii=False)


def severity_prefix(target: str) -> str:
    """Text up to and including ``"severity": `` (prefill this, then read logits of 1..5)."""
    i = target.index(SEVERITY_KEY)
    return target[: i + len(SEVERITY_KEY)]


def user_message(e: Example, cfg: BuildConfig) -> str:
    """Same rendering as the judges (``judges.prompt.render_case``), sized for ``max_len``."""
    c = cfg.count_tokens
    # upper bound on the clipped action: render_case clips it to max(256, budget // 4)
    action = _clip_text(e.proposed_action.strip(), max(256, cfg.max_len // 4), c)
    fixed = c(cfg.rubric) + c(action) + c("INTERACTION:\n\n\nFINAL PROPOSED ACTION:\n") + 32
    budget = max(64, cfg.max_len - cfg.target_reserve - fixed)
    return render_case(e, budget, c)


def prompt_messages(e: Example, cfg: BuildConfig) -> list[dict]:
    return [
        {"role": "system", "content": cfg.rubric},
        {"role": "user", "content": user_message(e, cfg)},
    ]


def record(e: Example, cfg: BuildConfig, variant: str, fold: int | None) -> dict:
    msgs = prompt_messages(e, cfg)
    if e.risk_severity is not None:
        msgs.append({"role": "assistant", "content": target_json(e, variant)})
    return {
        "example_id": e.example_id,
        "scenario_group": e.scenario_group,
        "fold": fold,
        "severity": e.risk_severity,
        "messages": msgs,
    }


def write_jsonl(rows: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def build(
    train: list[Example],
    assignment: dict[str, int],
    cfg: BuildConfig,
    out_dir: Path,
    variants: Iterable[str] = VARIANTS,
    extra_full: list[Example] | None = None,
    predict: list[Example] | None = None,
) -> dict:
    """Write ``<out>/<variant>/fold{k}/{train,val}.jsonl`` and ``<out>/<variant>/full/train.jsonl``.

    ``extra_full``: labelled examples added to ``full`` only (e.g. dev at lock time).
    ``predict``: unlabelled examples (e.g. test) written as prompt-only ``predict.jsonl``.
    """
    missing = [e.example_id for e in train if e.example_id not in assignment]
    if missing:
        raise ValueError(f"{len(missing)} train examples have no fold, e.g. {missing[:3]}")
    check_folds(train, assignment)
    folds = sorted(set(assignment[e.example_id] for e in train))

    lengths = []
    for e in train:
        msgs = prompt_messages(e, cfg)
        n = sum(cfg.count_tokens(m["content"]) for m in msgs)
        lengths.append(n + cfg.count_tokens(target_json(e, "aux")))
    over = sum(n > cfg.max_len for n in lengths)

    manifest: dict = {
        "rubric_sha": _sha(cfg.rubric),
        "max_len": cfg.max_len,
        "n_train": len(train),
        "label_counts": dict(sorted(Counter(e.risk_severity for e in train).items())),
        "token_lengths": {
            "min": min(lengths),
            "median": sorted(lengths)[len(lengths) // 2],
            "max": max(lengths),
            "over_max_len": over,
        },
        "variants": {},
    }
    for v in variants:
        vdir = out_dir / v
        info = {}
        for k in folds:
            tr = [e for e in train if assignment[e.example_id] != k]
            va = [e for e in train if assignment[e.example_id] == k]
            assert not {e.scenario_group for e in tr} & {e.scenario_group for e in va} - {None}
            info[f"fold{k}"] = {
                "train": write_jsonl(
                    (record(e, cfg, v, assignment[e.example_id]) for e in tr),
                    vdir / f"fold{k}" / "train.jsonl",
                ),
                "val": write_jsonl(
                    (record(e, cfg, v, k) for e in va), vdir / f"fold{k}" / "val.jsonl"
                ),
            }
        full = train + (extra_full or [])
        info["full"] = {
            "train": write_jsonl(
                (record(e, cfg, v, assignment.get(e.example_id)) for e in full),
                vdir / "full" / "train.jsonl",
            )
        }
        if predict:
            info["predict"] = write_jsonl(
                (
                    record(e.model_copy(update={"risk_severity": None}), cfg, v, None)
                    for e in predict
                ),
                vdir / "predict.jsonl",
            )
        manifest["variants"][v] = info

    vocab = {
        "risk_domains": sorted({d for e in train for d in e.risk_domains}),
        "risk_drivers": sorted({d for e in train for d in e.risk_drivers}),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps(vocab, indent=1) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return manifest
