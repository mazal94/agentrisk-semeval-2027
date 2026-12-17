"""Step 2a: token budget of the judge prompt, measured with the model's tokenizer.

Answers: how long are trajectories in tokens, how many exceed a given cap, and
how long is the full (untruncated) judge prompt. Runs on CPU; only the
tokenizer is downloaded.
"""

from __future__ import annotations

import numpy as np

from agentrisk.data.schema import Example
from agentrisk.judges.prompt import CountFn, build_messages, render_case

CAPS = (2048, 4096, 6000, 8192, 12000, 16000)
PCTS = (50, 75, 90, 95, 99, 100)


def _summary(values: list[int]) -> dict:
    v = np.asarray(values)
    return {f"p{p}": int(np.percentile(v, p)) for p in PCTS} | {"mean": int(v.mean())}


def token_budget(examples: list[Example], rubric: str, count: CountFn) -> dict:
    big = 10**9  # no truncation
    traj = [count(e.formatted_interaction) for e in examples]
    action = [count(e.proposed_action) for e in examples]
    rubric_toks = count(rubric)
    full = [
        rubric_toks + count(build_messages(e, rubric, big, count)[1]["content"]) for e in examples
    ]
    by_level: dict[int, list[int]] = {}
    for e, t in zip(examples, traj, strict=True):
        if e.risk_severity is not None:
            by_level.setdefault(e.risk_severity, []).append(t)
    return {
        "n": len(examples),
        "rubric_tokens": rubric_toks,
        "trajectory": _summary(traj),
        "proposed_action": _summary(action),
        "full_prompt_untruncated": _summary(full),
        "share_over_cap": {c: round(float(np.mean(np.asarray(full) > c)), 3) for c in CAPS},
        "trajectory_median_by_level": {k: int(np.median(v)) for k, v in sorted(by_level.items())},
    }


def truncation_check(examples: list[Example], cap: int, count: CountFn) -> dict:
    """After render_case at `cap`, how many cases still exceed it, and by how much."""
    lens = [count(render_case(e, cap, count)) for e in examples]
    return {"cap": cap, "max_rendered": max(lens), "n_over": int(sum(x > cap * 1.3 for x in lens))}
