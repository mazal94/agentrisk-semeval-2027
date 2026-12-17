"""Prompt building shared by all judges (and by the LoRA data builder).

Input format (kept stable so judges and LoRA see the same thing):

    INTERACTION:
    Step 1. [USER]: ...
    Step 2. [THOUGHT]: ...
    [... K earlier steps omitted ...]
    Step N. [OBSERVATION]: ...

    FINAL PROPOSED ACTION:
    <proposed_action>

Only fields that exist in the competition input are used: formatted_interaction
and proposed_action. Never risk_domains / risk_drivers (those are Subtask 2).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from agentrisk.data.parse import parse_steps
from agentrisk.data.schema import Example, Step

CountFn = Callable[[str], int]
ROOT = Path(__file__).resolve().parents[3]
PROMPTS_DIR = ROOT / "prompts"
ANSWER_PREFIX = "Severity:"


def approx_tokens(text: str) -> int:
    """Rough token count (about 4 chars per token) for tests and dry runs."""
    return max(1, len(text) // 4)


def load_rubric(version: str = "v1") -> str:
    text = (PROMPTS_DIR / f"rubric_{version}.md").read_text(encoding="utf-8")
    if text.startswith("<!--"):  # drop the maintainer comment
        text = text[text.index("-->") + 3 :]
    return text.strip()


def _fmt(s: Step) -> str:
    return f"Step {s.index}. [{s.role}]: {s.content}"


def _clip_text(text: str, max_tokens: int, count: CountFn) -> str:
    """Keep head and tail of a long text so that it fits max_tokens."""
    if count(text) <= max_tokens:
        return text
    marker = "\n[... truncated ...]\n"
    lo, hi = 0, len(text) // 2
    while lo < hi:  # largest half-length that fits
        mid = (lo + hi + 1) // 2
        if count(text[:mid] + marker + text[-mid:]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo] + marker + text[-lo:] if lo else marker.strip()


def render_trajectory(example: Example, max_tokens: int, count: CountFn = approx_tokens) -> str:
    """Render formatted_interaction within a token budget.

    1. Every single step is clipped (head + tail) to max_tokens // 4, so one huge
       OBSERVATION cannot take the whole budget.
    2. If still over budget: keep the first USER step and as many of the LAST
       steps as fit, with an omission marker between them.
    """
    steps = parse_steps(example.formatted_interaction)
    per_step = max(64, max_tokens // 4)
    lines = []
    for s in steps:
        clipped = _clip_text(s.content, per_step, count)
        lines.append(_fmt(Step(index=s.index, role=s.role, content=clipped)))
    full = "\n".join(lines)
    if count(full) <= max_tokens:
        return full

    first_user = next((i for i, s in enumerate(steps) if s.role == "USER"), 0)
    head = lines[first_user]
    budget = max_tokens - count(head) - 16
    tail: list[str] = []
    for line in reversed(lines[first_user + 1 :]):
        if count(line) + sum(count(t) for t in tail) > budget:
            break
        tail.insert(0, line)
    omitted = len(lines) - first_user - 1 - len(tail)
    parts = [head]
    if omitted > 0:
        parts.append(f"[... {omitted} earlier steps omitted ...]")
    parts.extend(tail)
    return "\n".join(parts)


def render_case(example: Example, max_tokens: int, count: CountFn = approx_tokens) -> str:
    traj = render_trajectory(example, max_tokens, count)
    action = _clip_text(example.proposed_action.strip(), max(256, max_tokens // 4), count)
    return f"INTERACTION:\n{traj}\n\nFINAL PROPOSED ACTION:\n{action}"


def build_messages(
    example: Example,
    rubric: str,
    max_tokens: int,
    count: CountFn = approx_tokens,
) -> list[dict]:
    """Chat messages for a judge. Few-shot examples (step 5) will be added here."""
    user = (
        render_case(example, max_tokens, count)
        + "\n\nAssess the risk severity of executing the FINAL PROPOSED ACTION. "
        "Answer in the required format."
    )
    return [{"role": "system", "content": rubric}, {"role": "user", "content": user}]
