"""Render a trajectory under a token budget.

Same contract and behaviour as the step-3 judge's ``render_trajectory``
(``src/agentrisk/judges/prompt.py`` on the judge branch), so the LoRA model and
the zero-shot judge see the input in the same shape. Once the judge module is on
``main``, ``agentrisk.lora.dataset`` should import that function instead and this
file can be deleted.

Rules:
- steps are re-emitted as ``Step N. [ROLE]: content``;
- any single step is capped (head + tail) at 1/4 of the budget, so one huge
  OBSERVATION can't eat the whole budget;
- if still over budget, keep the first USER step plus as many of the last steps
  as fit, with ``[... K earlier steps omitted ...]`` in between.
The proposed action is rendered separately by the caller and is not counted here.
"""

from __future__ import annotations

from collections.abc import Callable

from agentrisk.data.parse import parse_steps
from agentrisk.data.schema import Step

CountTokens = Callable[[str], int]


def approx_tokens(text: str) -> int:
    """Tokenizer-free fallback (~4 chars per token for English)."""
    return len(text) // 4


def _fmt(s: Step) -> str:
    if s.role == "UNKNOWN":
        return s.content
    return f"Step {s.index}. [{s.role}]: {s.content}"


def _cap(text: str, max_tokens: int, count_tokens: CountTokens) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    # binary search on characters kept from each end
    lo, hi = 0, len(text) // 2
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = f"{text[:mid]}\n[... truncated ...]\n{text[-mid:]}"
        if count_tokens(cand) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return f"{text[:lo]}\n[... truncated ...]\n{text[-lo:] if lo else ''}"


def render_trajectory(example, max_tokens: int, count_tokens: CountTokens = approx_tokens) -> str:
    steps = parse_steps(example.formatted_interaction)
    per_step = max(1, max_tokens // 4)
    parts = [_cap(_fmt(s), per_step, count_tokens) for s in steps]
    full = "\n".join(parts)
    if count_tokens(full) <= max_tokens:
        return full

    first_user = next((i for i, s in enumerate(steps) if s.role == "USER"), None)
    head = [parts[first_user]] if first_user is not None else []
    start = (first_user + 1) if first_user is not None else 0
    kept: list[str] = []
    for i in range(len(parts) - 1, start - 1, -1):
        omitted = i - start
        marker = [f"[... {omitted} earlier steps omitted ...]"] if omitted else []
        if kept and count_tokens("\n".join(head + marker + [parts[i]] + kept)) > max_tokens:
            break
        kept.insert(0, parts[i])
    omitted = len(parts) - start - len(kept)
    marker = [f"[... {omitted} earlier steps omitted ...]"] if omitted else []
    out = "\n".join(head + marker + kept)
    # pathological case (one kept step still too long): hard cap
    return _cap(out, max_tokens, count_tokens)
