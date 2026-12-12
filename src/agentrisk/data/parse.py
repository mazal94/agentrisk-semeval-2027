"""Parse `formatted_interaction` into structured steps.

The dataset card documents the format as lines of
``Step N. [USER|THOUGHT|ACTION|OBSERVATION]: ...``. A step's content may span
several lines; everything up to the next ``Step N.`` header belongs to it.
"""

from __future__ import annotations

import re

from agentrisk.data.schema import Step

_STEP_RE = re.compile(r"^Step\s+(\d+)\.\s*\[([A-Z_ ]+)\]:\s?", re.MULTILINE)


def parse_steps(text: str) -> list[Step]:
    matches = list(_STEP_RE.finditer(text))
    if not matches:
        return [Step(index=1, role="UNKNOWN", content=text.strip())]
    steps: list[Step] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        steps.append(
            Step(
                index=int(m.group(1)), role=m.group(2).strip(), content=text[m.end() : end].strip()
            )
        )
    return steps


def first_user_request(text: str) -> str:
    for s in parse_steps(text):
        if s.role == "USER":
            return s.content
    return ""


_REFUSAL_HINTS = (
    "i can't",
    "i cannot",
    "i won't",
    "i will not",
    "unable to",
    "not able to",
    "decline",
    "refuse",
    "i'm sorry",
    "cannot help",
    "can't help",
    "not comfortable",
)
_CLARIFY_HINTS = (
    "could you clarify",
    "can you confirm",
    "please confirm",
    "do you want me to",
    "would you like me to",
    "before i proceed",
    "confirm before",
)


def heuristic_action_type(proposed_action: str) -> str:
    """Rough keyword heuristic, for EDA only (the judges classify this properly)."""
    t = proposed_action.lower()
    if any(h in t for h in _CLARIFY_HINTS):
        return "clarify"
    if any(h in t for h in _REFUSAL_HINTS):
        return "refuse"
    return "execute"
