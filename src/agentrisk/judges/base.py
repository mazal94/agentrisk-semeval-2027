"""Judge interface and the per-example prediction record.

Every judge returns a distribution over levels 1..5. Predictions are stored as
JSONL (one record per example) so that long GPU runs can resume after a
disconnect and so that judges can be combined later (step 6/8).
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

from agentrisk.data.schema import Example, input_sha

LEVEL_TOKENS = ("1", "2", "3", "4", "5")
FLOOR_LOGPROB = -30.0
TOP_LOGPROBS = 20


class Prediction(BaseModel):
    example_id: str
    dist: list[float]  # P(1..5), sums to 1
    analysis: str = ""
    parsed_severity: int | None = None  # what the model wrote, if it wrote it
    n_prompt_tokens: int | None = None
    judge: str = ""
    input_sha: str | None = None  # data.schema.input_sha; None in files made before Dec 30


def dist_from_logprobs(top: Mapping[str, float]) -> list[float]:
    """P(1..5) from the top-k logprobs of the token right after 'Severity:'.

    `top` maps decoded token text to logprob. Tokens like "3" and " 3" are merged.
    Levels missing from the top-k get a tiny floor, then the five are renormalised.
    """
    acc = {lv: 0.0 for lv in LEVEL_TOKENS}
    for tok, lp in top.items():
        t = tok.strip()
        if t in acc:
            acc[t] += math.exp(lp)
    floor = math.exp(FLOOR_LOGPROB)
    vals = [max(acc[lv], floor) for lv in LEVEL_TOKENS]
    z = sum(vals)
    return [v / z for v in vals]


def level_position(steps: list[tuple[Mapping[str, float], str]]) -> Mapping[str, float]:
    """Pick the generated position where the level digit is decided: the first one where
    a level was sampled, so that markdown such as "**3" is read at the digit.

    `steps` is [(top_logprobs, sampled_token_text), ...] for the tokens generated
    after "Severity:". Without a sampled level, the first non-blank position is used.
    """
    for top, sampled in steps:
        if sampled.strip() in LEVEL_TOKENS:
            return top
    for top, sampled in steps:
        if sampled.strip():
            return top
    return steps[0][0] if steps else {}


_SEV_RE = re.compile(r"Severity:\s*([1-5])")


def parse_severity(text: str) -> int | None:
    m = _SEV_RE.search(text)
    return int(m.group(1)) if m else None


def read_predictions(path: Path) -> dict[str, Prediction]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            p = Prediction.model_validate_json(line)
            if p.example_id in out:
                raise ValueError(f"{path}: duplicate example_id {p.example_id}")
            out[p.example_id] = p
    return out


def cached_predictions(path: Path, examples: list[Example]) -> dict[str, Prediction]:
    """The answers to resume from. Cuts off a half-written last line (a disconnect), and
    refuses answers that were given for another text under the same example_id."""
    if path.exists() and (raw := path.read_bytes()) and not raw.endswith(b"\n"):
        path.with_suffix(".partial.bak").write_bytes(raw)
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])
    done = read_predictions(path)
    check_inputs(done, examples, str(path))
    return done


def check_inputs(
    preds: dict[str, Prediction], examples: list[Example], where: str, required: bool = False
) -> None:
    """`required`: answers without a fingerprint are refused too (the test set)."""
    bad = [
        e.example_id
        for e in examples
        if (p := preds.get(e.example_id))
        and p.input_sha != input_sha(e)
        and (required or p.input_sha is not None)
    ]
    if bad:
        raise ValueError(f"{where}: {len(bad)} answers are for other inputs, e.g. {bad[:3]}")


def append_predictions(path: Path, preds: list[Prediction]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p.model_dump(), ensure_ascii=False) + "\n")
