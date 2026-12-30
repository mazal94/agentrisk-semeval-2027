"""Write and validate Codabench submissions for Subtask 1.

Format (Codabench submission guide): a ZIP with `predictions.jsonl` at its root,
one JSON object per line: {"example_id": "...", "risk_severity": <int 1..5>}.
Floats, booleans, prose and out-of-range values fail validation, and every
expected example_id must appear exactly once.
"""

from __future__ import annotations

import json
import operator
import zipfile
from pathlib import Path


class SubmissionError(ValueError):
    pass


def validate_predictions(preds: dict[str, int], expected_ids: list[str]) -> None:
    if len(set(expected_ids)) != len(expected_ids):
        raise SubmissionError("duplicate example_id in the expected ids")
    missing = set(expected_ids) - set(preds)
    extra = set(preds) - set(expected_ids)
    if missing or extra:
        raise SubmissionError(f"missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")
    for eid, v in preds.items():
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            raise SubmissionError(f"{eid}: risk_severity must be an int in 1..5, got {v!r}")


def write_submission(preds: dict[str, int], expected_ids: list[str], zip_path: Path) -> Path:
    try:  # numpy integers become int; floats are refused, never truncated
        preds = {k: v if isinstance(v, bool) else operator.index(v) for k, v in preds.items()}
    except TypeError as err:
        raise SubmissionError(f"risk_severity must be an int: {err}") from err
    validate_predictions(preds, expected_ids)
    lines = [json.dumps({"example_id": eid, "risk_severity": preds[eid]}) for eid in expected_ids]
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("predictions.jsonl", "\n".join(lines) + "\n")
    return zip_path


def read_submission(zip_path: Path) -> dict[str, int]:
    with zipfile.ZipFile(zip_path) as zf:
        if "predictions.jsonl" not in zf.namelist():
            raise SubmissionError("predictions.jsonl must be at the ZIP root")
        text = zf.read("predictions.jsonl").decode("utf-8")
    out: dict[str, int] = {}
    for line in text.splitlines():
        if line.strip():
            r = json.loads(line)
            if r["example_id"] in out:
                raise SubmissionError(f"duplicate id {r['example_id']}")
            out[r["example_id"]] = r["risk_severity"]
    return out
