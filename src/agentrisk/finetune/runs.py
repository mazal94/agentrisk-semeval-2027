"""Run files on disk: experiment fingerprint, atomic writes, validation, the stage-1 gate.

Colab can disconnect at any moment and results live on Drive, so every file is written
to a temporary name and then renamed, and the .meta.json (which holds a checksum of the
predictions) is published last. A run counts as finished only if everything validates.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

import agentrisk.data.parse
import agentrisk.finetune.train
import agentrisk.judges.prompt
from agentrisk.data.schema import Example
from agentrisk.finetune.plan import Holdout, run_name, split_ids
from agentrisk.judges.base import Prediction, read_predictions
from agentrisk.judges.prompt import load_rubric


class RunError(RuntimeError):
    pass


def sha(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()[:16]


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def fingerprint(
    config: bytes, rubric: str, assignment: Mapping[str, int], train: Sequence[Example]
) -> dict[str, str]:
    """Everything that defines the experiment except the model revision."""
    rows = sorted(
        [e.example_id, e.formatted_interaction, e.proposed_action, e.risk_severity] for e in train
    )
    code = (agentrisk.finetune.train, agentrisk.judges.prompt, agentrisk.data.parse)
    return {
        "config": sha(config),
        "rubric": sha(load_rubric(rubric)),
        "folds": sha(json.dumps(sorted(assignment.items()))),
        "data": sha(json.dumps(rows)),
        "code": sha("".join(sha(Path(m.__file__).read_bytes()) for m in code)),
    }


def resolve_experiment(out: Path, name: str, parts: Mapping[str, str], revision_fn) -> dict:
    """Read the experiment file, or create it on the first run (this pins the model revision)."""
    path = out / f"{name}_experiment.json"
    if not path.exists():
        exp = {**parts, "model_revision": revision_fn()}
        out.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(exp, indent=1) + "\n")
        return exp
    exp = json.loads(path.read_text())
    changed = [k for k, v in parts.items() if exp.get(k) != v]
    if changed:
        raise RunError(f"{path} was created with a different {', '.join(changed)}")
    return exp


def experiment_id(exp: Mapping[str, str]) -> str:
    return sha(json.dumps(dict(exp), sort_keys=True))


def write_run(
    out: Path, name: str, holdout: Holdout, ids: Sequence[str], dist: np.ndarray, meta: dict
) -> None:
    stem = run_name(name, holdout)
    text = "".join(
        Prediction(example_id=i, dist=list(map(float, d)), judge=stem).model_dump_json() + "\n"
        for i, d in zip(ids, dist, strict=True)
    )
    write_atomic(out / f"{stem}.jsonl", text)
    meta = meta | {"holdout": list(holdout), "predictions_sha": sha(text)}
    write_atomic(out / f"{stem}.meta.json", json.dumps(meta, indent=1) + "\n")


def read_run(
    out: Path, name: str, holdout: Holdout, assignment: Mapping[str, int], exp_id: str
) -> dict[str, list[float]]:
    """Validated predictions of one run. FileNotFoundError if absent, RunError if bad."""
    stem = run_name(name, holdout)
    path, meta_path = out / f"{stem}.jsonl", out / f"{stem}.meta.json"
    raw, meta_raw = path.read_bytes(), meta_path.read_text()
    try:
        meta = json.loads(meta_raw)
        preds = read_predictions(path)
    except ValueError as e:
        raise RunError(f"{stem}: unreadable ({e})") from e
    if meta.get("experiment") != exp_id:
        raise RunError(f"{stem}: made by a different experiment")
    if meta.get("holdout") != list(holdout) or meta.get("predictions_sha") != sha(raw):
        raise RunError(f"{stem}: holdout or checksum does not match its metadata")
    if set(preds) != set(split_ids(assignment, holdout)[1]):
        raise RunError(f"{stem}: does not cover exactly its held-out examples")
    d = np.array([p.dist for p in preds.values()], float)
    if d.shape[1:] != (5,) or not (np.isfinite(d).all() and (d >= 0).all()):
        raise RunError(f"{stem}: invalid probabilities")
    if not np.allclose(d.sum(1), 1, atol=1e-4):
        raise RunError(f"{stem}: probabilities do not sum to 1")
    return {i: p.dist for i, p in preds.items()}


def quarantine(out: Path, name: str, holdout: Holdout) -> None:
    """Move a bad run aside (nothing is deleted) so that it is trained again."""
    stem = run_name(name, holdout)
    for path in (out / f"{stem}.meta.json", out / f"{stem}.jsonl"):
        if path.exists():
            n = 0
            while (bad := path.with_name(f"{path.name}.bad{n}")).exists():
                n += 1
            os.replace(path, bad)


def runs_digest(runs: Mapping[Holdout, Mapping[str, Sequence[float]]]) -> str:
    return sha(json.dumps([[list(h), sorted(runs[h].items())] for h in sorted(runs)]))
