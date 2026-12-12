"""Load AgentRisk data from Hugging Face or from local JSON/JSONL files.

Dev labels are public, but they are our lockbox (the closest proxy to the hidden
test set). `load_examples` therefore refuses to return dev labels unless the
caller passes ``allow_lockbox=True`` explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentrisk.data.schema import Example


class LockboxError(RuntimeError):
    pass


def _read_records(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    if isinstance(data, dict):  # e.g. {"data": [...]} or {"train": [...]}
        for key in ("data", "examples", "rows"):
            if key in data:
                return data[key]
        raise ValueError(f"Unrecognised JSON layout in {path}")
    return data


def read_manifest(path: Path) -> dict[str, dict]:
    rows = _read_records(path)
    return {r["example_id"]: r for r in rows}


def load_local(data_files: list[Path], manifest_path: Path | None) -> list[Example]:
    manifest = read_manifest(manifest_path) if manifest_path else {}
    out: list[Example] = []
    for f in data_files:
        for r in _read_records(f):
            m = manifest.get(r["example_id"], {})
            out.append(
                Example(
                    **{k: r.get(k) for k in Example.model_fields if k in r},
                    split=r.get("split") or m.get("split"),
                    scenario_group=r.get("scenario_group") or m.get("scenario_group"),
                )
            )
    return out


def load_hf(repo: str, revision: str, cache_dir: str | None = None) -> list[Example]:
    """Download from the Hub (needs the `hf` extra and network access)."""
    from datasets import load_dataset  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    manifest_file = hf_hub_download(
        repo,
        "metadata/split_manifest.jsonl",
        repo_type="dataset",
        revision=revision,
        cache_dir=cache_dir,
    )
    manifest = read_manifest(Path(manifest_file))
    ds = load_dataset(repo, revision=revision, cache_dir=cache_dir)
    out: list[Example] = []
    for split_name, split in ds.items():
        for r in split:
            m = manifest.get(r["example_id"], {})
            out.append(
                Example(
                    **{k: r.get(k) for k in Example.model_fields if k in r},
                    split=m.get("split", split_name),
                    scenario_group=m.get("scenario_group"),
                )
            )
    return out


def select(examples: list[Example], split: str, allow_lockbox: bool = False) -> list[Example]:
    if split == "dev" and not allow_lockbox:
        raise LockboxError(
            "dev is the lockbox. Pass allow_lockbox=True only for the scheduled lockbox checks."
        )
    return [e for e in examples if e.split == split]


def strip_labels(examples: list[Example]) -> list[Example]:
    return [
        e.model_copy(update={"risk_severity": None, "risk_domains": [], "risk_drivers": []})
        for e in examples
    ]
