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


_META = ("split", "scenario_group")


def _example(r: dict, split: str | None, group: str | None) -> Example:
    fields = {k: r.get(k) for k in Example.model_fields if k in r and k not in _META}
    return Example(**fields, split=split, scenario_group=group)


def load_local(
    data_files: list[Path], manifest_path: Path | None, default_split: str | None = None
) -> list[Example]:
    """Local files. Split comes from the row, then the manifest, then `default_split`
    (e.g. "test" for an unlabeled three-column file with no manifest)."""
    manifest = read_manifest(manifest_path) if manifest_path else {}
    out: list[Example] = []
    for f in data_files:
        for r in _read_records(f):
            m = manifest.get(r["example_id"], {})
            split = r.get("split") or m.get("split") or default_split
            out.append(_example(r, split, r.get("scenario_group") or m.get("scenario_group")))
    return out


def load_test_dir(folder: Path) -> list[Example]:
    """The released test inputs: one JSON/JSONL file alone in its folder, labels removed.

    Refuses anything else, because a stray train row or a file with other splits would
    otherwise change the target set without an error.
    """
    files = sorted(p for p in Path(folder).iterdir() if not p.name.startswith("."))
    if len(files) != 1 or files[0].suffix not in {".json", ".jsonl"}:
        raise ValueError(f"{folder} must hold exactly one .json/.jsonl file, found {files}")
    out = strip_labels(load_local(files, None, "test"))
    if other := {e.split for e in out} - {"test"}:
        raise ValueError(f"{files[0]}: rows of other splits {sorted(other)}")
    if len({e.example_id for e in out}) != len(out):
        raise ValueError(f"{files[0]}: duplicate example_id")
    if empty := [e.example_id for e in out if not e.proposed_action.strip()]:
        raise ValueError(f"{files[0]}: empty proposed_action in {empty[:3]}")
    if not out:
        raise ValueError(f"{files[0]}: no rows")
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
            out.append(_example(r, m.get("split", split_name), m.get("scenario_group")))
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
