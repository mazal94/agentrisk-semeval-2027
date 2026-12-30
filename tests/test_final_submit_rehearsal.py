"""Synthetic end-to-end rehearsal of the test-day pipeline (scripts/final_submit.py).

No GPU, no HF, no real data: synthetic train examples with labels, a synthetic
three-column test file (the format the organizers announced), and synthetic judge
outputs whose distributions are built from hidden test labels. If the pipeline keeps
ids aligned, the predictions recover those hidden labels; if it scrambles or drops
rows, they don't.
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from agentrisk.data.schema import Example, input_sha
from agentrisk.judges.base import Prediction
from agentrisk.submit.write import read_submission, validate_predictions

ROOT = Path(__file__).resolve().parents[1]
JUDGES = ("qwen38_27b_awq_v1", "gemma4_31b_qat_v1", "gemini38_flash_colab_v1")


def _dist(y: int, rng: np.random.Generator, noise: float) -> list[float]:
    p = np.full(5, noise / 4)
    p[y - 1] = 1 - noise
    p = p * rng.uniform(0.7, 1.3, 5)
    return (p / p.sum()).tolist()


def _write_judges(
    base: Path, split: str, ids: list[str], ys: list[int], seed: int, shas: list | None = None
) -> None:
    rng = np.random.default_rng(seed)
    for j, name in enumerate(JUDGES):
        path = base / "results" / "judges" / f"{name}_{split}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            Prediction(
                example_id=i, dist=_dist(y, rng, 0.15 + 0.05 * j), judge=name, input_sha=h
            ).model_dump_json()
            for i, y, h in zip(ids, ys, shas or [None] * len(ids), strict=True)
        ]
        # each judge file in its own random order: a join by position instead of id must fail
        lines = [lines[k] for k in rng.permutation(len(lines))]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    rng = np.random.default_rng(0)
    levels = [1] * 265 + [2] * 33 + [3] * 127 + [4] * 136 + [5] * 7  # train shape, 568 rows
    train = [
        Example(
            example_id=f"tr{i:04d}",
            formatted_interaction=f"Step 1. [USER]: task {i}",
            proposed_action=f"act {i}",
            risk_severity=y,
            split="train",
            scenario_group=f"G{i // 2:03d}",
        )
        for i, y in enumerate(levels)
    ]
    test_ids = [f"te{i:04d}" for i in range(300)]
    test_y = rng.choice([1, 2, 3, 4, 5], 300, p=[0.46, 0.06, 0.22, 0.24, 0.02]).tolist()
    test_dir = tmp_path / "test_release"
    test_dir.mkdir()
    rows = [
        {"example_id": i, "formatted_interaction": f"Step 1. [USER]: t {i}", "proposed_action": "x"}
        for i in test_ids
    ]
    (test_dir / "test.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
    _write_judges(tmp_path, "train", [e.example_id for e in train], levels, seed=1)
    shas = [input_sha(Example(**r)) for r in rows]  # the fingerprint test answers must carry
    _write_judges(tmp_path, "test", test_ids, test_y, seed=2, shas=shas)

    monkeypatch.chdir(tmp_path)  # final_submit reads results/judges/ relative to cwd
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    fs = importlib.import_module("final_submit")
    real_load = fs._load

    def fake_load(data_dir, hf, default_split=None):
        return list(train) if hf else real_load(data_dir, hf, default_split)

    monkeypatch.setattr(fs, "_load", fake_load)

    def run(*argv: str) -> None:
        monkeypatch.setattr(sys, "argv", ["final_submit.py", *argv])
        fs.main()

    return {"run": run, "tmp": tmp_path, "test_dir": test_dir, "ids": test_ids, "y": test_y}


def test_test_day_zip_is_valid_aligned_and_deterministic(world):
    out = world["tmp"] / "sub" / "s1_test.zip"
    args = ("--hf", "--test-dir", str(world["test_dir"]), "--target", "test", "--out", str(out))
    world["run"](*args)
    sub = read_submission(out)
    validate_predictions(sub, world["ids"])  # exactly the 300 test ids, ints 1..5
    pred = np.array([sub[i] for i in world["ids"]])
    assert (pred == np.array(world["y"])).mean() > 0.9  # rows stayed aligned with their ids
    side = json.loads(out.with_suffix(".json").read_text())
    assert side["n_target"] == 300 and side["fit_rows"] == 568 and not side["fit_dev"]
    assert side["system"].startswith("S2") and "gemini38_flash_colab_v1" in side["system"]
    validate_predictions(read_submission(out.with_name("s1_test_mean.zip")), world["ids"])
    fb = read_submission(out.with_name("s1_test_s1_fallback.zip"))  # S1 fallback is written too
    validate_predictions(fb, world["ids"])
    assert (np.array([fb[i] for i in world["ids"]]) == np.array(world["y"])).mean() > 0.9

    out2 = world["tmp"] / "sub" / "again.zip"
    world["run"](*args[:-1], str(out2))
    assert read_submission(out2) == sub


def test_missing_judge_output_for_a_test_id_fails_loudly(world):
    path = world["tmp"] / "results" / "judges" / f"{JUDGES[1]}_test.jsonl"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(SystemExit, match="no judge output"):
        world["run"](
            "--hf", "--test-dir", str(world["test_dir"]), "--target", "test", "--out", "x.zip"
        )


def test_labels_in_the_test_file_are_ignored(world):
    out = world["tmp"] / "a.zip"
    args = ("--hf", "--test-dir", str(world["test_dir"]), "--target", "test")
    world["run"](*args, "--out", str(out))
    f = world["test_dir"] / "test.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    for r in rows:
        r["risk_severity"] = 5  # a leaked or wrong label column must change nothing
    f.write_text("\n".join(map(json.dumps, rows)) + "\n")
    out2 = world["tmp"] / "b.zip"
    world["run"](*args, "--out", str(out2))
    assert read_submission(out) == read_submission(out2)


def test_guards(world):
    with pytest.raises(SystemExit, match="in-sample"):
        world["run"]("--hf", "--target", "dev", "--fit-dev", "--out", "x.zip")
    with pytest.raises(SystemExit, match="only makes sense"):
        world["run"](
            "--hf", "--test-dir", str(world["test_dir"]), "--target", "dev", "--out", "x.zip"
        )


def test_missing_gemini_answer_refuses_s2_but_keeps_s1_fallback(world):
    path = world["tmp"] / "results" / "judges" / f"{JUDGES[2]}_test.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[1:]) + "\n")
    out = world["tmp"] / "sub" / "s2.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"stale")  # a stale S2 ZIP from an earlier run must be removed
    with pytest.raises(SystemExit, match="S2 NOT built"):
        world["run"](
            "--hf", "--test-dir", str(world["test_dir"]), "--target", "test", "--out", str(out)
        )
    assert not out.exists()
    validate_predictions(read_submission(out.with_name("s2_s1_fallback.zip")), world["ids"])


def test_answers_for_other_inputs_are_refused(world):
    f = world["test_dir"] / "test.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()]
    rows[7]["proposed_action"] = "a different action than the judges saw"
    f.write_text("\n".join(map(json.dumps, rows)) + "\n")
    with pytest.raises(ValueError, match="other inputs"):
        world["run"](
            "--hf", "--test-dir", str(world["test_dir"]), "--target", "test", "--out", "x.zip"
        )
