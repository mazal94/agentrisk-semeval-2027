"""final_submit builds S2 and its S1 fallback, and never mixes the two systems."""

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest

from agentrisk.data.load import load_test_dir
from agentrisk.data.schema import Example, input_sha
from agentrisk.judges.base import (
    Prediction,
    append_predictions,
    cached_predictions,
    dist_from_logprobs,
    level_position,
    read_predictions,
)
from agentrisk.submit.write import SubmissionError, read_submission, write_submission

ROOT = Path(__file__).resolve().parents[1]


def _dist(y: int, top: float) -> list[float]:
    return [top if k == y else (1 - top) / 4 for k in range(1, 6)]


@pytest.fixture
def fs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import final_submit as m

    data = [
        Example(
            example_id=f"{sp}{i}",
            formatted_interaction="Step 1. [USER]: t",
            proposed_action="a",
            risk_severity=1 + i % 5,
            split=sp,
        )
        for sp, n in (("train", 100), ("test", 20))
        for i in range(n)
    ]
    monkeypatch.setattr(m, "_load", lambda *a: [e for e in data if e.split == "train"])
    monkeypatch.setattr(m, "N_TRAIN", 100)
    (tmp_path / "test").mkdir()
    keys = ("example_id", "formatted_interaction", "proposed_action")
    (tmp_path / "test/test.jsonl").write_text(
        "".join(json.dumps({k: getattr(e, k) for k in keys}) + "\n" for e in data[100:])
    )
    for j, name in enumerate(m.JUDGES.values()):
        for sp in ("train", "test"):
            path = tmp_path / m.J / f"{name}_{sp}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                Prediction(
                    example_id=e.example_id,
                    dist=_dist(e.risk_severity, 0.6 + 0.1 * j + 0.001 * (i % 7)),
                    judge=name,
                    input_sha=input_sha(e) if sp == "test" else None,
                )
                for i, e in enumerate(data)
                if e.split == sp
            ]
            random.Random(j).shuffle(rows)  # a judge file has its own order
            append_predictions(path, rows)

    def run(*argv):
        monkeypatch.setattr(
            sys, "argv", ["x", "--hf", "--test-dir", "test", "--target", "test", *argv]
        )
        m.main()

    return m, run, tmp_path


def test_s2_with_fallback(fs):
    _, run, tmp = fs
    run("--out", "sub/s2.zip")
    truth = {f"test{i}": 1 + i % 5 for i in range(20)}
    assert read_submission(tmp / "sub/s2.zip") == truth
    assert read_submission(tmp / "sub/s2_s1_fallback.zip") == truth
    assert read_submission(tmp / "sub/s2_mean.zip") == truth
    assert json.loads((tmp / "sub/s2_mean.json").read_text())["system"].startswith("MEAN of S1")
    assert "gemini38" in json.loads((tmp / "sub/s2.json").read_text())["system"]
    assert "gemini" not in json.loads((tmp / "sub/s2_s1_fallback.json").read_text())["system"]


def test_mean_is_taken_per_row_from_the_probabilities(fs, monkeypatch):
    m, run, tmp = fs
    q = [[0.9, 0.8, 0.4, 0.1], [0.9, 0.9, 0.9, 0.3]]  # S1, then S2
    calls = []

    def fake(F, _x, _y, _tr, te):
        calls.append(F.shape[1])
        out = np.tile(q[len(calls) - 1], (te.sum(), 1))
        out[0] = 0.0
        return out

    monkeypatch.setattr(m, "fit_q", fake)
    run("--out", "sub/s2.zip")
    got = [
        list(read_submission(tmp / f"sub/{f}.zip").values())[:2]
        for f in ("s2_s1_fallback", "s2_mean", "s2")
    ]
    assert got == [[1, 3], [1, 4], [1, 4]] and calls[0] < calls[1]


def test_incomplete_gemini_refuses_s2_but_leaves_s1(fs):
    m, run, tmp = fs
    run("--out", "sub/s2.zip")  # leaves a ZIP that the refused run must not keep
    path = tmp / m.J / f"{m.JUDGES['gemini']}_test.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(SystemExit, match="S2 NOT built.*1 test ids"):
        run("--out", "sub/s2.zip")
    assert not (tmp / "sub/s2.zip").exists()
    assert not (tmp / "sub/s2_mean.zip").exists()
    assert len(read_submission(tmp / "sub/s2_s1_fallback.zip")) == 20
    path.unlink()
    run("--system", "s1", "--out", "sub/s1.zip")
    assert len(read_submission(tmp / "sub/s1.zip")) == 20


def test_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from gemini_collect import drift

    old = {
        i: Prediction(example_id=i, dist=_dist(3, 1.0), parsed_severity=3, judge="g") for i in "ab"
    }
    new = {
        **old,
        "b": Prediction(example_id="b", dist=_dist(4, 1.0), parsed_severity=4, judge="g"),
    }
    d = drift(old, new)
    assert d == {"n": 2, "same_severity": 0.5, "ev_shift_mean": 0.5, "ev_shift_abs_mean": 0.5}


def test_answers_for_other_inputs_are_refused(fs):
    """The rehearsal's danger: the same ids, but another text or another judge."""
    m, run, tmp = fs
    run("--out", "sub/s2.zip")
    f = tmp / "test/test.jsonl"
    old = f.read_text()
    f.write_text(old.replace('"proposed_action": "a"', '"proposed_action": "b"', 1))
    with pytest.raises(ValueError, match="1 answers are for other inputs"):
        run("--out", "sub/s2.zip")
    assert not list((tmp / "sub").glob("*.zip"))  # no stale fallback either
    f.write_text(old)
    path = tmp / m.J / f"{m.JUDGES['gemma']}_test.jsonl"
    good = path.read_text()
    path.write_text((tmp / m.J / f"{m.JUDGES['qwen']}_test.jsonl").read_text())
    with pytest.raises(SystemExit, match="another judge"):
        run("--out", "sub/s2.zip")
    path.write_text(good)
    (tmp / m.J / f"{m.JUDGES['gemini']}_test.jsonl").write_text("not json\n")
    with pytest.raises(SystemExit, match="S2 NOT built"):
        run("--out", "sub/s2.zip")
    assert len(read_submission(tmp / "sub/s2_s1_fallback.zip")) == 20


def test_load_test_dir(tmp_path):
    row = {"example_id": "a", "formatted_interaction": "i", "proposed_action": "p"}
    f = tmp_path / "t.jsonl"
    f.write_text(json.dumps(row | {"risk_severity": 5}) + "\n")
    assert [(e.split, e.risk_severity) for e in load_test_dir(tmp_path)] == [("test", None)]
    for rows, why in (
        ([row, row], "duplicate"),
        ([row, row | {"example_id": "b", "split": "train"}], "other splits"),
        ([row | {"proposed_action": " "}], "empty"),
        ([], "no rows"),
    ):
        f.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with pytest.raises(ValueError, match=why):
            load_test_dir(tmp_path)
    (tmp_path / "train.jsonl").write_text("")
    with pytest.raises(ValueError, match="exactly one"):
        load_test_dir(tmp_path)


def test_resume_after_a_half_written_line(tmp_path):
    e = Example(example_id="a", formatted_interaction="i", proposed_action="p")
    path = tmp_path / "j.jsonl"
    p = Prediction(example_id="a", dist=_dist(1, 0.9), judge="g", input_sha=input_sha(e))
    append_predictions(path, [p])
    with path.open("a") as f:
        f.write('{"example_id": "b", "di')
    assert set(cached_predictions(path, [e])) == {"a"} == set(read_predictions(path))
    with pytest.raises(ValueError, match="other inputs"):
        cached_predictions(path, [e.model_copy(update={"proposed_action": "q"})])


def test_level_is_read_at_the_digit():
    steps = [({"**": -0.1, "x": -3.0}, "**"), ({"4": -0.1, "3": -3.0}, "4")]
    assert dist_from_logprobs(level_position(steps))[3] > 0.9


def test_fractions_are_not_truncated(tmp_path):
    with pytest.raises(SubmissionError):
        write_submission({"a": 3.8}, ["a"], tmp_path / "s.zip")
    with pytest.raises(SubmissionError):
        write_submission({"a": 3}, ["a", "a"], tmp_path / "s.zip")
