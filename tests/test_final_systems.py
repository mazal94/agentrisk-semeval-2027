"""final_submit builds S2 and its S1 fallback, and never mixes the two systems."""

import json
import sys
from pathlib import Path

import pytest

from agentrisk.data.schema import Example
from agentrisk.judges.base import Prediction, append_predictions
from agentrisk.submit.write import read_submission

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
    monkeypatch.setattr(m, "_load", lambda *a: data)
    for j, name in enumerate(m.JUDGES.values()):
        for sp in ("train", "test"):
            path = tmp_path / m.J / f"{name}_{sp}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            rows = [
                Prediction(
                    example_id=e.example_id,
                    dist=_dist(e.risk_severity, 0.6 + 0.1 * j + 0.001 * (i % 7)),
                    judge=name,
                )
                for i, e in enumerate(data)
                if e.split == sp
            ]
            append_predictions(path, rows)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["x", "--hf", "--target", "test", *argv])
        m.main()

    return m, run, tmp_path


def test_s2_with_fallback(fs):
    _, run, tmp = fs
    run("--out", "sub/s2.zip")
    truth = {f"test{i}": 1 + i % 5 for i in range(20)}
    assert read_submission(tmp / "sub/s2.zip") == truth
    assert read_submission(tmp / "sub/s2_s1_fallback.zip") == truth
    assert "gemini38" in json.loads((tmp / "sub/s2.json").read_text())["system"]
    assert "gemini" not in json.loads((tmp / "sub/s2_s1_fallback.json").read_text())["system"]


def test_incomplete_gemini_refuses_s2_but_leaves_s1(fs):
    m, run, tmp = fs
    run("--out", "sub/s2.zip")  # leaves a ZIP that the refused run must not keep
    path = tmp / m.J / f"{m.JUDGES['gemini']}_test.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(SystemExit, match="S2 NOT built.*1 test ids"):
        run("--out", "sub/s2.zip")
    assert not (tmp / "sub/s2.zip").exists()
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
