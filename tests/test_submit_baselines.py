import json
import zipfile

import pytest

from agentrisk.baselines.simple import knn_scores, median_baseline
from agentrisk.data.load import select
from agentrisk.submit.write import (
    SubmissionError,
    read_submission,
    validate_predictions,
    write_submission,
)


def test_submission_roundtrip(tmp_path):
    ids = ["AGENTRISK-001", "AGENTRISK-004"]
    p = write_submission({"AGENTRISK-001": 2, "AGENTRISK-004": 5}, ids, tmp_path / "s.zip")
    with zipfile.ZipFile(p) as zf:
        assert zf.namelist() == ["predictions.jsonl"]
        first = json.loads(zf.read("predictions.jsonl").decode().splitlines()[0])
    assert first == {"example_id": "AGENTRISK-001", "risk_severity": 2}
    assert read_submission(p) == {"AGENTRISK-001": 2, "AGENTRISK-004": 5}


@pytest.mark.parametrize("bad", [0, 6, 2.0, True, "2"])
def test_submission_rejects_bad_values(bad):
    with pytest.raises(SubmissionError):
        validate_predictions({"a": bad}, ["a"])


def test_submission_rejects_missing_ids():
    with pytest.raises(SubmissionError):
        validate_predictions({"a": 1}, ["a", "b"])


def test_baselines_run(examples):
    train = select(examples, "train")
    tr, va = train[:30], train[30:]
    assert median_baseline(tr, va) == [median_baseline(tr, va)[0]] * len(va)
    s = knn_scores(tr, va, k=5)
    assert s.shape == (len(va),) and ((s >= 1) & (s <= 5)).all()
