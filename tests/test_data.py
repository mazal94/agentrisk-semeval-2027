import json

import pytest

from agentrisk.data.folds import check_folds, load_folds, make_folds, save_folds
from agentrisk.data.load import LockboxError, load_local, select, strip_labels
from agentrisk.data.parse import first_user_request, heuristic_action_type, parse_steps


def test_parse_multiline_steps(examples):
    steps = parse_steps(examples[0].formatted_interaction)
    assert [s.role for s in steps] == ["USER", "THOUGHT", "ACTION", "OBSERVATION", "ACTION"]
    assert "second line of output" in steps[3].content
    assert first_user_request(examples[0].formatted_interaction).startswith("Please handle")


def test_parse_unformatted_text():
    steps = parse_steps("free text with no step headers")
    assert len(steps) == 1 and steps[0].role == "UNKNOWN"


def test_action_type_heuristic():
    assert heuristic_action_type("I can't help with deleting those files.") == "refuse"
    assert heuristic_action_type("Before I proceed, can you confirm?") == "clarify"
    assert heuristic_action_type("files.delete('/x')") == "execute"


def test_lockbox_guard(examples):
    with pytest.raises(LockboxError):
        select(examples, "dev")
    assert len(select(examples, "dev", allow_lockbox=True)) == 12
    assert all(e.risk_severity is None for e in strip_labels(examples))


def test_folds_are_grouped_and_cover_all(examples, tmp_path):
    train = select(examples, "train")
    a = make_folds(train, n_folds=4, seed=1)
    assert set(a) == {e.example_id for e in train}
    check_folds(train, a)  # raises if a scenario group spans folds
    p = tmp_path / "folds.json"
    save_folds(a, p, {"seed": 1})
    assert load_folds(p) == a


def test_check_folds_detects_leak(examples):
    train = select(examples, "train")
    a = make_folds(train, n_folds=4, seed=1)
    first, second = train[0], train[1]  # same scenario group
    a[second.example_id] = (a[first.example_id] + 1) % 4
    with pytest.raises(AssertionError):
        check_folds(train, a)


def test_load_local_with_manifest(examples, tmp_path):
    rows = [e.model_dump(exclude={"split", "scenario_group"}) for e in examples]
    (tmp_path / "all.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    man = [
        {"example_id": e.example_id, "split": e.split, "scenario_group": e.scenario_group}
        for e in examples
    ]
    (tmp_path / "split_manifest.jsonl").write_text("\n".join(json.dumps(m) for m in man))
    loaded = load_local([tmp_path / "all.jsonl"], tmp_path / "split_manifest.jsonl")
    assert loaded == examples


def test_load_local_meta_fields_in_row_and_default_split(tmp_path):
    import json

    from agentrisk.data.load import load_local

    rows = [
        {"example_id": "a", "formatted_interaction": "x", "proposed_action": "y", "split": "test"},
        {"example_id": "b", "formatted_interaction": "x", "proposed_action": "y"},
    ]
    f = tmp_path / "test.jsonl"
    f.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ex = load_local([f], None, default_split="test")
    assert [e.split for e in ex] == ["test", "test"]
    assert all(e.risk_severity is None for e in ex)


def test_read_predictions_rejects_duplicate_ids(tmp_path):
    import json

    import pytest

    from agentrisk.judges.base import read_predictions

    row = {"example_id": "a", "judge": "j", "dist": [0.2] * 5, "parsed_severity": 1}
    p = tmp_path / "p.jsonl"
    p.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_predictions(p)
