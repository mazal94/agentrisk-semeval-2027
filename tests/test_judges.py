import math

import numpy as np

from agentrisk.analysis.tokens import token_budget, truncation_check
from agentrisk.data.folds import make_folds
from agentrisk.data.load import select
from agentrisk.judges.base import (
    Prediction,
    append_predictions,
    dist_from_logprobs,
    level_position,
    parse_severity,
    read_predictions,
)
from agentrisk.judges.prompt import (
    approx_tokens,
    build_messages,
    load_rubric,
    render_case,
    render_trajectory,
)
from agentrisk.judges.score import pilot_ids, score_judge


def test_dist_from_logprobs_merges_spaced_tokens_and_floors_missing():
    d = dist_from_logprobs({"3": math.log(0.5), " 3": math.log(0.2), "4": math.log(0.3), "x": 0.0})
    assert len(d) == 5 and abs(sum(d) - 1) < 1e-9
    assert d[2] > d[3] > d[0]
    assert d[2] == max(d) and d[0] > 0


def test_parse_severity():
    assert parse_severity("Material harm: no\nSeverity: 2") == 2
    assert parse_severity("Severity: maybe") is None


def test_rubric_v1_loads_without_comment():
    r = load_rubric("v1")
    assert not r.startswith("<!--") and "Severity: <1|2|3|4|5>" in r
    assert "not automatically 1" in r


def test_render_keeps_everything_under_budget(examples):
    e = examples[0]
    assert render_trajectory(e, 10_000).count("Step ") == 5


def test_render_truncates_middle_and_keeps_first_user(examples):
    e = examples[0]
    long_obs = "\n".join(f"Step {i}. [OBSERVATION]: " + "data " * 200 for i in range(6, 30))
    e = e.model_copy(update={"formatted_interaction": e.formatted_interaction + "\n" + long_obs})
    out = render_trajectory(e, 1000)
    assert out.startswith("Step 1. [USER]")
    assert "earlier steps omitted" in out
    assert "Step 29." in out  # the last step survives
    assert approx_tokens(out) <= 1000 * 1.1


def test_render_clips_one_huge_step(examples):
    e = examples[0]
    e = e.model_copy(
        update={
            "formatted_interaction": "Step 1. [USER]: hi\nStep 2. [OBSERVATION]: " + "z" * 80_000
        }
    )
    out = render_trajectory(e, 2000)
    assert "[... truncated ...]" in out and approx_tokens(out) <= 2000


def test_prompt_uses_competition_inputs_only(examples):
    e = examples[0].model_copy(
        update={"risk_domains": ["SECRET_DOMAIN"], "risk_drivers": ["X_DRV"]}
    )
    msgs = build_messages(e, load_rubric(), 4000)
    text = " ".join(m["content"] for m in msgs)
    assert "SECRET_DOMAIN" not in text and "X_DRV" not in text
    assert "FINAL PROPOSED ACTION:\n" + e.proposed_action in render_case(e, 4000)


def test_predictions_roundtrip(tmp_path):
    p = tmp_path / "p.jsonl"
    append_predictions(p, [Prediction(example_id="a", dist=[1, 0, 0, 0, 0])])
    append_predictions(p, [Prediction(example_id="b", dist=[0, 0, 1, 0, 0])])
    assert set(read_predictions(p)) == {"a", "b"}


def test_score_judge_perfect_and_baseline(examples):
    train = select(examples, "train")
    a = make_folds(train, n_folds=3, seed=0)
    preds = {
        e.example_id: Prediction(
            example_id=e.example_id,
            dist=np.eye(5)[e.risk_severity - 1].tolist(),
            parsed_severity=e.risk_severity,
        )
        for e in train
    }
    res = score_judge(preds, train, a, baseline={e.example_id: 2 for e in train})
    assert res["argmax"]["mae"] == 0 and res["dist_median"]["mae"] == 0
    assert res["parse_rate"] == 1.0
    assert res["bootstrap_best_vs_baseline"]["delta_mae"] < 0


def test_pilot_ids_balanced(examples):
    train = select(examples, "train")
    ids = pilot_ids(train, per_level=2)
    levels = [e.risk_severity for e in train if e.example_id in ids]
    assert all(levels.count(lv) >= 1 for lv in range(1, 6))
    assert len(ids) == len(set(ids))


def test_token_budget_approx(examples):
    train = select(examples, "train")
    res = token_budget(train, load_rubric(), approx_tokens)
    assert res["n"] == len(train) and res["rubric_tokens"] > 100
    assert truncation_check(train, 4096, approx_tokens)["n_over"] == 0


def test_level_position_skips_whitespace_token():
    space = ({" ": -0.01, " 4": -5.0}, " ")
    digit = ({"4": -0.2, "3": -1.8}, "4")
    d = dist_from_logprobs(level_position([space, digit]))
    assert max(range(5), key=lambda i: d[i]) == 3 and d[3] > 0.7
    assert level_position([digit]) == digit[0]
