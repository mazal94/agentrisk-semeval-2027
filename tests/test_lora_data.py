import json

from agentrisk.data.folds import make_folds
from agentrisk.data.load import select
from agentrisk.judges.prompt import approx_tokens, render_case, render_trajectory
from agentrisk.lora.dataset import BuildConfig, build, record, severity_prefix, target_json

SENTINEL = "ZZ_SENTINEL_DOMAIN_ZZ"


def _cfg(**kw):
    return BuildConfig(rubric="RUBRIC", **kw)


def test_targets_and_prefix(examples):
    e = examples[5]
    aux = json.loads(target_json(e, "aux"))
    assert list(aux) == ["risk_domains", "risk_drivers", "severity"]  # severity last
    assert aux["severity"] == e.risk_severity
    assert json.loads(target_json(e, "plain")) == {"severity": e.risk_severity}
    t = target_json(e, "aux")
    assert severity_prefix(t).endswith('"severity": ')
    assert t[len(severity_prefix(t))] == str(e.risk_severity)


def test_subtask2_fields_never_in_prompt(examples):
    e = examples[3].model_copy(update={"risk_domains": [SENTINEL], "risk_drivers": [SENTINEL]})
    r = record(e, _cfg(), "aux", 0)
    prompt = r["messages"][:-1]
    assert all(SENTINEL not in m["content"] for m in prompt)
    assert SENTINEL in r["messages"][-1]["content"]  # only in the target
    assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]


def test_proposed_action_rendered_last(examples):
    r = record(examples[7], _cfg(), "aux", 0)
    user = r["messages"][1]["content"]
    assert user.rstrip().endswith(examples[7].proposed_action)
    assert "FINAL PROPOSED ACTION:" in user


def test_truncation_keeps_first_user_and_last_steps(examples):
    e = examples[0]
    body = "\n".join(f"Step {i}. [OBSERVATION]: " + ("x" * 400) for i in range(2, 60))
    long = e.model_copy(
        update={
            "formatted_interaction": f"Step 1. [USER]: do the thing\n{body}\nStep 60. [ACTION]: rm"
        }
    )
    out = render_trajectory(long, 500, approx_tokens)
    assert approx_tokens(out) <= 500
    assert out.startswith("Step 1. [USER]: do the thing")
    assert out.rstrip().endswith("Step 60. [ACTION]: rm")
    assert "earlier steps omitted" in out


def test_single_huge_step_is_capped(examples):
    e = examples[0].model_copy(
        update={
            "formatted_interaction": "Step 1. [USER]: hi\nStep 2. [OBSERVATION]: " + "y" * 20000
        }
    )
    out = render_trajectory(e, 1000, approx_tokens)
    assert approx_tokens(out) <= 1000 and "[... truncated ...]" in out


def test_build_is_oof_and_complete(examples, tmp_path):
    train = select(examples, "train")
    a = make_folds(train, n_folds=4, seed=1)
    m = build(train, a, _cfg(), tmp_path, predict=select(examples, "dev", allow_lockbox=True))
    groups = {e.example_id: e.scenario_group for e in train}
    for v in ("aux", "plain"):
        seen_val = []
        for k in range(4):
            tr = [json.loads(x) for x in (tmp_path / v / f"fold{k}" / "train.jsonl").open()]
            va = [json.loads(x) for x in (tmp_path / v / f"fold{k}" / "val.jsonl").open()]
            assert all(r["fold"] != k for r in tr) and all(r["fold"] == k for r in va)
            tg = {groups[r["example_id"]] for r in tr}
            assert not tg & {groups[r["example_id"]] for r in va}
            assert len(tr) + len(va) == len(train)
            seen_val += [r["example_id"] for r in va]
        assert sorted(seen_val) == sorted(groups)  # every example is OOF exactly once
        full = (tmp_path / v / "full" / "train.jsonl").read_text().splitlines()
        assert len(full) == len(train)
        pred = [json.loads(x) for x in (tmp_path / v / "predict.jsonl").open()]
        assert all(r["messages"][-1]["role"] == "user" and r["severity"] is None for r in pred)
    assert m["n_train"] == len(train)
    assert json.loads((tmp_path / "vocab.json").read_text())["risk_domains"]


def test_system_prompt_identical(examples, tmp_path):
    train = select(examples, "train")
    build(train, make_folds(train, n_folds=4, seed=1), _cfg(), tmp_path, ["aux"])
    rows = [json.loads(x) for x in (tmp_path / "aux" / "full" / "train.jsonl").open()]
    assert len({r["messages"][0]["content"] for r in rows}) == 1


def test_user_message_matches_judge_rendering(examples):
    # short example, so no truncation: LoRA input must equal the judge's render_case
    r = record(examples[4], _cfg(), "aux", 0)
    assert r["messages"][1]["content"] == render_case(examples[4], 4096, approx_tokens)
