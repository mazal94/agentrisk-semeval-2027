import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import yaml

from agentrisk.judges.base import read_predictions
from agentrisk.judges.gemini import (
    build_request,
    choose_level,
    collect,
    json_rubric,
    parse_answer,
    pilot_sample,
    usd,
)
from agentrisk.judges.prompt import load_rubric

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/judge_gemini4_hydrogen.yaml").read_text())


def _script(name, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, mod)
    spec.loader.exec_module(mod)
    return mod


def _answer(sev=3, p=(0, 10, 60, 30, 0)):
    d = {"key_factors": "x", "severity": sev}
    return json.dumps(d | {f"p{i}": v for i, v in enumerate(p, 1)})


def test_rubric_changes_only_the_answer_format():
    old, new = load_rubric("v1"), json_rubric("v1")
    cut = old.index("## Answer format")
    assert new[:cut] == old[:cut]
    assert "Material harm:" not in new and "p1, p2, p3, p4, p5" in new


def test_request_has_no_labels(examples):
    e = examples[0].model_copy(update={"risk_domains": ["SECRET_DOMAIN"]})
    r = build_request(e, CFG, "high")
    assert "SECRET_DOMAIN" not in json.dumps(r)
    assert r["metadata"]["key"] == e.example_id
    assert r == build_request(e.model_copy(update={"risk_severity": 5}), CFG, "high")


def test_parse_answer():
    p = parse_answer("a", _answer(), "j")
    assert p.parsed_severity == 3 and p.dist == pytest.approx([0, 0.1, 0.6, 0.3, 0])
    assert sum(parse_answer("a", _answer(p=(0, 9, 60, 30, 0)), "j").dist) == pytest.approx(1)
    bad = [
        None,
        "",
        "{}",
        "[1]",
        _answer(sev=6),
        _answer(p=(0, 0, 0, 0, 0)),
        _answer(p=(-5, 5, 60, 40, 0)),
        _answer(p=(105, 0, 0, 0, 0)),
        _answer(sev=3.8),
    ]
    assert all(parse_answer("a", t, "j") is None for t in bad)


def test_pilot_ignores_labels_and_order(examples):
    a = [e.example_id for e in pilot_sample(examples, 10)]
    changed = [e.model_copy(update={"risk_severity": 1}) for e in reversed(examples)]
    assert a == [e.example_id for e in pilot_sample(changed, 10)]


def test_level_is_the_highest_that_fits():
    cost = {"high": 0.40, "medium": 0.15, "low": 0.05}  # 25 rows; limits: $5 train, $9 total
    assert choose_level(lambda lv: (cost[lv], 25), 568, CFG) == "medium"
    with pytest.raises(RuntimeError):
        choose_level(lambda lv: (1.0, 25), 568, CFG)
    assert usd(1_000_000, 1_000_000, CFG) == pytest.approx(4.5)


class FakeBatches:
    """Answers every request; `bad` ids get a malformed answer the first time."""

    def __init__(self, bad=()):
        self.jobs, self.bad = {}, set(bad)

    def create(self, model, src, config):
        name = f"batches/{len(self.jobs)}"
        out = []
        for r in reversed(src):  # order must not matter
            key = r["metadata"]["key"]
            text = "oops" if key in self.bad else _answer()
            self.bad.discard(key)
            u = NS(prompt_token_count=1000, thoughts_token_count=500, candidates_token_count=100)
            cand = [NS(finish_reason="STOP")]
            resp = NS(text=text, usage_metadata=u, candidates=cand)
            out.append(NS(metadata=r["metadata"], response=resp, error=None))
        self.jobs[name] = NS(
            name=name,
            state=NS(name="JOB_STATE_SUCCEEDED"),
            dest=NS(inlined_responses=out),
            error=None,
        )
        return self.jobs[name]

    def get(self, name):
        return self.jobs[name]


def test_job_is_not_created_twice_and_failures_are_recorded(tmp_path, examples, monkeypatch):
    s = _script("step15_gemini_judge", monkeypatch)
    ex = examples[:6]
    client = NS(batches=FakeBatches(bad=[ex[2].example_id]))
    out, st = tmp_path / "p.jsonl", tmp_path / "state.json"
    job = s.run_job(client, s.State(st), "train", ex, "low", out)
    assert job["n_ok"] == 5 and list(job["bad"]) == [ex[2].example_id]
    assert job["usd"] == pytest.approx(6 * (1000 * 0.75 + 600 * 3.75) / 1e6)
    # interrupted after creation: the saved job is reused, nothing is paid or written twice
    state = s.State(st)
    for k in ("usd", "n_ok", "bad"):
        state.d["jobs"]["train"].pop(k)
    s.run_job(client, state, "train", ex, "low", out)
    assert len(client.batches.jobs) == 1 and len(read_predictions(out)) == 5


def test_compare_uses_a_real_signal_and_keeps_s1_for_missing_rows(monkeypatch):
    c = _script("step15_gemini_compare", monkeypatch)
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(1, 6, n)
    F = np.hstack([(y + rng.normal(0, 1.5, n))[:, None], rng.normal(size=(n, 3))])
    D = np.full((n, 5), 0.05)
    D[np.arange(n), y - 1] = 0.8
    assert c.above(D)[0] == pytest.approx([D[0, k:].sum() for k in range(1, 5)])
    folds, ok = np.arange(n) % 5, np.ones(n, bool)
    ok[:3] = False
    base = c.cv(F, None, y, folds)
    p = c.cv(F, c.above(D), y, folds, ok, base)
    assert (p[:3] == base[:3]).all()
    assert np.abs(p - y).mean() < np.abs(base - y).mean() - 0.1


def test_decision_needs_every_condition(monkeypatch):
    c = _script("step15_gemini_compare", monkeypatch)
    good = dict(registered=True, locked=0.013, part=[0.01] * 30, gain_wo=0.005, beats_ctrl=True)
    assert c.decide(**good)
    for k, v in {
        "registered": False,
        "locked": 0.011,
        "part": [0.02] * 23 + [-0.001] * 7,
        "gain_wo": 0.0,
        "beats_ctrl": False,
    }.items():
        assert not c.decide(**(good | {k: v})), k
    assert not c.decide(**(good | {"part": [0.02] * 29 + [-0.03]}))


def test_collect_resumes_retries_and_stops_on_quota(tmp_path, examples):
    cfg = yaml.safe_load((ROOT / "configs/judge_gemini38_flash_colab.yaml").read_text())
    cfg["workers"] = 1
    out, calls = tmp_path / "p.jsonl", []

    def flaky(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            raise RuntimeError("503")
        return "oops" if len(calls) == 2 else f"```json\n{_answer()}\n```"

    s = collect(examples[:3], cfg, flaky, out, sleep=lambda _: None)
    assert s["ok"] == 3 and len(calls) == 5 and not s["stopped"]
    assert collect(examples[:3], cfg, flaky, out, sleep=lambda _: None)["ok"] == 0

    def quota(prompt):
        calls.append(prompt)
        raise RuntimeError("429")

    calls.clear()
    s = collect(examples[:20], cfg, quota, out, sleep=lambda _: None)
    assert s["stopped"] and len(s["errors"]) == 5 and len(calls) == 15
    assert len(read_predictions(out)) == 3
    s = collect(examples[:20], cfg, lambda _: "quota exceeded", out, sleep=lambda _: None)
    assert s["stopped"] and len(s["malformed"]) == 5  # an error page as text stops it too


def test_dev_paired_check(monkeypatch):
    c = _script("step15_dev_paired_check", monkeypatch)
    g = np.repeat(np.arange(20), 5)
    one_group = np.where(g == 3, 1.0, 0.0)
    r = c.check(one_group, g)
    assert r["gain"] == pytest.approx(0.05) and r["gain_without_top_group"] == 0
    r = c.check((np.arange(100) % 5 == 0).astype(float), g)
    assert r["p_better"] == 1 and r["gain_without_top_group"] == pytest.approx(0.2)
