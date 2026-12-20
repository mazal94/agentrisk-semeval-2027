import numpy as np
import pytest

from agentrisk.cli import _cv_shots
from agentrisk.data.folds import make_folds
from agentrisk.data.load import select
from agentrisk.data.schema import Example
from agentrisk.judges.prompt import build_messages
from agentrisk.judges.score import compare_report
from agentrisk.retrieval.embed import cache_path, embed_cached, similarity, view_text
from agentrisk.retrieval.fewshot import select_shots


def _fake_encoder(calls: list[int]):
    def enc(texts: list[str]) -> np.ndarray:
        calls.append(len(texts))
        rng = np.random.default_rng(len(texts))
        return np.stack([rng.normal(size=8) + len(t) % 7 for t in texts])

    return enc


def test_views_use_only_input_fields(examples):
    e = examples[0]
    for view in ("full", "focus"):
        t = view_text(e, view)
        assert e.proposed_action in t
        assert all(d not in t for d in e.risk_domains)


def test_embed_cache_only_embeds_new_texts(tmp_path, examples):
    calls: list[int] = []
    enc = _fake_encoder(calls)
    v1 = embed_cached(examples[:10], "full", "m/x", enc, tmp_path)
    v2 = embed_cached(examples[:12], "full", "m/x", enc, tmp_path)
    assert calls == [10, 2]
    assert cache_path(tmp_path, "m/x", "full").exists()
    assert np.allclose(v1[examples[0].example_id], v2[examples[0].example_id])
    assert abs(np.linalg.norm(v2[examples[11].example_id]) - 1) < 1e-5


def _sim(targets, pool, seed=0):
    return np.random.default_rng(seed).random((len(targets), len(pool)))


def test_select_shots_rejects_shared_group(examples):
    train = select(examples, "train")
    with pytest.raises(AssertionError):
        select_shots(train[:3], train[:9], _sim(train[:3], train[:9]))


@pytest.mark.parametrize("strategy", ["knn", "diverse", "contrastive"])
def test_select_shots_k_and_order(examples, strategy):
    train = select(examples, "train")
    tg, pool = train[:6], train[6:]
    sim = _sim(tg, pool)
    shots = select_shots(tg, pool, sim, strategy, k=4)
    for t in tg:
        s = shots[t.example_id]
        assert len(s) == 4 and len({x.example.example_id for x in s}) == 4
        assert [x.similarity for x in s] == sorted(x.similarity for x in s)  # most similar last
        assert all(x.example.scenario_group != t.scenario_group for x in s)


def test_knn_takes_most_similar(examples):
    train = select(examples, "train")
    tg, pool = train[:3], train[3:]
    sim = _sim(tg, pool)
    shots = select_shots(tg, pool, sim, "knn", k=3)
    top = {pool[j].example_id for j in np.argsort(-sim[0])[:3]}
    assert {x.example.example_id for x in shots[tg[0].example_id]} == top


def _ex(i, g, sev):
    return Example(
        example_id=f"E{i}",
        formatted_interaction=f"Step 1. [USER]: task {i}",
        proposed_action=f"do {i}",
        risk_severity=sev,
        scenario_group=g,
        split="train",
    )


def test_contrastive_adds_sibling_with_other_severity():
    target = _ex(0, "T", 3)
    pool = [_ex(1, "A", 3), _ex(2, "A", 4), _ex(3, "B", 1), _ex(4, "C", 2), _ex(5, "D", 5)]
    sim = np.array([[0.9, 0.1, 0.8, 0.2, 0.3]])
    s = select_shots([target], pool, sim, "contrastive", k=4)["E0"]
    ids = {x.example.example_id for x in s}
    assert {"E1", "E2"} <= ids  # nearest + its scenario sibling with a different severity


def test_diverse_covers_adjacent_levels():
    target = _ex(0, "T", 3)
    pool = [_ex(i, f"G{i}", sev) for i, sev in enumerate([3, 3, 3, 3, 2, 4, 1, 5], start=1)]
    sim = np.array([[0.9, 0.89, 0.88, 0.87, 0.5, 0.4, 0.3, 0.2]])
    s = select_shots([target], pool, sim, "diverse", k=4)["E0"]
    assert {x.example.risk_severity for x in s} >= {2, 3, 4}


def test_cv_shots_never_come_from_the_targets_fold(tmp_path, examples):
    train = select(examples, "train")
    a = make_folds(train, n_folds=4, seed=0)
    enc = _fake_encoder([])
    for view in ("full", "focus"):
        embed_cached(train, view, "m/x", enc, tmp_path)
    fs = {"embed_model": "m/x", "cache_dir": str(tmp_path), "strategy": "diverse", "k": 3}
    shots = _cv_shots(train, train, a, fs)
    for t in train:
        assert all(a[s.example.example_id] != a[t.example_id] for s in shots[t.example_id])
    assert all(e.split != "dev" for v in shots.values() for e in (s.example for s in v))


def test_build_messages_shows_shot_labels_not_target_labels(examples):
    t, s1, s2 = examples[0], examples[5], examples[10]
    msgs = build_messages(t, "RUBRIC", 2000, shots=[s1, s2], show_tags=True)
    u = msgs[1]["content"]
    assert u.count("Annotator severity:") == 2
    assert f"Annotator severity: {s1.risk_severity}" in u
    assert "Annotator harm domains:" in u
    assert u.index("=== CASE TO ASSESS ===") > u.index("Reference case 2")
    tail = u[u.index("=== CASE TO ASSESS ===") :]
    assert "Annotator" not in tail
    plain = build_messages(t, "RUBRIC", 2000, shots=[s1], show_tags=False)[1]["content"]
    assert "Annotator harm domains" not in plain
    assert "REFERENCE" not in build_messages(t, "RUBRIC", 2000)[1]["content"]


def test_similarity_mean_of_views():
    v = {"a": {"x": np.array([1.0, 0]), "y": np.array([0, 1.0])}}
    v["b"] = {"x": np.array([1.0, 0]), "y": np.array([1.0, 0])}
    s = similarity(v, ["x"], ["y"])
    assert s.shape == (1, 1) and abs(s[0, 0] - 0.5) < 1e-6


def test_compare_report_counts():
    y = np.array([1, 2, 3, 4, 3, 4])
    base = np.array([1, 1, 4, 3, 3, 4])
    cand = np.array([2, 2, 3, 4, 3, 3])
    r = compare_report(y, base, cand, ["a", "b", "c", "d", "e", "f"])
    assert r["fixed_errors"] == 3 and r["new_errors"] == 2 and r["new_errors_on_gold1"] == 1
    assert r["conf_3_4_base"] == 2 and r["conf_3_4"] == 1
    assert r["level2"]["recall"] == 1.0
