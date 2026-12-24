import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from agentrisk.data.folds import make_folds, save_folds
from agentrisk.finetune.plan import nested_matrix, oof_matrix, split_ids, stage_holdouts
from agentrisk.finetune.runs import (
    RunError,
    experiment_id,
    quarantine,
    read_run,
    resolve_experiment,
    write_run,
)
from agentrisk.finetune.train import build_text, lr_factor, system_prompt
from agentrisk.paths import repo_root

ROOT = repo_root()


def _script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()

    def apply_chat_template(self, messages, **kwargs):
        return "\n".join(m["content"] for m in messages)


def test_stage_holdouts():
    folds = [0, 1, 2, 3, 4, 4]
    assert stage_holdouts(1, folds) == [(0,), (1,), (2,), (3,), (4,)]
    assert len(stage_holdouts(2, folds)) == 10


def test_split_ids_keeps_groups_apart(examples):
    train = [e for e in examples if e.split == "train"]
    a = make_folds(train, 4, 0)
    group = {e.example_id: e.scenario_group for e in train}
    tr, va = split_ids(a, (0, 2))
    assert sorted(tr + va) == sorted(a)
    assert not {group[i] for i in tr} & {group[i] for i in va}
    assert {a[i] for i in va} == {0, 2}
    with pytest.raises(ValueError):
        split_ids(a, (0, 1, 2, 3))


def test_prediction_matrices_use_the_exact_run_and_row():
    ids = [f"e{i}" for i in range(10)]
    folds = [i % 5 for i in range(10)]
    by_fold = dict(zip(ids, folds, strict=True))
    # Each fake prediction records the run it came from and its own row number.
    runs = {
        h: {i: [h[0], h[-1], len(h), int(i[1:]), 0] for i in ids if by_fold[i] in h}
        for h in stage_holdouts(1, folds) + stage_holdouts(2, folds)
    }
    assert oof_matrix(runs, ids, folds).tolist() == [[k, k, 1, r, 0] for r, k in enumerate(folds)]
    for outer in range(5):
        want = [
            [min(k, outer), max(k, outer), 1 if k == outer else 2, r, 0]
            for r, k in enumerate(folds)
        ]
        assert nested_matrix(runs, ids, folds, outer).tolist() == want


def test_run_files_are_validated_and_recoverable(tmp_path):
    a = {f"e{i}": i % 3 for i in range(9)}
    ids = split_ids(a, (1,))[1]
    good = np.full((3, 5), 0.2)

    def read(exp="x", assignment=a):
        return read_run(tmp_path, "m", (1,), assignment, exp)

    with pytest.raises(FileNotFoundError):
        read()
    write_run(tmp_path, "m", (1,), ids, good, {"experiment": "x"})
    assert set(read()) == set(ids)
    with pytest.raises(RunError, match="different experiment"):
        read("y")
    with pytest.raises(RunError, match="exactly"):
        read(assignment=a | {"e0": 1})
    path = tmp_path / "m_holdout1.jsonl"
    path.write_text(path.read_text()[:-20])  # truncated by a disconnect
    with pytest.raises(RunError):
        read()
    quarantine(tmp_path, "m", (1,))
    assert not path.exists() and (tmp_path / "m_holdout1.jsonl.bad0").exists()
    for bad in (np.full((3, 5), np.nan), np.full((3, 5), 0.3)):
        write_run(tmp_path, "m", (1,), ids, bad, {"experiment": "x"})
        with pytest.raises(RunError):
            read()


def test_experiment_file_pins_revision_and_rejects_changes(tmp_path):
    parts = {"config": "c", "folds": "f"}
    first = resolve_experiment(tmp_path, "m", parts, lambda: "rev1")
    assert resolve_experiment(tmp_path, "m", parts, lambda: "rev2") == first
    assert first["model_revision"] == "rev1"
    with pytest.raises(RunError, match="different folds"):
        resolve_experiment(tmp_path, "m", parts | {"folds": "g"}, lambda: "rev1")


def test_input_text_has_no_labels(examples):
    e = examples[0]
    system = system_prompt("v1")
    assert "## Severity levels" in system and "Answer format" not in system
    text = build_text(e, system, FakeTokenizer(), 6000)
    assert e.proposed_action in text
    other = e.model_copy(update={"risk_severity": 5, "risk_domains": ["X"], "risk_drivers": ["Y"]})
    assert build_text(other, system, FakeTokenizer(), 6000) == text


def test_lr_schedule():
    f = [lr_factor(s, 100, 10) for s in range(101)]
    assert f[0] == pytest.approx(0.1) and f[9] == f[10] == 1.0 and f[100] == 0.0
    assert all(a >= b for a, b in zip(f[10:], f[11:], strict=False))


def test_decision_rules():
    m = _script("step14_lora_compare")
    assert m.stage1_decision(0.35, 0.005)
    assert not m.stage1_decision(0.36, 0.02)
    assert not m.stage1_decision(0.25, 0.004)

    y = np.tile([1, 3, 4, 4], 50)
    folds = np.repeat(np.arange(5), 40)
    g = np.array([f"g{i // 2}" for i in range(200)])
    s1 = np.where(np.arange(200) % 8 == 2, 3, y)  # 25 errors, spread over all folds
    assert all(m.stage2_checks(y, s1, y, s1, folds, g).values())
    assert not any(m.stage2_checks(y, y, s1, y, folds, g).values())
    # Four of five folds not worse is enough, three is not; a tie with the control fails.
    for n_bad, ok in ((1, True), (2, False)):
        mixed = y.copy()
        worse = np.flatnonzero((folds < n_bad) & (np.arange(200) % 4 == 1))
        mixed[worse] = 4
        assert m.stage2_checks(y, s1, mixed, s1, folds, g)[">= 4 of 5 folds not worse"] is ok
    assert not m.stage2_checks(y, s1, y, y, folds, g)["beats the control"]
    # A gain that comes from three groups only must not be adopted.
    few = s1.copy()
    few[[2, 10, 18]] = y[[2, 10, 18]]
    checks = m.stage2_checks(y, s1, few, s1, folds, g)
    assert checks["gain >= 0.010"] and not checks["gain > 0 without top 3 groups"]


@pytest.fixture
def tiny_model(tmp_path, examples):
    """A random two-layer Qwen3 with a word-level tokenizer, saved to disk."""
    if not os.environ.get("AGENTRISK_REQUIRE_LORA"):  # set in the CI job that must run these
        pytest.importorskip("peft")
        pytest.importorskip("torch")
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    words = system_prompt("v1") + " ".join(
        f"{e.formatted_interaction} {e.proposed_action}" for e in examples
    )
    pre = pre_tokenizers.Whitespace()
    vocab = {"<unk>": 0, "<pad>": 1, "<gen>": 2}
    for w, _ in pre.pre_tokenize_str(words):
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="<unk>", pad_token="<pad>")
    fast.add_special_tokens({"additional_special_tokens": ["<gen>"]})
    fast.chat_template = (
        "{% for m in messages %}{{ m['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}<gen>{% endif %}"
    )
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(vocab),
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
        )
    )
    path = tmp_path / "tiny"
    model.save_pretrained(path)
    fast.save_pretrained(path)
    cfg = yaml.safe_load((ROOT / "configs/lora_qwen3_8b_cls.yaml").read_text())
    cfg["model"] = str(path)
    cfg["train"] |= {"epochs": 6, "lr": 1e-2}
    return cfg


def _load(cfg):
    from transformers import AutoTokenizer

    from agentrisk.finetune.train import load_model

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    return load_model(cfg, tok, "cpu"), tok


def test_head_reads_the_last_real_token(tiny_model):
    import torch

    from agentrisk.finetune.train import _batch, predict

    model, tok = _load(tiny_model)
    rows = [np.random.default_rng(n).integers(3, 60, n).tolist() for n in (5, 40, 17)]
    got = predict(model, rows, tiny_model, tok.pad_token_id, "cpu")
    base = model.get_base_model()
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        for r, p in zip(rows, got, strict=True):  # one row at a time, so no padding at all
            ids, mask = _batch([r], tok.pad_token_id, "cpu")
            last = base.model(input_ids=ids, attention_mask=mask).last_hidden_state[0, -1]
            want = torch.softmax(base.score(last).double(), -1).numpy()
            assert np.allclose(p, want, atol=0.02)
    assert len({tuple(np.round(p, 3)) for p in got}) == 3


def test_adapters_get_gradients_and_the_base_stays_frozen(tiny_model):
    from agentrisk.finetune.train import check_gradients, fit

    model, tok = _load(tiny_model)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    rows = [np.random.default_rng(n).integers(3, 60, 12).tolist() for n in range(8)]
    fit(model, rows, [1, 2, 3, 4, 5, 1, 2, 3], tiny_model, tok.pad_token_id, "cpu")
    for n, p in model.named_parameters():
        changed = not p.equal(before[n])
        assert changed == p.requires_grad, n
    assert sum("lora_" in n for n in before) == 2 * 2 * 7  # A and B, 2 layers, 7 modules

    for n, p in model.named_parameters():
        p.grad = None if not p.requires_grad else p.new_zeros(p.shape)
        if "score" in n and p.requires_grad:
            p.grad += 1.0
    with pytest.raises(RuntimeError, match="no gradient signal"):  # only the head learns
        check_gradients(model)


def test_training_learns_and_is_reproducible(tiny_model, examples):
    from transformers import AutoTokenizer

    from agentrisk.finetune.train import encode, preflight, train_and_predict

    tok = AutoTokenizer.from_pretrained(tiny_model["model"])
    train = [e for e in examples if e.split == "train"]
    rows = encode(train, tiny_model, tok)
    levels = [e.risk_severity for e in train[:36]]
    args = (rows[:36], levels, rows[36:], tiny_model, tok, "cpu")
    dist, meta = train_and_predict(*args)
    again, _ = train_and_predict(*args)
    assert dist.shape == (12, 5) and np.allclose(dist.sum(1), 1)
    assert meta["train_loss"][-1] < meta["train_loss"][0] - 0.3
    assert np.array_equal(dist, again)
    assert preflight(rows, tiny_model, tok, "cpu")["max_tokens"] == max(map(len, rows))
    with pytest.raises(ValueError, match="tokens >"):
        encode(train, tiny_model | {"max_length": 50}, tok)


def test_scripts_end_to_end(tiny_model, examples, tmp_path):
    """Both scripts and both stages on synthetic data, with the gate and file checks."""
    train = [e for e in examples if e.split == "train"]
    tiny_model["train"]["epochs"] = 1
    name = tiny_model["name"]
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(e.model_dump_json() for e in train) + "\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(tiny_model))
    a = make_folds(train, 4, 0)
    save_folds(a, tmp_path / "folds.json")
    judges, lora = tmp_path / "results/judges", tmp_path / "results/lora"
    judges.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for judge in ("qwen38_27b_awq_v1", "gemma4_31b_qat_v1"):  # uninformative judges
        with (judges / f"{judge}_train.jsonl").open("w") as fh:
            for e in train:
                d = rng.dirichlet(np.ones(5)).tolist()
                fh.write(json.dumps({"example_id": e.example_id, "dist": d}) + "\n")

    folds = str(tmp_path / "folds.json")
    common = ["--data-dir", str(data), "--config", str(cfg), "--folds", folds]

    def run(script, *args, ok=True):
        cmd = [sys.executable, str(ROOT / "scripts" / f"step14_lora_{script}.py"), *common, *args]
        r = subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)
        assert (r.returncode == 0) is ok, r.stdout + r.stderr
        return r.stdout + r.stderr

    fit = ("train", "--device", "cpu", "--stage")
    assert "stage-1 GO" in run(*fit, "2", ok=False)
    run(*fit, "1")
    broken = lora / f"{name}_holdout2.jsonl"
    broken.write_text(broken.read_text()[:100])
    out = run(*fit, "1")
    assert out.count("done, skipping") == 3 and "set aside" in out
    assert "STOP" in run("compare", "--stage", "1")  # an untrained tiny model is useless
    assert "stage 1 said STOP" in run(*fit, "2", ok=False)

    # Replace stage 1 by near-perfect predictions: the old decision must not apply to them.
    exp_id = experiment_id(json.loads((lora / f"{name}_experiment.json").read_text()))
    level = {e.example_id: e.risk_severity for e in train}
    for h in stage_holdouts(1, list(a.values())):
        ids = split_ids(a, h)[1]
        dist = np.array([np.eye(5)[level[i] - 1] * 0.8 + 0.04 for i in ids])
        write_run(lora, name, h, ids, dist, {"experiment": exp_id})
    assert "belongs to other runs" in run(*fit, "2", ok=False)
    assert "GO -> stage 2" in run("compare", "--stage", "1")
    run(*fit, "2")
    assert len(list(lora.glob("*_holdout?-?.jsonl"))) == 6
    assert "PRE-REGISTERED DECISION" in run("compare", "--stage", "2")

    cfg.write_text(cfg.read_text() + "# edited\n")
    assert "different config" in run("compare", "--stage", "2", ok=False)
