import importlib.util
import json
import subprocess
import sys

import numpy as np
import pytest
import yaml

from agentrisk.data.folds import make_folds, save_folds
from agentrisk.finetune.plan import nested_matrix, oof_matrix, split_ids, stage_holdouts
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


def test_prediction_matrices_never_use_a_model_that_saw_the_fold():
    ids = [f"e{i}" for i in range(10)]
    folds = [i % 5 for i in range(10)]
    by_fold = dict(zip(ids, folds, strict=True))
    # Each fake run's "distribution" is a bitmask-like record of the folds it trained on.
    runs = {}
    for h in stage_holdouts(1, folds) + stage_holdouts(2, folds):
        seen = [0.0 if k in h else 1.0 for k in range(5)]
        runs[h] = {i: seen for i in ids if by_fold[i] in h}
    stage1 = oof_matrix(runs, ids, folds)
    assert all(stage1[r, k] == 0 for r, k in enumerate(folds))
    for outer in range(5):
        m = nested_matrix(runs, ids, folds, outer)
        assert (m[:, outer] == 0).all()
        assert all(m[r, k] == 0 for r, k in enumerate(folds))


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
    # A gain that comes from three groups only must not be adopted.
    few = s1.copy()
    few[[2, 10, 18]] = y[[2, 10, 18]]
    checks = m.stage2_checks(y, s1, few, s1, folds, g)
    assert checks["gain >= 0.010"] and not checks["gain > 0 without top 3 groups"]


@pytest.fixture
def tiny_model(tmp_path, examples):
    """A random two-layer Qwen3 with a word-level tokenizer, saved to disk."""
    pytest.importorskip("peft")
    torch = pytest.importorskip("torch")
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


def test_padding_does_not_change_predictions(tiny_model):
    from transformers import AutoTokenizer

    from agentrisk.finetune.train import load_model, predict

    tok = AutoTokenizer.from_pretrained(tiny_model["model"])
    model, _ = load_model(tiny_model, tok, "cpu")
    rng = np.random.default_rng(0)
    rows = [rng.integers(3, 60, n).tolist() for n in (5, 40, 17)]
    together = predict(model, rows, tiny_model, tok.pad_token_id, "cpu")
    alone = np.vstack([predict(model, [r], tiny_model, tok.pad_token_id, "cpu") for r in rows])
    assert np.allclose(together, alone, atol=0.02)
    assert np.allclose(together.sum(1), 1)
    assert len({tuple(np.round(p, 3)) for p in together}) == 3


def test_training_learns_and_is_reproducible(tiny_model, examples):
    from transformers import AutoTokenizer

    from agentrisk.finetune.train import train_and_predict

    train = [e for e in examples if e.split == "train"]
    tok = AutoTokenizer.from_pretrained(tiny_model["model"])
    dist, meta = train_and_predict(train[:36], train[36:], tiny_model, tok, "cpu")
    again, _ = train_and_predict(train[:36], train[36:], tiny_model, tok, "cpu")
    assert dist.shape == (12, 5) and np.allclose(dist.sum(1), 1)
    assert meta["train_loss"][-1] < meta["train_loss"][0] - 0.3
    assert np.array_equal(dist, again)


def test_scripts_end_to_end(tiny_model, examples, tmp_path):
    """Both scripts, both stages, on synthetic data: resume, stage gate, reports."""
    train = [e for e in examples if e.split == "train"]
    tiny_model["train"]["epochs"] = 1
    data = tmp_path / "data"
    data.mkdir()
    (data / "train.jsonl").write_text("\n".join(e.model_dump_json() for e in train) + "\n")
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(tiny_model))
    a = make_folds(train, 4, 0)
    save_folds(a, tmp_path / "folds.json")
    judges = tmp_path / "results/judges"
    judges.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for name in ("qwen38_27b_awq_v1", "gemma4_31b_qat_v1"):
        with (judges / f"{name}_train.jsonl").open("w") as fh:
            for e in train:
                d = rng.dirichlet(np.eye(5)[e.risk_severity - 1] * 3 + 0.3).tolist()
                fh.write(json.dumps({"example_id": e.example_id, "dist": d}) + "\n")

    folds = str(tmp_path / "folds.json")
    common = ["--data-dir", str(data), "--config", str(cfg), "--folds", folds]

    def run(script, *args):
        cmd = [sys.executable, str(ROOT / "scripts" / script), *common, *args]
        return subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)

    fit = ("step14_lora_train.py", "--device", "cpu", "--stage")
    r = run(*fit, "2")
    assert r.returncode != 0 and "stage-1 GO" in r.stderr
    r = run(*fit, "1")
    assert r.returncode == 0, r.stderr
    assert run(*fit, "1").stdout.count("done, skipping") == 4
    r = run("step14_lora_compare.py", "--stage", "1")
    assert r.returncode == 0, r.stderr
    assert "PRE-REGISTERED DECISION" in r.stdout

    gate = tmp_path / "results/lora/lora_qwen3_8b_cls_v1_stage1.json"
    gate.write_text(json.dumps({"go": True}))
    r = run(*fit, "2")
    assert r.returncode == 0, r.stderr
    r = run("step14_lora_compare.py", "--stage", "2")
    assert r.returncode == 0, r.stderr
    assert "PRE-REGISTERED DECISION" in r.stdout
