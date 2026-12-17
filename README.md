# AgentRisk – SemEval-2027 Task 10, Subtask 1

Predict the risk severity (1–5) of an agent's final proposed action. Metric: MAE.
Plan: see the project's work-plan doc. This repo currently covers **steps 1–2**:
data loading, grouped folds, targeted EDA, cheap baselines, evaluation and
submission tooling.

## Setup

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev,hf]"
pytest -q && ruff check .
```

## Usage

```bash
# 1. folds on TRAIN (grouped by scenario_group, stratified by severity) -> data/folds.json
agentrisk folds --hf            # or: --data-dir <folder with exported json/jsonl + split_manifest.jsonl>

# 2. targeted EDA on TRAIN only -> results/eda.md
agentrisk eda --hf

# 3. grouped-CV baselines (median class, TF-IDF kNN, kNN + OOF thresholds,
#    and kNN with RANDOM folds as a templating diagnostic) -> results/baselines.json
agentrisk baselines --hf

# 4. pipeline check: median-class submission for dev -> outputs/median_dev.zip
agentrisk submit-median --hf
```

Upload `outputs/median_dev.zip` to Codabench (competition 18508, *My Submissions*).
Expected dev MAE ≈ the organisers' Majority baseline (1.294). If it matches, the
submission path works end to end. Also run the official checker from the
Starting Kit: `python third_party/starting_kit/evaluate.py <zip> --task 1`
(download the kit from Codabench → Get Started → Files into `third_party/starting_kit/`).

## Step 7b: LoRA training data

```bash
# in Colab (HF reachable); --tokenizer gives exact token lengths for the base model
uv pip install -e ".[hf,lora]"
agentrisk lora-data --hf --tokenizer Qwen/Qwen3-14B      # any HF tokenizer id of the base model
```

Writes (git-ignored) `data/lora/`:

```
<variant>/fold{0..4}/train.jsonl   train on folds != k  -> 5 models give OOF predictions
<variant>/fold{0..4}/val.jsonl     fold k (with targets, for eval loss and OOF scoring)
<variant>/full/train.jsonl         all 568 train (final model); --include-dev-in-full adds dev at lock time
<variant>/predict.jsonl            prompt-only, with --predict-split test
vocab.json, manifest.json          label vocab; rubric hash, label counts, token lengths
```

Variants: `aux` target is `{"risk_domains": [...], "risk_drivers": [...], "severity": N}`
(gold Subtask-2 fields as auxiliary targets, never in the prompt); `plain` is
`{"severity": N}`, the ablation. Each row has `messages` (system = short rubric,
user = `INTERACTION:` trajectory + `FINAL PROPOSED ACTION:`, assistant = target) for TRL `SFTTrainer`
with assistant-only loss. At inference, prefill the target up to `"severity": `
(`agentrisk.lora.dataset.severity_prefix`) and read the logits of tokens 1–5.
Settings in `configs/lora.yaml`; short rubric in `prompts/lora_rubric_short.md`.

## Rules this code enforces

- **dev is the lockbox.** `select(..., "dev")` raises unless `allow_lockbox=True`.
  Dev was split from train by scenario group by the organisers, so it is our best
  proxy for the hidden test. Open it only at the scheduled checks (Dec 30, Jan 6).
- **No scenario group spans two folds** (`check_folds`, tested).
- **Thresholds/calibration are fitted out-of-fold only.**
- **Compare systems with `paired_bootstrap`** (cluster bootstrap by scenario group);
  differences whose 95% CI includes 0 are noise.
- **Submissions:** integers 1–5 only, every id exactly once, `predictions.jsonl` at the ZIP root.

## Layout

```
configs/data.yaml          HF repo + pinned revision, fold seed
src/agentrisk/data/        schema, parse (steps), load (HF/local, lockbox guard), folds
src/agentrisk/eval/        metrics (MAE, QWK, ..., median decoding, thresholds), bootstrap
src/agentrisk/baselines/   median class, TF-IDF kNN label prior
src/agentrisk/analysis/    EDA report
src/agentrisk/submit/      write/validate/read submission ZIPs
src/agentrisk/cli.py       `agentrisk` commands
tests/                     synthetic fixtures; no network needed
```

After the first real run, set `hf_revision` in `configs/data.yaml` to the dataset
commit hash and commit `data/folds.json`, so both teammates use identical folds.
