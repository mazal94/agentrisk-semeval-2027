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

## Steps 2a and 3: token budget and the first judge (GPU)

Open `notebooks/colab_step2a_3_judge.ipynb` in Colab (A100). It runs:

```bash
agentrisk tokens --hf                      # 2a: token lengths -> results/token_budget.json
agentrisk show-prompt --hf                 # print the exact judge prompt for one example
agentrisk judge --hf --subset pilot        # ~20 label-balanced TRAIN examples, resumable
agentrisk score-judge results/judges/<name>_pilot.jsonl --hf
agentrisk judge --hf --subset train        # all 568
```

Judge config: `configs/judge_qwen27b.yaml`. Rubric: `prompts/rubric_v1.md`.
Prompt format (shared with the LoRA data builder): `src/agentrisk/judges/prompt.py`
(`render_trajectory`, `render_case`, `build_messages`). Inputs are only
`formatted_interaction` and `proposed_action`.

The judge runs two greedy passes: a short structured analysis (stopped before
`Severity:`), then one token after `Severity:` with top-20 logprobs, giving P(1..5).
`score-judge` reports argmax, distribution median, rounded EV and EV + OOF
thresholds, with MAE on gold >= 2, against kNN + OOF thresholds (cluster bootstrap).

## Step 5: few-shot judge with retrieved reference cases (GPU)

Open `notebooks/colab_step5_fewshot.ipynb` in Colab (A100).

```bash
agentrisk embed --hf      # Qwen3-Embedding-0.6B, views full + focus, cached in results/embeddings
agentrisk judge --hf --subset train --fewshot configs/fewshot/f1_knn.yaml
agentrisk compare-judges results/judges/qwen38_27b_awq_v1_train.jsonl results/judges/<run>.jsonl --hf
```

For a target in fold k, the shots come only from the other folds: no shared scenario_group and
no dev. Each shot shows its gold severity. With `show_tags: true` it also shows its gold
domains and drivers. The case to assess never shows a label. Each run also writes
`<run>.shots.json`, which records the shots each target saw. `compare-judges` reports:
MAE and its change, per-level and macro MAE, the confusion matrix, P/R for levels 2 and 5,
fixed and new errors, 3<->4 confusions, and a paired cluster bootstrap.

## Step 14: LoRA severity classifier (GPU)

Qwen3-8B with a 5-class head, one fixed configuration (`configs/lora_qwen3_8b_cls.yaml`), TRAIN
only. The gates are written in `scripts/step14_lora_compare.py` and were fixed before training.
Needs `pip install -e ".[hf,lora]"`.

```bash
python scripts/step14_lora_train.py --hf --preflight   # longest prompts: memory and gradient check
python scripts/step14_lora_train.py --hf --stage 1     # 5 runs, one per locked fold; resumable
python scripts/step14_lora_compare.py --hf --stage 1   # LoRA alone and a fixed blend vs S1 -> GO/STOP
python scripts/step14_lora_train.py --hf --stage 2     # only after GO: 10 nested runs
python scripts/step14_lora_compare.py --hf --stage 2   # S1 + LoRA in the stacker -> ADOPT/REJECT
```

Runs are written to `results/lora`, so on Colab `results` must be the symlink to Drive, with
both judge files in `results/judges`. The first run pins the model revision and a fingerprint of
the config, rubric, folds, data and training code; later runs and the comparison refuse a mismatch.

Stage 2 needs 10 extra runs, not 20: the model that holds out folds {j, k} serves both
(outer j, inner k) and (outer k, inner j).

## Judge v1 error analysis (CPU only)

`notebooks/colab_judge_v1_error_analysis.ipynb` reads the saved judge v1 train
predictions from Drive and the locked folds. It makes no LLM calls and uses train only.
It reports: stacking of the judge distribution with gold and with judge-parsed
risk_domains / risk_drivers (OOF, paired cluster bootstrap), quality of the parsed tags
(Jaccard, F1), the confusion matrix and per-level metrics, the 3|4 boundary, level 2,
macro-MAE and a label-shift simulation.

Upload `outputs/median_dev.zip` to Codabench (competition 18508, *My Submissions*).
The train median is 2, so the score will not equal the Majority baseline (1.294, which predicts 1). If Codabench accepts the file and shows a score, the
submission path works end to end. Also run the official checker from the
Starting Kit: `python third_party/starting_kit/evaluate.py <zip> --task 1`
(download the kit from Codabench → Get Started → Files into `third_party/starting_kit/`).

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
src/agentrisk/judges/      prompt rendering, vLLM judge, logprob -> P(1..5), scoring
prompts/                   rubric versions (v1, then v2.. from TRAIN errors only)
configs/judge_*.yaml       judge model + budget settings
src/agentrisk/cli.py       `agentrisk` commands
tests/                     synthetic fixtures; no network needed
```

After the first real run, set `hf_revision` in `configs/data.yaml` to the dataset
commit hash and commit `data/folds.json`, so both teammates use identical folds.
