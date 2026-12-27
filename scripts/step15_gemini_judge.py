"""Step 15: collect Gemini 4 Hydrogen severity probabilities on TRAIN (Batch API).

Needs GEMINI_API_KEY in the environment (Colab: a Secret). The key is never printed.
Creating a batch job is not idempotent, so the job name is saved right after creation
and a rerun picks the same job up instead of paying twice.

    python scripts/step15_gemini_judge.py --hf --stage pilot   # chooses the level, by cost only
    python scripts/step15_gemini_judge.py --hf --stage train   # the rest of train, one retry
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import yaml

from agentrisk.cli import _load, select
from agentrisk.data.load import strip_labels
from agentrisk.judges.base import append_predictions, read_predictions
from agentrisk.judges.gemini import (
    build_request,
    choose_level,
    fits_budget,
    parse_answer,
    pilot_sample,
    usd,
)

CFG = yaml.safe_load(Path("configs/judge_gemini4_hydrogen.yaml").read_text(encoding="utf-8"))
DONE = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
}


class State:
    """Small JSON file next to the predictions: job names, spend, chosen level."""

    def __init__(self, path: Path):
        self.path = path
        self.d = json.loads(path.read_text()) if path.exists() else {"jobs": {}}

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1))
        tmp.replace(self.path)

    def spent(self) -> float:
        return sum(j.get("usd", 0.0) for j in self.d["jobs"].values())


def run_job(client, state: State, tag: str, examples: list, level: str, out: Path) -> dict:
    """Create (or resume) one batch job, store its predictions, return its record."""
    job = state.d["jobs"].get(tag)
    if job and "usd" in job:
        return job
    if not job:
        batch = client.batches.create(
            model=CFG["model"],
            src=[build_request(e, CFG, level) for e in examples],
            config={"display_name": f"{CFG['name']}-{tag}"},
        )
        job = {"name": batch.name, "level": level, "ids": [e.example_id for e in examples]}
        state.d["jobs"][tag] = job
        state.save()
        print(f"{tag}: created {len(examples)} requests, thinking {level}", flush=True)
    wait = 15
    while (batch := client.batches.get(name=job["name"])).state.name not in DONE:
        print(f"{tag}: {batch.state.name}", flush=True)
        time.sleep(wait)
        wait = min(wait * 1.5, 120)
    if batch.state.name != "JOB_STATE_SUCCEEDED":
        raise SystemExit(f"{tag}: {batch.state.name} {batch.error}")

    responses = batch.dest.inlined_responses
    if len(responses) != len(job["ids"]):
        raise SystemExit(f"{tag}: {len(responses)} responses for {len(job['ids'])} requests")
    n_in = n_out = n_think = 0
    preds, bad = {}, {}
    for r in responses:
        key = (r.metadata or {}).get("key")
        if key not in job["ids"] or key in preds or key in bad:
            raise SystemExit(f"{tag}: response with an unknown or repeated id: {key!r}")
        if r.response is None:
            bad[key] = str(r.error)[:200]
            continue
        u = r.response.usage_metadata
        n_in += u.prompt_token_count or 0
        n_think += u.thoughts_token_count or 0
        n_out += (u.candidates_token_count or 0) + (u.thoughts_token_count or 0)
        p = parse_answer(key, r.response.text, CFG["name"])
        if p is None:
            c = r.response.candidates
            bad[key] = f"unusable answer, finish={c[0].finish_reason if c else 'blocked'}"
        else:
            p.n_prompt_tokens = u.prompt_token_count
            preds[key] = p
    have = read_predictions(out)
    append_predictions(out, [p for k, p in preds.items() if k not in have])
    n = len(job["ids"])
    job.update(usd=usd(n_in, n_out, CFG), n_ok=len(preds), bad=bad)
    state.save()
    print(
        f"{tag}: ok {len(preds)}/{n}, mean tokens in {n_in / n:.0f} out {n_out / n:.0f} "
        f"(thinking {n_think / n:.0f}), ${job['usd']:.3f}, total so far ${state.spent():.2f}",
        flush=True,
    )
    for k, why in list(bad.items())[:5]:
        print(f"  {k}: {why}")
    return job


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--data-dir", type=Path)
    ap.add_argument("--stage", choices=["pilot", "train"], required=True)
    ap.add_argument("--out", type=Path, default=Path("results/judges"))
    args = ap.parse_args()
    if not os.environ.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is not set")
    from google import genai  # noqa: PLC0415

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    train = strip_labels(select(_load(args.data_dir, args.hf), "train"))
    state = State(args.out / f"{CFG['name']}_state.json")
    pilot = pilot_sample(train, CFG["pilot_n"])

    def pilot_path(level: str) -> Path:
        return args.out / f"{CFG['name']}_pilot_{level}.jsonl"

    if args.stage == "pilot":

        def run(level: str) -> tuple[float, int]:
            job = run_job(client, state, f"pilot_{level}", pilot, level, pilot_path(level))
            if job["n_ok"] < 0.9 * len(pilot):
                raise SystemExit("more than 10% unusable answers: stop and look at the errors")
            ok, cost = fits_budget(job["usd"], len(pilot), len(train), CFG)
            print(
                f"thinking {level}: projected train ${cost:.2f} -> {'fits' if ok else 'too much'}"
            )
            return job["usd"], len(pilot)

        state.d["level"] = choose_level(run, len(train), CFG)
        state.save()
        print(f"CHOSEN LEVEL {state.d['level']}")
        return

    level = state.d.get("level")
    if not level:
        raise SystemExit("run --stage pilot first")
    out = args.out / f"{CFG['name']}_train.jsonl"
    have = read_predictions(out)
    append_predictions(
        out, [p for k, p in read_predictions(pilot_path(level)).items() if k not in have]
    )
    for tag in ("train", "train_retry"):
        if tag not in state.d["jobs"]:
            left = [e for e in train if e.example_id not in read_predictions(out)]
            if not left:
                break
        else:
            left = []
        run_job(client, state, tag, left, level, out)
    n = len(read_predictions(out))
    print(f"TRAIN DONE {n}/{len(train)}, spent ${state.spent():.2f}")


if __name__ == "__main__":
    main()
