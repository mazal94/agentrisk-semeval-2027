"""Open-weights judge on vLLM (GPU only: Colab / Kaggle).

Two passes per example, both greedy:
1. Analysis: the model writes the short structured analysis of the rubric
   (material harm?, action type, authorization, domain, factors) and is stopped
   right before "Severity:".
2. Score: prompt + analysis + "Severity:" -> one token with top-k logprobs.
   P(1..5) comes from those logprobs (a full distribution, not just a number).

With `analysis: false` in the config only pass 2 runs (direct scoring); this is
the cheap ablation for step 4.
"""

from __future__ import annotations

import time
from pathlib import Path

from agentrisk.data.schema import Example, input_sha
from agentrisk.judges.base import (
    TOP_LOGPROBS,
    Prediction,
    append_predictions,
    cached_predictions,
    dist_from_logprobs,
    level_position,
    parse_severity,
)
from agentrisk.judges.prompt import ANSWER_PREFIX, build_messages, load_rubric


class VLLMJudge:
    def __init__(self, cfg: dict):
        from vllm import LLM  # noqa: PLC0415

        self.cfg = cfg
        self.name = cfg["name"]
        self.llm = LLM(
            model=cfg["model"],
            revision=cfg.get("revision"),
            tokenizer_revision=cfg.get("revision"),
            max_model_len=cfg["max_model_len"],
            gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.92),
            seed=0,
            **cfg.get("engine_kwargs", {}),
        )
        self.tok = self.llm.get_tokenizer()
        self.rubric = load_rubric(cfg.get("rubric", "v1"))
        self.shots: dict[str, list[Example]] = {}

    def set_shots(self, shots: dict[str, list[Example]]) -> None:
        """Labelled TRAIN reference cases per target id (step 5); empty = zero-shot."""
        self.shots = shots

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def prompt_text(self, ex: Example) -> str:
        fs = self.cfg.get("fewshot") or {}
        msgs = build_messages(
            ex,
            self.rubric,
            self.cfg["trajectory_max_tokens"],
            self.count,
            shots=self.shots.get(ex.example_id) if self.shots else None,
            shot_max_tokens=fs.get("shot_max_tokens", 700),
            show_tags=fs.get("show_tags", False),
        )
        return self.tok.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            **self.cfg.get("chat_template_kwargs", {}),
        )

    def _batch(self, exs: list[Example]) -> list[Prediction]:
        from vllm import SamplingParams  # noqa: PLC0415

        prompts = [self.prompt_text(e) for e in exs]
        if self.cfg.get("thinking"):
            prompts = self._think(prompts)
        if self.cfg.get("analysis", True):
            sp1 = SamplingParams(
                temperature=0.0,
                max_tokens=self.cfg.get("analysis_max_tokens", 384),
                stop=[ANSWER_PREFIX],
            )
            analyses = [o.outputs[0].text.rstrip() for o in self.llm.generate(prompts, sp1)]
        else:
            analyses = [""] * len(exs)
        scored = [
            p + (a + "\n" if a else "") + ANSWER_PREFIX
            for p, a in zip(prompts, analyses, strict=True)
        ]
        # A few tokens, not one: the tokenizer may emit a bare " " before the digit,
        # and the level distribution must be read at the digit's position.
        sp2 = SamplingParams(temperature=0.0, max_tokens=3, logprobs=TOP_LOGPROBS)
        outs = self.llm.generate(scored, sp2)
        preds = []
        for e, a, o in zip(exs, analyses, outs, strict=True):
            out = o.outputs[0]
            steps = [
                ({lp.decoded_token: lp.logprob for lp in pos.values()}, tid)
                for pos, tid in zip(out.logprobs, out.token_ids, strict=False)
            ]
            top = level_position([(t, self.tok.decode([tid])) for t, tid in steps])
            preds.append(
                Prediction(
                    example_id=e.example_id,
                    dist=dist_from_logprobs(top),
                    analysis=a,
                    parsed_severity=parse_severity(ANSWER_PREFIX + out.text),
                    n_prompt_tokens=len(o.prompt_token_ids),
                    judge=self.name,
                    input_sha=input_sha(e),
                )
            )
        return preds

    def _think(self, prompts: list[str]) -> list[str]:
        """Optional pass 0: let the model think, then close its thought channel.

        Config `thinking: {max_tokens, open, close}`; `open`/`close` are the model's
        thought-channel markers (Gemma 4: "<|channel>thought\\n" and "<channel|>").
        Greedy, bounded by max_tokens; a thought that hits the bound is closed as is.
        If the model opens no thought channel, an empty one is inserted, as the
        chat template does with thinking off. Pass 1 and 2 then run unchanged.
        """
        from vllm import SamplingParams  # noqa: PLC0415

        t = self.cfg["thinking"]
        if not hasattr(self, "think_stats"):
            self.think_stats = {"rows": 0, "tokens": 0, "hit_limit": 0, "no_thought": 0}
        close_ids = self.tok.encode(t["close"], add_special_tokens=False)
        sp0 = SamplingParams(
            temperature=0.0,
            max_tokens=t.get("max_tokens", 2048),
            stop_token_ids=close_ids if len(close_ids) == 1 else None,
            stop=None if len(close_ids) == 1 else [t["close"]],
            skip_special_tokens=False,
        )
        out = []
        for p, o in zip(prompts, self.llm.generate(prompts, sp0), strict=True):
            g = o.outputs[0]
            st = self.think_stats
            st["rows"] += 1
            st["tokens"] += len(g.token_ids)
            st["hit_limit"] += int(g.finish_reason == "length")
            text = g.text.split(t["close"])[0]
            if not text.startswith(t["open"]):
                st["no_thought"] += 1
                text = t["open"]
            out.append(p + text.rstrip("\n") + "\n" + t["close"])
        return out

    def run(self, examples: list[Example], out: Path, batch_size: int = 32) -> dict:
        """Score examples, appending to `out` after every batch (resumable)."""
        done = cached_predictions(out, examples)
        todo = [e for e in examples if e.example_id not in done]
        t0 = time.time()
        for i in range(0, len(todo), batch_size):
            append_predictions(out, self._batch(todo[i : i + batch_size]))
            n = min(i + batch_size, len(todo))
            rate = n / max(time.time() - t0, 1e-6) * 3600
            print(f"[{self.name}] {n}/{len(todo)} new, {rate:.0f} examples/hour", flush=True)
        secs = time.time() - t0
        return {
            "judge": self.name,
            "n_new": len(todo),
            "n_cached": len(done),
            "seconds": round(secs, 1),
            "examples_per_hour": round(len(todo) / secs * 3600, 1) if todo and secs else None,
            **({"thinking": self.think_stats} if hasattr(self, "think_stats") else {}),
        }
