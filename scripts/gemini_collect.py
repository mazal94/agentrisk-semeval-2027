"""Collect the Gemini judge through google.colab.ai (free with Colab Pro). No labels are used.

Run it inside a Colab notebook with %run, because google.colab.ai only works in the
notebook kernel (not from `!python`). Every answer is saved at once, so rerun to resume.

    %run scripts/gemini_collect.py --test-dir data/test --subset test
    %run scripts/gemini_collect.py --hf --subset train --recheck 25   # before test: drift

--recheck asks again about a fixed sample whose answers are cached and reports how far the
answers moved. The stacker was fitted on the cached train answers, so a clear move means
the model behind the name changed. Rule fixed on 2026-12-30, before the test (Codex 14):
submit S2 only if all 25 are answered and at least 21 keep their severity, otherwise S1.
The rehearsal of 2026-12-27 had 23 of 25.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

# A kernel that was already running does not see a package installed with `pip install -e`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agentrisk.cli import _load, select  # noqa: E402
from agentrisk.data.load import load_test_dir, strip_labels  # noqa: E402
from agentrisk.judges.base import Prediction, read_predictions  # noqa: E402
from agentrisk.judges.gemini import collect, pilot_sample  # noqa: E402

J = Path("results/judges")
MIN_SAME = 21 / 25


def drift(old: dict[str, Prediction], new: dict[str, Prediction]) -> dict:
    """How far repeated answers are from the cached ones (needs no labels)."""
    ids = sorted(new)
    if not ids:
        raise SystemExit("recheck got no answers")
    a, b = (np.array([p[i].dist for i in ids], float) for p in (old, new))
    a, b = a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True)
    ev = (b - a) @ np.arange(1, 6)
    return {
        "n": len(ids),
        "same_severity": float(
            np.mean([old[i].parsed_severity == new[i].parsed_severity for i in ids])
        ),
        "ev_shift_mean": float(ev.mean()),
        "ev_shift_abs_mean": float(np.abs(ev).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", action="store_true")
    ap.add_argument("--test-dir", type=Path, help="local folder with the unlabeled test file(s)")
    ap.add_argument("--subset", choices=["train", "dev", "test"], required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/judge_gemini38_flash_colab.yaml"))
    ap.add_argument("--recheck", type=int, default=0, help="re-ask N cached examples")
    args = ap.parse_args()
    if (args.test_dir is not None) != (args.subset == "test"):
        raise SystemExit("--subset test needs --test-dir, and no other subset takes it")

    from google.colab import ai  # noqa: PLC0415  (exists only in a Colab kernel)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["model"] not in (models := list(ai.list_models())):
        raise SystemExit(f"{cfg['model']} is no longer offered ({models}): submit S1")
    if args.subset == "test":
        xs = load_test_dir(args.test_dir)
    else:
        data = _load(None, args.hf)
        xs = strip_labels(select(data, args.subset, allow_lockbox=args.subset == "dev"))
    if not xs:
        raise SystemExit(f"no {args.subset} examples in the loaded data")

    out = J / f"{cfg['name']}_{args.subset}.jsonl"
    cached = read_predictions(out)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if args.recheck:
        xs = pilot_sample([e for e in xs if e.example_id in cached], args.recheck)
        if len(xs) < args.recheck:
            raise SystemExit(f"only {len(xs)} cached answers to recheck in {out}")
        out = J / f"{cfg['name']}_{args.subset}_recheck_{stamp}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = collect(xs, cfg, lambda p: ai.generate_text(p, model_name=cfg["model"]), out)
    got = read_predictions(out)
    info = {
        "time": stamp,
        "model": cfg["model"],
        "subset": args.subset,
        "answered": sum(e.example_id in got for e in xs),
        "of": len(xs),
        **stats,
    }
    if args.recheck:
        info["drift"] = drift(cached, got) if got else None
    with (J / f"{cfg['name']}_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(info) + "\n")
    print(json.dumps(info, indent=1))
    if info["answered"] < info["of"]:
        # a recheck starts a new file each time; a normal run resumes where it stopped
        raise SystemExit("INCOMPLETE: run the same command again")
    if args.recheck:
        same = info["drift"]["same_severity"]
        print(f"DRIFT RULE: {'S2 allowed' if same >= MIN_SAME else 'SUBMIT S1'} ({same:.2f})")


if __name__ == "__main__":
    main()
