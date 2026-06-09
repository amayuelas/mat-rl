#!/usr/bin/env python
"""Convert saved multi-turn rollouts (vf-eval results.jsonl) into SFT rows.

Replaces the old synthetic-template approach: traces are REAL teacher
trajectories through the matrl-multiturn env — native tool calls, real
CHGNet/MP tool results — rejection-sampled on rubric metrics.

Default quality gates (override via flags):
  - explicit submit with a valid structure (submission_reward == 1.0)
  - validity passed (validity_reward == 1.0)
  - stability actually scored and gate open (stability_reward > 0)
  - not a rediscovery of a known MP entry (novelty_reward >= 0.5)

The system message is rewritten to the canonical multi-turn prompt so any
distillation-time nudge (``system_prompt_suffix``) does not leak into the
student's training data.

Usage:
  python scripts/convert_rollouts_to_sft.py runs/distill-mt-gpt54/evals/*/*/results.jsonl \
      --output data/sft/multiturn_traces.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matrl  # noqa: F401  (loads .env)
from matrl.data.targets import SYSTEM_PROMPT_MULTITURN
from matrl.envs.stability_multi_turn import DEFAULT_MAX_EVALUATIONS, DEFAULT_MAX_TURNS


def _canonical_system(max_turns: int, max_evaluations: int) -> str:
    return SYSTEM_PROMPT_MULTITURN.format(
        max_evaluations=max_evaluations, max_turns=max_turns
    )


def convert(rec: dict, system: str) -> dict:
    messages = []
    for m in rec["prompt"]:
        if m.get("role") == "system":
            messages.append({"role": "system", "content": system})
        else:
            messages.append(m)
    if not any(m.get("role") == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system})
    messages.extend(rec["completion"])
    return {
        "messages": messages,
        "metadata": {
            "example_id": rec.get("example_id"),
            "info": rec.get("info"),
            "metrics": rec.get("metrics"),
            "trace_type": "multiturn_teacher",
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", nargs="+", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--max-turns", type=int, default=DEFAULT_MAX_TURNS)
    ap.add_argument("--max-evaluations", type=int, default=DEFAULT_MAX_EVALUATIONS)
    ap.add_argument(
        "--no-require-submit",
        action="store_true",
        help="Also keep fallback-scored traces (no explicit submit).",
    )
    ap.add_argument("--min-stability", type=float, default=1e-9)
    ap.add_argument("--min-novelty", type=float, default=0.5)
    args = ap.parse_args()

    system = _canonical_system(args.max_turns, args.max_evaluations)
    kept, dropped = 0, {"submit": 0, "validity": 0, "stability": 0, "novelty": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for path in args.results:
            for line in path.open():
                if not line.strip():
                    continue
                rec = json.loads(line)
                m = rec.get("metrics", {})
                if not args.no_require_submit and m.get("submission_reward") != 1.0:
                    dropped["submit"] += 1
                    continue
                if m.get("validity_reward") != 1.0:
                    dropped["validity"] += 1
                    continue
                if not (m.get("stability_reward", 0.0) >= args.min_stability):
                    dropped["stability"] += 1
                    continue
                if not (m.get("novelty_reward", 0.0) >= args.min_novelty):
                    dropped["novelty"] += 1
                    continue
                out.write(json.dumps(convert(rec, system), ensure_ascii=False) + "\n")
                kept += 1

    total = kept + sum(dropped.values())
    print(f"kept {kept}/{total} traces -> {args.output}")
    print(f"dropped: {dropped}")


if __name__ == "__main__":
    main()
