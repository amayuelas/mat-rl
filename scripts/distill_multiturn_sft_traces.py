#!/usr/bin/env python
"""Synthesize multi-turn tool-trace SFT examples from MP-20 gold structures.

Builds deterministic trajectories:
  retrieve_materials → propose_structure → evaluate_structure → submit

No API calls — uses ground-truth Wyckoff from the dataset ``answer`` field.
Output JSONL rows compatible with ``scripts/filter_sft_traces.py`` (``ok=True``,
``messages`` list). Tool results are embedded as assistant reasoning + synthetic
user tool-result blocks for cold-start SFT on the 5-tool surface.

Usage:
  python scripts/distill_multiturn_sft_traces.py --num-prompts 200 \\
    --output data/sft/multiturn_raw_traces.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matrl  # noqa: F401
from matrl.data.targets import SYSTEM_PROMPT_MULTITURN, build_mp20_dataset


def _synthetic_trace(
    *,
    prompt_id: str,
    user: str,
    wyckoff: str,
    system: str,
    elements_hint: str,
) -> dict:
    """One scripted successful rollout ending in submit."""
    retrieve_result = json.dumps(
        {
            "matches": [
                {
                    "mp_id": "mp-synthetic-1",
                    "formula": "example",
                    "e_above_hull": 0.02,
                    "bulk_modulus_gpa": 120.0,
                    "hhi": 0.35,
                }
            ]
        }
    )
    propose_result = json.dumps(
        {
            "candidate_id": "c0",
            "valid": True,
            "composition": "synthetic",
            "n_atoms": 8,
        }
    )
    eval_result = json.dumps(
        {
            "candidate_id": "c0",
            "e_above_hull": 0.03,
            "formation_energy": -1.5,
            "hhi": 0.38,
            "bulk_modulus_gpa": 110.0,
            "evaluations_remaining": 3,
        }
    )
    submit_result = json.dumps({"submitted": True, "candidate_id": "c0"})

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
        {
            "role": "assistant",
            "content": (
                "<reasoning>\n"
                "I'll retrieve known materials in this chemical system, propose a "
                "candidate inspired by stable entries, evaluate it, then submit.\n"
                "</reasoning>\n"
                f"[tool_call retrieve_materials(query=\"{elements_hint}\")]"
            ),
        },
        {"role": "user", "content": f"[tool_result retrieve_materials]\n{retrieve_result}"},
        {
            "role": "assistant",
            "content": (
                "<reasoning>\nRegister the candidate structure in Wyckoff format.\n"
                "</reasoning>\n"
                f"[tool_call propose_structure(wyckoff_text=...)]\n{wyckoff}"
            ),
        },
        {"role": "user", "content": f"[tool_result propose_structure]\n{propose_result}"},
        {
            "role": "assistant",
            "content": (
                "<reasoning>\nEvaluate stability before submitting.\n</reasoning>\n"
                "[tool_call evaluate_structure(candidate_id=\"c0\")]"
            ),
        },
        {"role": "user", "content": f"[tool_result evaluate_structure]\n{eval_result}"},
        {
            "role": "assistant",
            "content": (
                "<reasoning>\nThis candidate is viable; submitting as final answer.\n"
                "</reasoning>\n"
                "[tool_call submit(candidate_id=\"c0\")]"
            ),
        },
        {"role": "user", "content": f"[tool_result submit]\n{submit_result}"},
    ]
    return {
        "prompt_id": prompt_id,
        "ok": True,
        "trace_type": "multiturn",
        "messages": messages,
        "gold_wyckoff": wyckoff,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--num-prompts", type=int, default=200)
    p.add_argument("--start-index", type=int, default=0)
    p.add_argument("--max-evaluations", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--output", default="data/sft/multiturn_raw_traces.jsonl")
    args = p.parse_args()

    needed = args.start_index + args.num_prompts
    ds = build_mp20_dataset(split=args.split, max_rows=needed if needed > 0 else None)
    rows = list(ds)[args.start_index : args.start_index + args.num_prompts]

    system = SYSTEM_PROMPT_MULTITURN.format(
        max_evaluations=args.max_evaluations, max_turns=args.max_turns
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n = 0
    with out_path.open("w") as f:
        for i, row in enumerate(rows):
            user = row["prompt"][-1]["content"]
            wyckoff = row.get("answer") or ""
            if not str(wyckoff).strip():
                continue
            info = row.get("info") or "{}"
            try:
                meta = json.loads(info) if isinstance(info, str) else info
            except json.JSONDecodeError:
                meta = {}
            elements = meta.get("elements") or meta.get("formula") or "Li, O"
            if isinstance(elements, list):
                elements_hint = ", ".join(elements)
            else:
                elements_hint = str(elements)

            pid = f"{args.split}-mt-{args.start_index + i:06d}"
            trace = _synthetic_trace(
                prompt_id=pid,
                user=user,
                wyckoff=str(wyckoff).strip(),
                system=system,
                elements_hint=elements_hint,
            )
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
            n += 1

    print(f"Wrote {n} synthetic multiturn traces to {out_path}")


if __name__ == "__main__":
    main()
