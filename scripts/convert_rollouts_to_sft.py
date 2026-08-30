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
import ast
import json
import re
from pathlib import Path

import matrl  # noqa: F401  (loads .env)
from matrl.envs.stability_multi_turn import (
    DEFAULT_MAX_EVALUATIONS,
    DEFAULT_MAX_TURNS,
    _format_multiturn_system_prompt,
)


def _canonical_system(
    max_turns: int,
    max_evaluations: int,
    *,
    property_tools: bool = False,
    band_gap_budget: int = 8,
    bulk_modulus_budget: int = 2,
) -> str:
    # Built by the ENV's own formatter so the rewrite can never drift from
    # what the student sees at RL time. --property-tools must match how the
    # rollouts were collected: rewriting a property_tools=True trace with the
    # 6-tool prompt would show the teacher calling tools the system message
    # never declared.
    return _format_multiturn_system_prompt(
        max_turns,
        max_evaluations,
        property_tools=property_tools,
        band_gap_budget=band_gap_budget,
        bulk_modulus_budget=bulk_modulus_budget,
    )


def _rollout_info(rec: dict) -> dict:
    info = rec.get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (TypeError, ValueError):
            return {}
    return info if isinstance(info, dict) else {}


# Per-mode property gate: metric produced by the corresponding rubric
# component (the collection run must enable it via rubric_weight_overrides,
# otherwise the metric is absent and every property trace is dropped —
# loudly, via the `property` counter).
_PROPERTY_METRIC = {
    "band_gap": "band_gap_target_reward",
    "bulk_modulus": "bulk_modulus_target_reward",
}


def _best_eval_cut(completion: list[dict]) -> tuple[int, str] | None:
    """Find where to cut a non-submitting trace for the submit appendix.

    Returns (index_after_best_eval_tool_result, best_candidate_id), or None
    if no successful evaluate_structure result exists. "Best" follows the
    env's own best_evaluated rule: lowest e_above_hull.
    """
    best: tuple[float, int, str] | None = None  # (e_hull, msg_index, cand_id)
    for i, m in enumerate(completion):
        if m.get("role") != "tool":
            continue
        # Tool results are serialized as Python reprs (None/True, single
        # quotes), not JSON; fall back accordingly.
        raw = m.get("content") or ""
        try:
            payload = json.loads(raw)
        except (TypeError, ValueError):
            try:
                payload = ast.literal_eval(raw)
            except (TypeError, ValueError, SyntaxError):
                continue
        if not isinstance(payload, dict) or "e_above_hull" not in payload:
            continue
        cand = payload.get("candidate_id")
        e_hull = payload.get("e_above_hull")
        if cand is None or not isinstance(e_hull, (int, float)) or e_hull != e_hull:
            continue
        if best is None or e_hull < best[0]:
            best = (float(e_hull), i, str(cand))
    if best is None:
        return None
    return best[1] + 1, best[2]


def _oai_message(msg: dict) -> dict:
    """Convert verifiers' flat tool_calls (JSON strings) to OAI nested form.

    prime-rl's SFT loader deserializes ``tool_call["function"]["arguments"]``;
    verifiers rollouts store each call as a flat JSON string
    ``{"id", "name", "arguments"}``.
    """
    tcs = msg.get("tool_calls")
    if not tcs:
        return msg
    out = []
    for tc in tcs:
        if isinstance(tc, str):
            tc = json.loads(tc)
        if "function" in tc:
            out.append(tc)
        else:
            out.append(
                {
                    "id": tc.get("id"),
                    "type": "function",
                    "function": {"name": tc.get("name"), "arguments": tc.get("arguments")},
                }
            )
    return {**msg, "tool_calls": out}


def _submit_appendix(cand_id: str) -> list[dict]:
    """Assistant submit turn + tool result, matching the env's real formats."""
    call_id = f"call_sft_submit_{cand_id}"
    return [
        {
            "role": "assistant",
            "content": "",
            # Native reasoning channel: the qwen3.5 renderer emits this as the
            # turn's <think> block (see _relocate_reasoning).
            "reasoning_content": (
                "This is my best evaluated candidate; submitting it as the "
                "final answer within the turn budget."
            ),
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "submit",
                        "arguments": json.dumps({"candidate_id": cand_id}),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call_id,
            # Match the env's Python-repr serialization of tool results.
            "content": str({"submitted": True, "candidate_id": cand_id, "reason": None}),
        },
    ]


_REASONING_RE = re.compile(r"<reasoning>\s*(.*?)\s*</reasoning>\s*", re.DOTALL)


def _relocate_reasoning(msg: dict) -> dict:
    """Move ``<reasoning>...</reasoning>`` out of ``content`` into
    ``reasoning_content``.

    prime-rl's data model splits an assistant message into (content,
    reasoning_content, tool_calls); the qwen3.5 renderer emits
    ``reasoning_content`` as the turn's native ``<think>`` block
    (docs/algorithms.md "Renderers"). Leaving the teacher's reasoning as XML
    inside ``content`` would instead train the student to print literal
    <reasoning> tags in its visible output — the wrong channel.

    Also drops the teacher's always-None ``reasoning_content`` /
    ``thinking_blocks`` keys (Gemini's OpenAI-compat endpoint never returns
    its hidden thinking) rather than serializing nulls into training rows.
    """
    if msg.get("role") != "assistant":
        return msg
    msg = {k: v for k, v in msg.items() if k != "thinking_blocks"}
    if msg.get("reasoning_content") is None:
        msg.pop("reasoning_content", None)
    content = msg.get("content") or ""
    blocks = _REASONING_RE.findall(content)
    if not blocks:
        return msg
    remainder = _REASONING_RE.sub("", content).strip()
    # A native-reasoning teacher can emit BOTH channels (its own
    # reasoning_content plus prompt-demanded <reasoning> XML). The native
    # channel is the teacher's real thinking — keep it and discard the XML
    # duplicate rather than overwriting native with the XML summary.
    native = (msg.get("reasoning_content") or "").strip()
    return {
        **msg,
        "content": remainder,
        "reasoning_content": native or "\n\n".join(b for b in blocks if b),
    }


def convert(rec: dict, system: str, append_submit: bool = False) -> dict | None:
    messages = []
    for m in rec["prompt"]:
        if m.get("role") == "system":
            messages.append({"role": "system", "content": system})
        else:
            messages.append(m)
    if not any(m.get("role") == "system" for m in messages):
        messages.insert(0, {"role": "system", "content": system})

    completion = list(rec["completion"])
    trace_type = "multiturn_teacher"
    if append_submit:
        cut = _best_eval_cut(completion)
        if cut is None:
            return None
        cut_idx, cand_id = cut
        completion = completion[:cut_idx] + _submit_appendix(cand_id)
        trace_type = "multiturn_teacher_submit_appendix"

    messages.extend(_relocate_reasoning(_oai_message(m)) for m in completion)
    return {
        "messages": messages,
        # Verifiers-shape tool schemas; prime-rl's SFT loader converts them to
        # OAI form so the renderer can bake them into the system rendering.
        "tools": rec.get("tool_defs"),
        "metadata": {
            "example_id": rec.get("example_id"),
            "info": rec.get("info"),
            "metrics": rec.get("metrics"),
            "trace_type": trace_type,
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
    ap.add_argument(
        "--append-submit",
        action="store_true",
        help=(
            "For quality-passing traces that ran out of turns without "
            "submitting: truncate after the best candidate's evaluation and "
            "append a synthetic submit turn (the one missing behavior)."
        ),
    )
    ap.add_argument("--min-stability", type=float, default=1e-9)
    ap.add_argument("--min-novelty", type=float, default=0.5)
    ap.add_argument(
        "--property-tools",
        action="store_true",
        help="Rollouts were collected with property_tools=True: keep the "
        "predict_band_gap / calculate_bulk_modulus lines in the canonical "
        "system prompt.",
    )
    ap.add_argument("--band-gap-budget", type=int, default=8)
    ap.add_argument("--bulk-modulus-budget", type=int, default=2)
    ap.add_argument(
        "--min-property",
        type=float,
        default=1.0,
        help="Gate for property-conditioned traces: the row's "
        "band_gap/bulk_modulus target reward must reach this (1.0 = the "
        "submission actually HIT the target window). SFT should teach what "
        "success looks like, not what trying looks like.",
    )
    args = ap.parse_args()

    system = _canonical_system(
        args.max_turns,
        args.max_evaluations,
        property_tools=args.property_tools,
        band_gap_budget=args.band_gap_budget,
        bulk_modulus_budget=args.bulk_modulus_budget,
    )
    kept, appended = 0, 0
    dropped = {
        "submit": 0, "validity": 0, "stability": 0, "novelty": 0,
        "no_eval": 0, "property": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as out:
        for path in args.results:
            for line in path.open():
                if not line.strip():
                    continue
                rec = json.loads(line)
                m = rec.get("metrics", {})
                if m.get("validity_reward") != 1.0:
                    dropped["validity"] += 1
                    continue
                if not (m.get("stability_reward", 0.0) >= args.min_stability):
                    dropped["stability"] += 1
                    continue
                if not (m.get("novelty_reward", 0.0) >= args.min_novelty):
                    dropped["novelty"] += 1
                    continue
                metric = _PROPERTY_METRIC.get(_rollout_info(rec).get("target_type"))
                if metric is not None and not (
                    m.get(metric, 0.0) >= args.min_property
                ):
                    dropped["property"] += 1
                    continue
                submitted = m.get("submission_reward") == 1.0
                if submitted:
                    row = convert(rec, system)
                elif args.append_submit:
                    row = convert(rec, system, append_submit=True)
                    if row is None:
                        dropped["no_eval"] += 1
                        continue
                    appended += 1
                elif args.no_require_submit:
                    row = convert(rec, system)
                else:
                    dropped["submit"] += 1
                    continue
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                kept += 1

    total = kept + sum(dropped.values())
    print(f"kept {kept}/{total} traces -> {args.output} ({appended} with submit appendix)")
    print(f"dropped: {dropped}")


if __name__ == "__main__":
    main()
