#!/usr/bin/env python
"""Stage 2 of SFT distillation: read raw API traces, run the matrl rubric on
each, write rejection-sampled subset in SFT chat-messages format.

Reads JSONL produced by ``scripts/distill_sft_traces.py``. For every row
with ``ok=True``, runs the matrl rubric components against the assistant
message (validity, stability, novelty, mace_consistency). Then keeps rows
matching ``--filter`` (a Python expression over the score names).

Output rows are SFT-ready:

    {
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user",   "content": "..."},
        {"role": "assistant", "content": "..."}
      ],
      "metadata": {
        "prompt_id": "train-000042",
        "source_model": "gpt-5.4-mini",
        "source_cost_usd": 0.0014,
        "validity_reward": 1.0,
        "stability_reward": 0.6,
        "novelty_reward": 1.0,
        "mace_consistency": 0.0
      }
    }

The rubric requires CHGNet + MACE on GPU and (for stability + novelty)
``MP_API_KEY`` in the environment. Without the key, stability and novelty
return 0/NaN; the filter still works but those signals are degraded.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import matrl  # noqa: F401 — loads .env
import verifiers as vf
from matrl.evaluators.remote_mlip import build_reward_engine
from matrl.evaluators.mace_wrapper import build_mace
from matrl.evaluators.reference_db import build_ref_db
from matrl.rubrics.stability import (
    mace_consistency,
    novelty_reward,
    stability_reward,
    validity_reward,
)


async def score_one(parser, chgnet, mace, ref_db, assistant_text: str) -> dict:
    """Run validity / stability / novelty / mace_consistency on one trace."""
    completion = [{"role": "assistant", "content": assistant_text}]
    state: dict = {}
    v = await validity_reward(parser=parser, completion=completion, state=state)
    out = {
        "validity_reward": float(v),
        "stability_reward": 0.0,
        "novelty_reward": 0.0,
        "mace_consistency": 0.0,
    }
    if v != 1.0:
        return out
    out["stability_reward"] = float(await stability_reward(state=state, chgnet=chgnet))
    out["novelty_reward"] = float(await novelty_reward(state=state, ref_db=ref_db))
    out["mace_consistency"] = float(await mace_consistency(state=state, mace=mace))
    return out


async def main_async(args: argparse.Namespace) -> None:
    inp = Path(args.input)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if not inp.is_file():
        raise FileNotFoundError(f"--input not found: {inp}")

    # Load raw traces
    raw_rows: list[dict] = []
    with inp.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                raw_rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"WARNING: skipping malformed jsonl line: {e}")
    print(f"Loaded {len(raw_rows)} rows from {inp}")

    # Compile filter expression once
    try:
        filter_code = compile(args.filter, "<filter>", "eval")
    except SyntaxError as e:
        raise SystemExit(f"Bad --filter expression: {e}")

    # Build rubric collaborators
    print("Loading CHGNet / MACE / MP ReferenceDB ...")
    parser = vf.XMLParser(["reasoning", "structure"], answer_field="structure")
    # Same selection as the training envs (remote equflashv2 when the
    # reward-env vars are set; see scripts/r3_reward_env.sh) — the SFT
    # rejection filter must accept/reject on the engine training will use.
    chgnet = build_reward_engine()
    mace = build_mace()
    ref_db = build_ref_db()
    print("Rubric ready.")

    funnel = {
        "total": 0,
        "ok_api_call": 0,
        "valid": 0,
        "match_filter": 0,
        "score_errors": 0,
    }
    kept = 0
    with out.open("w") as fout:
        for i, row in enumerate(raw_rows):
            funnel["total"] += 1
            if not row.get("ok", False):
                continue
            funnel["ok_api_call"] += 1
            messages = row.get("messages") or []
            assistant = next(
                (m["content"] for m in reversed(messages) if m.get("role") == "assistant"),
                None,
            )
            if assistant is None:
                continue
            try:
                scores = await score_one(parser, chgnet, mace, ref_db, assistant)
            except Exception as e:
                funnel["score_errors"] += 1
                print(f"  [{i}] score error on {row.get('prompt_id')}: {type(e).__name__}: {str(e)[:140]}")
                continue
            if scores["validity_reward"] == 1.0:
                funnel["valid"] += 1
            try:
                matches = bool(eval(filter_code, {"__builtins__": {}}, scores))
            except Exception as e:
                funnel["score_errors"] += 1
                print(f"  [{i}] filter eval error: {type(e).__name__}: {e}")
                continue
            if not matches:
                continue
            funnel["match_filter"] += 1
            out_row = {
                "messages": messages,
                "metadata": {
                    "prompt_id": row.get("prompt_id"),
                    "source_model": row.get("model"),
                    "source_cost_usd": row.get("cost_usd", 0.0),
                    **scores,
                },
            }
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            kept += 1
            if kept % args.log_every == 0:
                print(
                    f"  kept {kept}  (valid {funnel['valid']} / api-ok {funnel['ok_api_call']})",
                    flush=True,
                )

    print()
    print("=== FILTER FUNNEL ===")
    for k, v in funnel.items():
        print(f"  {k:>16s}: {v}")
    if funnel["total"] > 0:
        print(f"  keep-rate: {100 * kept / funnel['total']:.1f}% of raw rows")
        print(f"  keep-rate-of-valid: {100 * kept / max(1, funnel['valid']):.1f}%")
    print(f"\nWrote {kept} SFT rows to {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default="data/sft/raw_traces.jsonl")
    p.add_argument("--output", default="data/sft/filtered_traces.jsonl")
    p.add_argument(
        "--filter",
        default="validity_reward == 1.0 and stability_reward > 0.0",
        help=(
            "Python expression over score variables "
            "(validity_reward, stability_reward, novelty_reward, mace_consistency). "
            "Default keeps validity-passing traces whose e_above_hull actually "
            "computed (CHGNet energy not NaN AND on a valid MP hull). "
            "Default: %(default)r"
        ),
    )
    p.add_argument("--log-every", type=int, default=25)
    args = p.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
