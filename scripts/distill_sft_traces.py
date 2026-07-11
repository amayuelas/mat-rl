#!/usr/bin/env python
"""Stage 1 of SFT distillation: query an API model on MP-20 train prompts and
save EVERY raw response to JSONL (success and failure alike).

Output rows look like:

    {
      "prompt_id": "train-000042",
      "split": "train",
      "user": "Propose a thermodynamically stable inorganic crystal ...",
      "model": "gpt-5.4-mini",
      "temperature": 0.7,
      "ok": true,
      "messages": [
        {"role": "system", "content": "..."},
        {"role": "user",   "content": "..."},
        {"role": "assistant", "content": "<reasoning>...</reasoning><structure>...</structure>"}
      ],
      "input_tokens": 405, "output_tokens": 223, "cost_usd": 0.0014,
      "stop_reason": "stop", "wall_clock_s": 2.9, "timestamp": "2026-05-12T..."
    }

Failed calls write a row with ``ok=false`` and an ``error`` field. The script
is resumable: on restart it reads the existing output and skips any
``prompt_id`` already present.

Stage 2 (``scripts/filter_sft_traces.py``) reads this file and produces a
rejection-sampled SFT-ready subset by running the matrl rubric.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from datetime import datetime
from pathlib import Path

import matrl  # noqa: F401  — loads .env so OPENAI_API_KEY is in os.environ
from matrl.data.targets import SYSTEM_PROMPT, build_mp20_dataset
from openai import AsyncOpenAI

# Per-1M-token pricing (input, output) for OpenAI models we expect to use.
# If a model isn't in the table, cost is reported as 0; values are advisory.
PRICING_USD_PER_M: dict[str, tuple[float, float]] = {
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4": (2.50, 15.00),
    "gpt-5.5": (5.00, 30.00),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    # Gemini standard tier, prompts <= 200k tokens (ours are ~1k), per
    # https://ai.google.dev/gemini-api/docs/pricing (checked 2026-07-10).
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash": (0.30, 2.50),
}


async def call_once(
    client: AsyncOpenAI,
    *,
    model: str,
    system: str,
    user: str,
    max_completion_tokens: int,
    temperature: float | None,
) -> dict:
    """Single API call; returns dict with ok/content/usage/error."""
    t0 = time.time()
    kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "max_completion_tokens": max_completion_tokens,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature
    try:
        resp = await client.chat.completions.create(**kwargs)
    except Exception as e:  # rate limit, auth, model-not-found, etc.
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {str(e)[:300]}",
            "wall_clock_s": time.time() - t0,
        }
    return {
        "ok": True,
        "content": resp.choices[0].message.content or "",
        "input_tokens": int(resp.usage.prompt_tokens or 0),
        "output_tokens": int(resp.usage.completion_tokens or 0),
        "stop_reason": resp.choices[0].finish_reason or "",
        "wall_clock_s": time.time() - t0,
    }


def _load_done_ids(out_path: Path) -> set[str]:
    if not out_path.is_file():
        return set()
    done: set[str] = set()
    with out_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            pid = obj.get("prompt_id")
            if pid:
                done.add(pid)
    return done


async def main_async(args: argparse.Namespace) -> None:
    # Build prompts up to start_index + num_prompts (uses cache if present).
    needed = args.start_index + args.num_prompts
    ds = build_mp20_dataset(
        split=args.split,
        formula_frac=args.formula_frac,
        unconditional_frac=args.unconditional_frac,
        max_rows=needed if needed > 0 else None,
    )
    sliced = list(ds)[args.start_index : args.start_index + args.num_prompts]
    print(f"Built {len(sliced)} {args.split} prompts (start_index={args.start_index})")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_ids = _load_done_ids(out_path)
    print(f"Resumability: {len(done_ids)} prompt_ids already in {out_path}")

    todo: list[tuple[str, str]] = []
    for i, row in enumerate(sliced):
        pid = f"{args.split}-{args.start_index + i:06d}"
        if pid in done_ids:
            continue
        user = row["prompt"][0]["content"]
        todo.append((pid, user))
    print(f"To do this run: {len(todo)} prompts; concurrency={args.max_concurrent}")
    if not todo:
        return

    in_price, out_price = PRICING_USD_PER_M.get(args.model, (0.0, 0.0))
    if (in_price, out_price) == (0.0, 0.0):
        print(f"WARNING: unknown pricing for model {args.model!r}; cost will be reported as $0.")

    # Gemini models route through Google's OpenAI-compatible endpoint
    # (SFT distillation source is Gemini per the 2026-07-10 from-scratch plan);
    # anything else uses the stock OpenAI client. Override with --base-url /
    # --api-key-env for other providers.
    base_url = args.base_url
    api_key_env = args.api_key_env
    if args.model.startswith("gemini") and base_url is None:
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
        api_key_env = "GEMINI_API_KEY"
    client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get(api_key_env))
    sem = asyncio.Semaphore(args.max_concurrent)
    file_lock = asyncio.Lock()
    n_done = 0
    n_ok = 0
    total_cost = 0.0
    total_in = 0
    total_out = 0
    start = time.time()

    async def worker(prompt_id: str, user: str) -> None:
        nonlocal n_done, n_ok, total_cost, total_in, total_out
        async with sem:
            result = await call_once(
                client,
                model=args.model,
                system=SYSTEM_PROMPT,
                user=user,
                max_completion_tokens=args.max_completion_tokens,
                temperature=args.temperature,
            )
        row: dict = {
            "prompt_id": prompt_id,
            "split": args.split,
            "user": user,
            "model": args.model,
            "temperature": args.temperature,
            "max_completion_tokens": args.max_completion_tokens,
            "timestamp": datetime.utcnow().isoformat(timespec="seconds"),
        }
        cost = 0.0
        if result["ok"]:
            assistant = result["content"]
            row.update(
                ok=True,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                    {"role": "assistant", "content": assistant},
                ],
                input_tokens=result["input_tokens"],
                output_tokens=result["output_tokens"],
                stop_reason=result["stop_reason"],
                wall_clock_s=round(result["wall_clock_s"], 3),
            )
            cost = (
                result["input_tokens"] * in_price + result["output_tokens"] * out_price
            ) / 1e6
            row["cost_usd"] = round(cost, 6)
        else:
            row.update(
                ok=False,
                error=result["error"],
                wall_clock_s=round(result["wall_clock_s"], 3),
                cost_usd=0.0,
            )

        async with file_lock:
            with out_path.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_done += 1
            if result["ok"]:
                n_ok += 1
                total_cost += cost
                total_in += result["input_tokens"]
                total_out += result["output_tokens"]
            if n_done % args.log_every == 0 or n_done == len(todo):
                elapsed = time.time() - start
                rate = n_done / elapsed if elapsed > 0 else 0
                eta = (len(todo) - n_done) / rate if rate > 0 else 0
                print(
                    f"[{n_done}/{len(todo)}] ok={n_ok}  cost=${total_cost:.3f}  "
                    f"tokens={total_in}in/{total_out}out  "
                    f"rate={rate:.1f}/s  eta={eta:.0f}s",
                    flush=True,
                )

    await asyncio.gather(*(worker(pid, u) for pid, u in todo))

    print()
    print("=== DONE ===")
    print(f"  wrote {n_done} new rows to {out_path}")
    print(f"  api ok / total: {n_ok}/{n_done}")
    print(f"  total cost: ${total_cost:.4f} ({total_in} in + {total_out} out)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="gpt-5.4-mini", help="OpenAI model id (default: %(default)s)")
    p.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint (auto-set for gemini-* models)")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var holding the API key (auto-set for gemini-* models)")
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--formula-frac", type=float, default=0.2)
    p.add_argument("--unconditional-frac", type=float, default=0.0,
                   help="pass 0.2 for the 60/20/20 joint-SFT mix (plan §5)")
    p.add_argument("--num-prompts", type=int, default=500)
    p.add_argument("--start-index", type=int, default=0,
                   help="Skip the first N rows of the split. Useful for sharding or extending.")
    p.add_argument("--temperature", type=float, default=0.7,
                   help="Sampling temperature; pass --temperature -1 to omit the param (model default).")
    p.add_argument("--max-completion-tokens", type=int, default=2048)
    p.add_argument("--max-concurrent", type=int, default=8)
    p.add_argument("--output", default="data/sft/raw_traces.jsonl")
    p.add_argument("--log-every", type=int, default=10)
    args = p.parse_args()
    if args.temperature is not None and args.temperature < 0:
        args.temperature = None
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
