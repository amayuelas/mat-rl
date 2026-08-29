#!/usr/bin/env python
"""Drop SFT traces that exceed the trainer's seq_len, rather than truncating.

prime-rl packs samples into seq_len windows and truncates anything longer. For
a multi-turn trace that is the worst failure mode available: the cut lands at
the END of the episode, removing the submit turn and the final tool results, so
the model trains on an episode that never concludes — exactly the behavior the
corpus exists to teach against. Dropping the trace loses one example; keeping
it teaches a truncated one.

Reports which prompt modes were dropped, because property traces are the
longest (they iterate most) and are also the scarcest.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument(
        "--margin", type=int, default=256,
        help="headroom for chat-template scaffolding the raw text misses",
    )
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    rows = [json.loads(line) for line in args.corpus.open() if line.strip()]
    tools_tok = len(tok(json.dumps(rows[0].get("tools") or []))["input_ids"])
    budget = args.seq_len - tools_tok - args.margin

    kept, dropped = [], Counter()
    for r in rows:
        text = "".join(
            str(m.get("content") or "")
            + "".join(json.dumps(tc) for tc in (m.get("tool_calls") or []))
            for m in r["messages"]
        )
        if len(tok(text)["input_ids"]) <= budget:
            kept.append(r)
            continue
        info = r.get("metadata", {}).get("info")
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except (TypeError, ValueError):
                info = {}
        dropped[(info or {}).get("target_type", "?")] += 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(rows)
    print(
        f"kept {len(kept)}/{n} traces "
        f"(seq_len {args.seq_len} - {tools_tok} tool tokens - {args.margin} margin "
        f"= {budget} budget) -> {args.output}"
    )
    if dropped:
        print(f"dropped as over-length: {dict(dropped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
