#!/usr/bin/env python
"""Drop SFT traces longer than the trainer's seq_len, measured through the REAL renderer.

Same purpose as ``filter_corpus_by_length.py`` (truncation cuts the END of a
multi-turn episode, removing the submit turn — dropping is strictly better than
teaching a truncated episode), but the token count is exact instead of estimated.

The older script tokenizes a concatenation of ``content`` + ``tool_calls`` and
subtracts a fixed margin for template scaffolding. That undercounts this corpus
in two ways: it never counts ``reasoning_content`` (the whole point of the r9
corpus) and it can't know how much the chat template injects per turn. Here we
build the actual training sample through the same renderer the trainer will use,
so the number we compare against seq_len is the number the trainer will see.

Costs one full render per row. That is ~0.1s/row via a hand-coded renderer and
~0.5s/row via DefaultRenderer (which re-renders every prefix), so a
1k-row corpus takes seconds to minutes — run it once per (model, seq_len).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _render_ids(renderer, messages, tools) -> list[int]:
    """Token ids of the training sample, exactly as the trainer builds it.

    Mirrors prime_rl/trainer/sft/data.py: ensure_final_stop=True appends the
    stop token when the last turn lacks one, which is one more token than a
    bare render (no-op for ChatML-style templates and for DefaultRenderer). Handles both return shapes of
    build_training_sample: the (token_ids, loss_mask) tuple of older
    prime-rl and the RenderedTrainingSample dataclass of >= 0.7.0.
    """
    from renderers.base import build_training_sample
    import inspect

    # Always pass an explicit role filter: DefaultRenderer has no sampled_mask
    # and build_training_sample refuses role_to_mask=None for it (prime-rl
    # patch 0004 makes the trainer do the same). For renderers that DO have a
    # sampled_mask the token_ids are identical either way; only the loss mask
    # differs, and the filter never looks at it.
    kwargs = {"role_to_mask": lambda m: m["role"] == "assistant", "tools": tools}
    if "ensure_final_stop" in inspect.signature(build_training_sample).parameters:
        kwargs["ensure_final_stop"] = True
    sample = build_training_sample(renderer, messages, **kwargs)
    if isinstance(sample, tuple):
        return list(sample[0])
    return list(sample.token_ids)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--seq-len", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--renderer",
        required=True,
        help="renderer name, e.g. 'qwen3.5' or 'default' — must match the "
        "[renderer] block of the SFT config this corpus is built for",
    )
    ap.add_argument(
        "--preserve-thinking",
        action="store_true",
        help="set preserve_thinking_between_tool_calls on the renderer. Not "
        "supported by (and unnecessary for) DefaultRenderer, whose template "
        "governs thinking retention directly.",
    )
    args = ap.parse_args()

    from renderers.base import create_renderer
    from renderers.configs import _CONFIG_BY_NAME
    from transformers import AutoTokenizer

    cfg_kwargs = {}
    if args.preserve_thinking:
        cfg_kwargs["preserve_thinking_between_tool_calls"] = True
    config = _CONFIG_BY_NAME[args.renderer](**cfg_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    renderer = create_renderer(tokenizer, config)
    print(f"renderer: {type(renderer).__name__} for {args.model}")

    rows = [json.loads(line) for line in args.corpus.open() if line.strip()]

    # Mirror the trainer's own accounting: it drops the first token of the
    # label sequence and the last input token, so a row occupies len-1 slots.
    kept, dropped, failed = [], Counter(), Counter()
    lengths = []
    for row in rows:
        try:
            input_ids = _render_ids(renderer, row["messages"], row.get("tools"))
        except Exception as e:  # noqa: BLE001 — report, don't abort the corpus
            failed[f"{type(e).__name__}: {str(e)[:80]}"] += 1
            continue
        lengths.append(len(input_ids))
        if len(input_ids) - 1 <= args.seq_len:
            kept.append(row)
            continue
        info = row.get("metadata", {}).get("info")
        if isinstance(info, str):
            try:
                info = json.loads(info)
            except (TypeError, ValueError):
                info = {}
        dropped[(info or {}).get("target_type", "?")] += 1

    if failed:
        print(f"WARNING render failures (excluded): {dict(failed)}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for row in kept:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    if lengths:
        s = sorted(lengths)
        pct = lambda q: s[int(q * (len(s) - 1))]  # noqa: E731
        print(
            f"rendered tokens: min={s[0]} p50={pct(0.5)} p90={pct(0.9)} "
            f"p99={pct(0.99)} max={s[-1]}"
        )
    print(f"kept {len(kept)}/{len(rows)} traces at seq_len {args.seq_len} -> {args.output}")
    if dropped:
        print(f"dropped as over-length: {dict(dropped)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
