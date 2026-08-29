#!/usr/bin/env python
"""Build a coverage-balanced SFT subset instead of training on everything.

The r5 corpus is 4087 traces, 61% of them element_set, and SFT here is a
cold start: the model only has to learn the output format and the tool loop
before RL takes over. Measured on the full-corpus run, loss fell 0.31 -> 0.13
within 40 steps (~320 examples, under 8% of one epoch) — format saturates
almost immediately, and the remaining ~1500 steps are refinement the RL stage
is supposed to provide. Worse, over-fitting before GRPO collapses policy
entropy, which is exactly what starves the within-group advantage signal.

So: keep every scarce example, cap the abundant ones, and select for coverage
rather than volume.

  * Property traces (band_gap, bulk_modulus) are kept in full — they are the
    new behavior and there are only a few hundred.
  * Composition modes are capped, and within a mode the sampler maximizes
    diversity rather than sampling uniformly: traces are bucketed by
    (assistant turns, number of DISTINCT tools used) and drawn round-robin
    across buckets, so short 3-tool episodes and long 7-tool ones are both
    represented instead of whatever the head of the distribution happens to be.
  * Selection is seeded and therefore reproducible.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

# Scarce modes: keep everything. Abundant modes: cap.
DEFAULT_CAPS = {
    "element_set": 500,
    "formula": 250,
    "unconditional": 150,
    "band_gap": None,      # keep all
    "bulk_modulus": None,  # keep all
}


def _info(rec: dict) -> dict:
    info = rec.get("metadata", {}).get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (TypeError, ValueError):
            return {}
    return info if isinstance(info, dict) else {}


def _signature(rec: dict) -> tuple[int, int]:
    """Diversity bucket: (assistant turns, distinct tools used)."""
    turns = sum(1 for m in rec["messages"] if m.get("role") == "assistant")
    tools = {
        (t.get("function") or {}).get("name") or t.get("name")
        for m in rec["messages"]
        for t in (m.get("tool_calls") or [])
    }
    tools.discard(None)
    return turns, len(tools)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("corpus", type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--seed", type=int, default=0)
    for mode, cap in DEFAULT_CAPS.items():
        ap.add_argument(f"--cap-{mode.replace('_', '-')}", type=int, default=cap,
                        help=f"max {mode} traces (default {cap or 'all'})")
    args = ap.parse_args()
    caps = {m: getattr(args, f"cap_{m}") for m in DEFAULT_CAPS}

    rows = [json.loads(line) for line in args.corpus.open() if line.strip()]
    by_mode: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_mode[_info(r).get("target_type", "?")].append(r)

    rng = random.Random(args.seed)
    selected: list[dict] = []
    report: list[tuple[str, int, int, int]] = []
    for mode, pool in sorted(by_mode.items()):
        cap = caps.get(mode)
        if cap is None or cap >= len(pool):
            selected.extend(pool)
            report.append((mode, len(pool), len(pool), len({_signature(r) for r in pool})))
            continue
        # Round-robin across diversity buckets so the cap does not simply take
        # the most common trace shape.
        buckets: dict[tuple[int, int], list[dict]] = defaultdict(list)
        for r in pool:
            buckets[_signature(r)].append(r)
        for b in buckets.values():
            rng.shuffle(b)
        keys = sorted(buckets)
        rng.shuffle(keys)
        picked: list[dict] = []
        while len(picked) < cap:
            progressed = False
            for k in keys:
                if buckets[k] and len(picked) < cap:
                    picked.append(buckets[k].pop())
                    progressed = True
            if not progressed:
                break
        selected.extend(picked)
        report.append((mode, len(pool), len(picked), len({_signature(r) for r in picked})))

    rng.shuffle(selected)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as f:
        for r in selected:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = len(selected)
    print(f"selected {n}/{len(rows)} traces -> {args.output}\n")
    print(f"{'mode':<15}{'available':>10}{'kept':>7}{'share':>8}{'buckets':>9}")
    for mode, avail, kept, buckets in sorted(report, key=lambda x: -x[2]):
        print(f"{mode:<15}{avail:>10}{kept:>7}{100*kept/n:>7.1f}%{buckets:>9}")
    tools: Counter = Counter()
    for r in selected:
        for m in r["messages"]:
            for t in (m.get("tool_calls") or []):
                name = (t.get("function") or {}).get("name") or t.get("name")
                if name:
                    tools[name] += 1
    print("\ntool coverage in the subset:")
    for name, c in tools.most_common():
        print(f"  {name:<24}{c:>6}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
