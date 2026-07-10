#!/usr/bin/env python
"""Break out rewards by prompt mode (info.target_type) from vf-eval results.

Monitors the joint-training prompt mix (element_set / formula / unconditional):
the 60/20/20 split is a prior, and the rebalance signal is one mode's reward
lagging or its uniqueness gate firing disproportionately — this script is that
readout. See plans/matrl_eval_conditioning_plan.md §5.

Usage:
  python scripts/reward_by_target_type.py runs/eval-X/*/evals/*/*/results.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from statistics import mean

# Non-reward per-row columns to skip when auto-discovering reward components.
NON_REWARD_KEYS = {
    "example_id", "prompt", "completion", "answer", "info", "reward", "error",
    "timing", "is_completed", "is_truncated", "stop_condition", "metrics",
    "tool_defs", "token_usage", "num_turns", "state",
}


def _info(row: dict) -> dict:
    info = row.get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except json.JSONDecodeError:
            return {}
    return info if isinstance(info, dict) else {}


def summarize(path: str) -> dict:
    rows = [json.loads(l) for l in open(path) if l.strip()]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[_info(row).get("target_type", "unknown")].append(row)

    out: dict[str, dict] = {}
    for ttype, grp in sorted(groups.items()):
        component_keys = sorted(
            k for k in grp[0]
            if k not in NON_REWARD_KEYS and isinstance(grp[0][k], (int, float))
        )
        entry = {"n": len(grp), "reward": round(mean(r.get("reward") or 0.0 for r in grp), 4)}
        for k in component_keys:
            vals = [r[k] for r in grp if isinstance(r.get(k), (int, float))]
            if vals:
                entry[k] = round(mean(vals), 4)
        out[ttype] = entry
    return out


def main() -> None:
    paths = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not paths:
        print(__doc__, file=sys.stderr)
        sys.exit(1)
    summary = {p: summarize(p) for p in paths}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
