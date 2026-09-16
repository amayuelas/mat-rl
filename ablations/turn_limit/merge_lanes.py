#!/usr/bin/env python
"""Merge parallel generation lanes into one eval run.

    .venv/bin/python ablations/turn_limit/merge_lanes.py <name> <lane-name> [<lane-name> ...]

eval_T.sh generates one lane per GPU (`<name>--lane-<i>`, each carrying a
subset of the tracks) because `evals/run.py generate` runs its tracks
sequentially on one vLLM. This folds the lanes' track directories and manifest
entries into `runs/eval/<name>/` so `judge` sees a single run, exactly as the
r9 property evals did by hand (runs/eval/rl_r9_prop_chain.sh step 5).

Refuses to merge lanes whose protocol digest, model, max_turns or env
overrides differ — those would be different experiments in one table.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EVAL = REPO / "runs" / "eval"


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    name, lanes = argv[0], argv[1:]
    target = EVAL / name
    manifests = {}
    for lane in lanes:
        mf = EVAL / lane / "manifest.json"
        if not mf.is_file():
            raise SystemExit(f"{lane}: no manifest (generation never started?)")
        manifests[lane] = json.loads(mf.read_text())
    first = manifests[lanes[0]]
    keys = ("protocol", "model", "mode", "max_turns", "env_overrides", "thinking", "xml_reasoning")
    for lane, m in manifests.items():
        for k in keys:
            if m.get(k) != first.get(k):
                raise SystemExit(f"{lane} differs from {lanes[0]} in {k}: {m.get(k)!r} vs {first.get(k)!r}")

    if target.exists() and (target / "manifest.json").is_file():
        merged = json.loads((target / "manifest.json").read_text())
        for k in keys:
            if merged.get(k) != first.get(k):
                raise SystemExit(f"existing {name} differs from the lanes in {k}")
    else:
        target.mkdir(parents=True, exist_ok=True)
        merged = {k: v for k, v in first.items() if k != "tracks"}
        merged["name"] = name
        merged["tracks"] = {}
    merged["merged_from"] = sorted(set(merged.get("merged_from") or []) | set(lanes))

    for lane in lanes:
        m = manifests[lane]
        for tname, entry in (m.get("tracks") or {}).items():
            src = EVAL / lane / tname
            if tname in merged["tracks"] or (target / tname).exists():
                raise SystemExit(f"{tname} already present in {name} (from an earlier lane?) — not overwriting")
            if entry.get("status") != "ok":
                raise SystemExit(f"{lane}/{tname}: generation status {entry.get('status')} ({entry.get('reasons')}) — fix or regenerate before merging")
            shutil.move(str(src), str(target / tname))
            log = EVAL / lane / f"{tname}.log"
            if log.is_file():
                shutil.copy(log, target / f"{tname}.log")
            merged["tracks"][tname] = {**entry, "generated_in": lane}
            print(f"merged {lane}/{tname}: {entry['rollouts']} rollouts")
        merged["finished"] = max(str(merged.get("finished") or ""), str(m.get("finished") or ""))
    (target / "manifest.json").write_text(json.dumps(merged, indent=2))
    print(f"{name}: tracks {sorted(merged['tracks'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
