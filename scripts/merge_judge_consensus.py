#!/usr/bin/env python
"""Compute the held-out consensus from INDEPENDENTLY-run judge passes.

    python scripts/merge_judge_consensus.py results/rl-mt/raw/orb_mt_id.json \
        results/rl-mt/raw/eqv3_mt_id.json [-o results/rl-mt/raw/heldout_mt_id.json]

Why this exists: judging a track with orb-mpa and eqv3 in ONE sun_from_eval
invocation makes wall time the slower judge — eqv3 at ~43 s/structure gates a
pass that orb-mpa finishes in ~35 min, and the two cannot be scheduled or
scaled separately. But the consensus is just an AND over per-structure
verdicts, so nothing forces the judges into one process. As of 2026-08-11
every single-judge pass records ``sun_flags`` (one char per structure, rollout
order: '1' SUN / '0' judged not-SUN / '-' not reconstructed) and ``align_key``
(a fingerprint of the reconstructed-structure sequence). This tool joins any
number of such passes into the same ``::consensus`` entry the combined run
would have produced.

Alignment is REFUSED, not guessed: if two passes carry different align_keys
they judged different structure sequences (different fallback settings,
different rollout files, a re-generated run) and a positional AND would be
meaningless.

The output is written next to the inputs in the same shape the pipeline's
combined heldout_*.json uses, so build_results_tables.py picks it up unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_pass(path: Path) -> tuple[str, str, dict, str]:
    """-> (track_key, judge_name, entry, align_key) for a single-judge pass."""
    data = json.loads(path.read_text())
    hits = [
        (k, v) for k, v in data.items()
        if isinstance(v, dict) and v.get("judge") and "sun_flags" in v
    ]
    if not hits:
        sys.exit(
            f"{path}: no judge entry with sun_flags — pass predates the flag "
            "dump (re-run with the current sun_from_eval.py)"
        )
    if len(hits) > 1:
        sys.exit(f"{path}: {len(hits)} judge entries; pass one single-judge file")
    key, entry = hits[0]
    base = key.rsplit("::", 1)[0]
    return base, entry["judge"], entry, entry["align_key"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("passes", nargs="+", type=Path)
    ap.add_argument("-o", "--out", type=Path, default=None)
    args = ap.parse_args()
    if len(args.passes) < 2:
        sys.exit("need at least two single-judge passes to form a consensus")

    loaded = [load_pass(p) for p in args.passes]

    bases = {b for b, _, _, _ in loaded}
    if len(bases) != 1:
        sys.exit(f"passes are for different tracks: {sorted(bases)}")
    base = bases.pop()

    keys = {a for _, _, _, a in loaded}
    if len(keys) != 1:
        detail = ", ".join(f"{j}={a}" for _, j, _, a in loaded)
        sys.exit(
            "ALIGNMENT MISMATCH — these passes judged different structure "
            f"sequences ({detail}). A positional AND would be meaningless; "
            "check --submit-fallback / rollout provenance."
        )

    flag_strs = {j: e["sun_flags"] for _, j, e, _ in loaded}
    lens = {len(f) for f in flag_strs.values()}
    if len(lens) != 1:
        sys.exit(f"flag-string lengths differ: { {j: len(f) for j, f in flag_strs.items()} }")
    n = lens.pop()

    names = list(flag_strs)
    votes = [sum(flag_strs[j][i] == "1" for j in names) for i in range(n)]
    need = len(names) // 2 + 1
    consensus = {
        "judges": names,
        "n": n,
        "sun_unanimous": sum(1 for v in votes if v == len(names)),
        "sun_majority": sum(1 for v in votes if v >= need),
        "sun_any": sum(1 for v in votes if v > 0),
        "sun_per_judge": {j: flag_strs[j].count("1") for j in names},
    }

    merged: dict = {}
    for _, j, entry, _ in loaded:
        merged[f"{base}::{j}"] = entry
    merged[f"{base}::consensus"] = consensus

    out = args.out
    if out is None:
        track = base.rsplit("/", 1)[-1]
        out = args.passes[0].parent / f"heldout_{track}.json"
    out.write_text(json.dumps(merged, indent=2))
    print(f"consensus over {names}: unanimous={consensus['sun_unanimous']} "
          f"majority={consensus['sun_majority']} any={consensus['sun_any']} (n={n})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
