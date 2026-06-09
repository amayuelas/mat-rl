#!/usr/bin/env python
"""Aggregate PLaID-aligned S.U.N. metrics from a vf-eval results.jsonl file.

Usage:
  python scripts/aggregate_sun_metrics.py runs/eval-foo/evals/.../results.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from matrl.metrics.sun import (
    STABLE_THRESHOLD_METASTABLE,
    STABLE_THRESHOLD_STRICT,
    StructureRecord,
    compute_sun_metrics,
)


def _load_results(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results_jsonl", type=Path)
    p.add_argument(
        "--threshold",
        type=float,
        default=STABLE_THRESHOLD_STRICT,
        help=f"e_above_hull stable threshold (default {STABLE_THRESHOLD_STRICT})",
    )
    args = p.parse_args()
    if not args.results_jsonl.is_file():
        print(f"File not found: {args.results_jsonl}", file=sys.stderr)
        sys.exit(1)

    raw = _load_results(args.results_jsonl)
    records: list[StructureRecord] = []
    for row in raw:
        state = row.get("state") or {}
        struct = state.get("structure")
        chg = state.get("chgnet") or {}
        e_hull = chg.get("e_above_hull")
        if struct is None:
            continue
        records.append(StructureRecord(structure=struct, e_above_hull=e_hull))

    if not records:
        print("No structures with state.structure found in results.")
        sys.exit(0)

    m = compute_sun_metrics(records, e_above_hull_threshold=args.threshold)
    print(json.dumps(
        {
            "n_total": m.n_total,
            "n_stable": m.n_stable,
            "n_unique": m.n_unique,
            "n_novel": m.n_novel,
            "n_sun": m.n_sun,
            "stable_rate": m.n_stable / m.n_total,
            "sun_rate": m.n_sun / m.n_total,
            "e_above_hull_threshold": args.threshold,
            "metastable_threshold_note": STABLE_THRESHOLD_METASTABLE,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
