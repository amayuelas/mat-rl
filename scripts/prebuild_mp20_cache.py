#!/usr/bin/env python
"""Pre-build the MP-20 prompt caches the r4 RL configs need.

Why this exists: build_mp20_dataset parses ~27k MP-20 rows through pymatgen on
first use (~30 min) and only then writes the parquet cache. Without this, that
cost is paid *inside* the RL job — on an allocation billed per GPU-hour, with
every reserved GPU idle while one CPU parses crystal structures. The build is
pure CPU and touches no GPU and no MP API, so it belongs on a login node.

The cache key covers (dataset id, split, seed, formula_frac,
unconditional_frac, multiturn, max_evaluations, max_turns), so the single-turn
and multi-turn lineages need SEPARATE entries and the arguments here must match
the env args in configs/rl/delta/*.toml exactly. They are asserted against the
configs below rather than duplicated by hand.

    python scripts/prebuild_mp20_cache.py           # both lineages
    python scripts/prebuild_mp20_cache.py --st      # one lineage

Only the TRAIN split is cached. The eval split is built with max_rows set
(max_eval_rows=500), and build_mp20_dataset deliberately refuses to cache a
truncated build — but 500 rows costs seconds, not minutes.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
import tomllib
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CONFIGS = REPO / "configs" / "rl" / "delta"


def env_args(config_name: str) -> dict:
    """The legacy env args the given RL config passes to load_environment."""
    with open(CONFIGS / f"{config_name}.toml", "rb") as f:
        cfg = tomllib.load(f)
    return cfg["orchestrator"]["train"]["source"][0]["legacy"]["args"]


def build(name: str, multiturn: bool) -> None:
    from matrl.data.targets import build_mp20_dataset

    args = env_args(name)
    # load_environment's defaults for anything the config leaves unset; the
    # multi-turn env additionally forwards max_evaluations / max_turns.
    kwargs = dict(
        split="train",
        formula_frac=args.get("formula_frac", 0.2),
        unconditional_frac=args.get("unconditional_frac", 0.0),
        max_rows=None,
    )
    if multiturn:
        kwargs.update(
            multiturn=True,
            max_evaluations=args["max_evaluations"],
            max_turns=args["max_turns"],
        )
    print(f"== building {name}: {kwargs}", flush=True)
    t0 = time.time()
    ds = build_mp20_dataset(**kwargs)
    print(f"== {name}: {len(ds)} rows in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--st", action="store_true", help="single-turn cache only")
    p.add_argument("--mt", action="store_true", help="multi-turn cache only")
    a = p.parse_args()
    do_st = a.st or not a.mt
    do_mt = a.mt or not a.st

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if do_st:
        build("qwen35_st_r4", multiturn=False)
    if do_mt:
        build("qwen35_mt_r4", multiturn=True)

    from matrl.data.targets import DEFAULT_CACHE_DIR

    print(f"== cache dir: {DEFAULT_CACHE_DIR}")
    for f in sorted(Path(DEFAULT_CACHE_DIR).glob("*.parquet")):
        print(f"   {f.name}  {f.stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
