#!/usr/bin/env python
"""Download WBM (Matbench Discovery) and write a single parquet for OOD eval.

Downloads the two parquet shards from the `nimashoghi/wbm` Hugging Face mirror,
keeps only the columns we need (`material_id`, `formula`, `initial_structure`,
`id`, `num_atoms`), concatenates them, and writes to
`data/wbm/wbm-initial-structures.parquet`.

After running, set `MATRL_WBM_PARQUET=data/wbm/wbm-initial-structures.parquet`
in your `.env` to enable the OOD eval path in `load_environment`.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO_ID = "nimashoghi/wbm"
SHARDS = ("data/train-00000-of-00002.parquet", "data/train-00001-of-00002.parquet")
COLUMNS = ["material_id", "formula", "initial_structure", "id", "num_atoms"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        default="data/wbm/wbm-initial-structures.parquet",
        help="Output parquet path (default: %(default)s).",
    )
    parser.add_argument(
        "--cache-dir",
        default="data/wbm/_shards",
        help="Where the raw HF shards are downloaded to (default: %(default)s).",
    )
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    paths: list[str] = []
    for shard in SHARDS:
        print(f"Downloading {shard} ...", flush=True)
        paths.append(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=shard,
                repo_type="dataset",
                local_dir=args.cache_dir,
            )
        )

    print("Concatenating shards ...", flush=True)
    df = pd.concat([pd.read_parquet(p, columns=COLUMNS) for p in paths], ignore_index=True)
    df.to_parquet(out, index=False)

    size_mb = out.stat().st_size / 1024 / 1024
    print(f"Wrote {out} ({len(df):,} rows, {size_mb:.1f} MB, {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
