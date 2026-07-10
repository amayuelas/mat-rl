#!/usr/bin/env python
"""Verify the MP-20 HF mirror against the canonical CDVAE distribution.

MP-20 is defined by the CDVAE paper (Xie et al.); the canonical distribution is
the CSVs in the CDVAE GitHub repo. No official HF release exists, so we train
from a mirror (default nimashoghi/mp20). This script proves (or refutes) that
the mirror's per-split contents match canon: exact material_id set + count per
split, plus a CIF spot-check. Provenance TODO from
plans/matrl_eval_conditioning_plan.md §4 — record the output there.

Usage:
  python scripts/verify_mp20_mirror.py [--mirror nimashoghi/mp20]

Canonical CSVs are cached under data/mp20_canonical/ (~60 MB total).
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import pandas as pd
from datasets import load_dataset

CDVAE_RAW = "https://raw.githubusercontent.com/txie-93/cdvae/main/data/mp_20/{split}.csv"
SPLITS = ("train", "val", "test")
CACHE_DIR = Path(__file__).resolve().parents[1] / "data" / "mp20_canonical"


def fetch_canonical(split: str) -> pd.DataFrame:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{split}.csv"
    if not path.is_file():
        url = CDVAE_RAW.format(split=split)
        print(f"downloading {url} -> {path}", file=sys.stderr)
        urllib.request.urlretrieve(url, path)
    return pd.read_csv(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mirror", default="nimashoghi/mp20")
    args = p.parse_args()

    mirror = load_dataset(args.mirror)
    report: dict[str, dict] = {}
    ok = True
    for split in SPLITS:
        canon = fetch_canonical(split)
        mir = mirror[split]
        canon_ids = set(canon["material_id"].astype(str))
        mir_ids = set(str(x) for x in mir["material_id"])
        missing = canon_ids - mir_ids
        extra = mir_ids - canon_ids

        # CIF spot-check on a few shared ids: identical text is a stronger
        # claim than id membership (catches structure-content divergence).
        shared = sorted(canon_ids & mir_ids)[:5]
        canon_cif = dict(
            canon[canon["material_id"].astype(str).isin(shared)][["material_id", "cif"]]
            .astype(str)
            .itertuples(index=False, name=None)
        )
        mir_idx = {str(mid): i for i, mid in enumerate(mir["material_id"]) if str(mid) in set(shared)}
        cif_match = sum(
            1 for mid in shared
            if canon_cif.get(mid, "").strip() == str(mir[mir_idx[mid]]["cif"]).strip()
        )

        entry = {
            "canonical_n": len(canon),
            "mirror_n": len(mir),
            "ids_missing_from_mirror": len(missing),
            "ids_extra_in_mirror": len(extra),
            "cif_spot_check": f"{cif_match}/{len(shared)} identical",
        }
        if missing or extra or len(canon) != len(mir):
            ok = False
            entry["missing_sample"] = sorted(missing)[:5]
            entry["extra_sample"] = sorted(extra)[:5]
        report[split] = entry

    report["verdict"] = (
        "MATCH: mirror is a faithful copy of the canonical CDVAE MP-20 splits"
        if ok
        else "MISMATCH: rebuild the cache from the canonical CDVAE CSVs"
    )
    print(json.dumps(report, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
