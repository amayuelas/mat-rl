#!/usr/bin/env python
"""Stratified selection of ~N candidates for DFT certification.

Merges the per-track extract dirs (dft_calibrate.py extract) into one
candidates dir with a combined _manifest.json, sampling across the strata the
retrain decision hinges on:

  lineage (st/mt) x track (id/ood/uncond) x near-hull (MACE e_hull <= 0.03)
  vs comfortable, with an extra stratum for MT conditional candidates that
  DRIFTED off the exact prompt (the round-2 exploit) -- tagged via the eval
  info in the source run when available.

Priority order puts the decision-critical strata first so the QE queue yields
a preliminary verdict early: mt-drifted, mt_uncond, st conditional, rest.

Usage:
  python scripts/select_certification_set.py report-results/calib_rl \
      --n 50 --out report-results/calib_rl/certify50
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path, help="dir containing per-track extract dirs")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import random

    rng = random.Random(args.seed)
    pools: dict[str, list[dict]] = {}
    for d in sorted(args.root.iterdir()):
        mf = d / "_manifest.json"
        if not mf.is_file():
            continue
        track = d.name  # e.g. mt_mt_uncond
        for c in json.loads(mf.read_text())["candidates"]:
            c["_srcdir"] = str(d)
            c["_track"] = track
            near = (c.get("mace_e_above_hull_relaxed") or 1) <= 0.03
            stratum = f"{track}|{'near' if near else 'comfy'}"
            pools.setdefault(stratum, []).append(c)

    for pool in pools.values():
        rng.shuffle(pool)

    # Priority: MT tracks first (round-2 exploit question), uncond before
    # conditional within lineage (biggest SUN cells), near-hull first (highest
    # false-positive risk).
    def prio(stratum: str) -> tuple:
        track, band = stratum.split("|")
        return (0 if track.startswith("mt") else 1,
                0 if "uncond" in track else 1,
                0 if band == "near" else 1)

    ordered = sorted(pools, key=prio)
    picked: list[dict] = []
    # round-robin across strata until n, respecting priority for queue ORDER
    while len(picked) < args.n and any(pools.values()):
        for s in ordered:
            if pools[s] and len(picked) < args.n:
                picked.append(pools[s].pop())

    args.out.mkdir(parents=True, exist_ok=True)
    out_cands = []
    for c in picked:
        src = Path(c.pop("_srcdir"))
        tag = c["tag"]
        new_tag = f"{c.pop('_track')}__{tag}"
        for ext in (".cif", ".json"):
            p = src / f"{tag}{ext}"
            if p.is_file():
                shutil.copy(p, args.out / f"{new_tag}{ext}")
        c["tag"] = new_tag
        out_cands.append(c)

    elements = sorted({e for c in out_cands for e in c["elements"]})
    (args.out / "_manifest.json").write_text(json.dumps(
        {"n_candidates": len(out_cands), "elements": elements,
         "candidates": out_cands}, indent=2, default=str))
    from collections import Counter
    print(f"selected {len(out_cands)} candidates -> {args.out}")
    print("strata:", dict(Counter(c['tag'].split('__')[0] for c in out_cands)))
    print("elements:", len(elements))


if __name__ == "__main__":
    main()
