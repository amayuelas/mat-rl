#!/usr/bin/env python
"""Extract the S.U.N.-flagged structures from eval runs to CIFs.

Re-runs the sun_from_eval reconstruction + scoring, keeps records flagged
stable & unique & novel, writes CIFs + metadata to report-results/discoveries/.
"""

from __future__ import annotations

import asyncio
import glob
import json
import sys
from pathlib import Path

import matrl  # noqa: F401
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.reference_db import build_ref_db
from matrl.metrics.sun import STABLE_THRESHOLD_METASTABLE, StructureRecord, compute_sun_metrics

sys.path.insert(0, str(Path(__file__).parent))
from sun_from_eval import reconstruct_mt, reconstruct_st, score_all  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "report-results" / "discoveries"
OUT.mkdir(parents=True, exist_ok=True)


async def main():
    chgnet = build_chgnet()
    ref_db = build_ref_db()
    found = []
    for spec in sys.argv[1:]:
        kind, run_dir = spec.split(":", 1)
        path = sorted(glob.glob(f"{run_dir}/evals/*/*/results.jsonl"))[-1]
        rows = [json.loads(l) for l in open(path)]
        recon = reconstruct_st if kind == "st" else reconstruct_mt
        structs = [recon(r.get("completion") or []) for r in rows]
        e_hulls = await score_all(structs, chgnet)
        train, seen = [], set()
        for s in structs:
            if s is None:
                continue
            key = tuple(sorted({str(el) for el in s.composition.elements}))
            if key in seen:
                continue
            seen.add(key)
            train.extend(r[1] for r in ref_db._fetch_chemsys(key))
        records = [StructureRecord(structure=s, e_above_hull=e) for s, e in zip(structs, e_hulls)]
        m = compute_sun_metrics(records, train_structures=train,
                                e_above_hull_threshold=STABLE_THRESHOLD_METASTABLE)
        for i, flags in enumerate(m.per_structure):
            if flags.get("stable") and flags.get("unique") and flags.get("novel"):
                s = structs[i]
                tag = f"{Path(run_dir).parent.name}_{Path(run_dir).name}_roll{i}"
                cif = OUT / f"{tag}.cif"
                s.to(filename=str(cif))
                meta = {
                    "source_run": run_dir,
                    "rollout_index": i,
                    "formula": s.composition.reduced_formula,
                    "spacegroup": s.get_space_group_info()[1],
                    "n_sites": len(s),
                    "chgnet_e_above_hull_unrelaxed": e_hulls[i],
                    "prompt_info": rows[i].get("info"),
                }
                (OUT / f"{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
                found.append(meta)
                print(json.dumps(meta, indent=2, default=str))
    print(f"\nextracted {len(found)} discoveries -> {OUT}")


if __name__ == "__main__":
    asyncio.run(main())
