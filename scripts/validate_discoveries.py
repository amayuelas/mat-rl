#!/usr/bin/env python
"""Tier-1 validation of extracted discoveries: MLIP relaxation + re-scoring.

For each CIF in report-results/discoveries/: relax with CHGNet (FIRE), report
volume/position changes, recompute e_above_hull at the relaxed geometry, and
cross-check the relaxed energy with MACE. Offline analysis — the no-relaxation
rule applies to the RL reward loop only.
"""

from __future__ import annotations

import json
from pathlib import Path

import matrl  # noqa: F401
from pymatgen.core import Structure

OUT = Path(__file__).resolve().parent.parent / "report-results" / "discoveries"


def main():
    from chgnet.model import StructOptimizer
    from matrl.evaluators.mp_convex_hull import global_hull_cache
    from matrl.evaluators.mace_wrapper import build_mace
    import asyncio

    relaxer = StructOptimizer()
    hull = global_hull_cache()
    mace = build_mace()

    results = {}
    for cif in sorted(OUT.glob("*.cif")):
        s0 = Structure.from_file(cif)
        res = relaxer.relax(s0, fmax=0.05, steps=500)
        s1: Structure = res["final_structure"]
        e_relaxed = float(res["trajectory"].energies[-1])  # eV total
        e_hull_relaxed = hull.e_above_hull(s1, e_relaxed)
        vol_change = (s1.volume - s0.volume) / s0.volume
        # MACE single-point on the relaxed structure (formation-energy scale check)
        mace_res = asyncio.run(mace.score(s1))
        sg0 = s0.get_space_group_info()[1]
        try:
            sg1 = s1.get_space_group_info()[1]
        except Exception:
            sg1 = None
        results[cif.stem] = {
            "formula": s1.composition.reduced_formula,
            "spacegroup_initial": sg0,
            "spacegroup_relaxed": sg1,
            "volume_change_pct": round(100 * vol_change, 2),
            "chgnet_e_above_hull_relaxed_eV_atom": round(float(e_hull_relaxed), 4),
            "mace_formation_energy_relaxed": mace_res.get("formation_energy"),
            "converged": bool(res["trajectory"].forces[-1].max() <= 0.05 + 1e-6),
            "n_relax_steps": len(res["trajectory"].energies),
        }
        s1.to(filename=str(OUT / f"{cif.stem}_relaxed.cif"))
        print(cif.stem, "->", json.dumps(results[cif.stem], indent=2))

    (OUT / "tier1_validation.json").write_text(json.dumps(results, indent=2))
    print("\nwrote tier1_validation.json")


if __name__ == "__main__":
    main()
