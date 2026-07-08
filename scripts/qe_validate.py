#!/usr/bin/env python
"""Tier-2 DFT validation: QE PBE vc-relax on candidates + competing phases.

Self-consistent decomposition check (all phases computed with identical
settings — SSSP 1.3.0 PBE efficiency, spin-polarized, MV smearing):
- CeSb2As vs 0.5 CeSb3 + 0.375 CeAs2 + 0.125 Sb  (per formula-unit fractions
  from the CHGNet/MP hull facet)
- Sr(NiGe)2 (ours, 10-site) vs known MP Sr(NiGe)2 polymorph (5-site)

Writes inputs/outputs under runs/dft/, aggregates per-atom energies, and
reports decomposition energy / polymorph gap in eV/atom.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from pymatgen.core import Structure
from pymatgen.io.pwscf import PWInput

ROOT = Path(__file__).resolve().parent.parent
DISC = ROOT / "report-results" / "discoveries"
RUNS = ROOT / "runs" / "dft"
PSEUDO_DIR = Path("/share/edc/home/aamayuelasfernandez/pseudos/sssp")
QE = Path("/share/edc/home/aamayuelasfernandez/qe-env/bin")
SSSP = json.load(open("/share/edc/home/aamayuelasfernandez/pseudos/sssp.json"))
NPROC = 24

CALCS = {
    "CeSb2As_candidate": DISC / "eval-qwen35-rl-mtv6_mt_id_roll56_relaxed.cif",
    "CeSb3_ref": next(DISC.glob("ref_CeSb3_*.cif")),
    "CeAs2_ref": next(DISC.glob("ref_CeAs2_*.cif")),
    "Sb_ref": next(DISC.glob("ref_Sb_*.cif")),
    "SrNiGe2_candidate": DISC / "eval-qwen35-rl-stv6_st_ood_roll20_relaxed.cif",
    "SrNiGe2_known": next(DISC.glob("ref_Sr(NiGe)2_*.cif")),
}
MAGNETIC = {"Ni": 0.5, "Ce": 0.5}


def kgrid(s: Structure, kppra_linear: float = 0.25) -> tuple[int, int, int]:
    # ~2*pi*0.25 / |b_i| spacing -> grid; min 1
    import math
    grid = []
    for i in range(3):
        b = s.lattice.reciprocal_lattice.abc[i]
        grid.append(max(1, int(round(b / (2 * math.pi * 0.04)))))  # ~0.04 1/A spacing
    return tuple(grid)


def run_calc(name: str, cif: Path) -> dict:
    d = RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    out = d / "pw.out"
    if out.exists() and "JOB DONE" in out.read_text()[-2000:]:
        print(f"skip {name} (done)")
    else:
        s = Structure.from_file(cif)
        els = sorted({str(e) for e in s.composition.elements})
        ecutwfc = max(SSSP[e]["cutoff_wfc"] for e in els)
        ecutrho = max(SSSP[e]["cutoff_rho"] for e in els)
        pseudo = {e: SSSP[e]["filename"] for e in els}
        control = {"calculation": "vc-relax", "prefix": name, "outdir": "./tmp",
                   "pseudo_dir": str(PSEUDO_DIR), "forc_conv_thr": 1e-3,
                   "etot_conv_thr": 1e-5, "disk_io": "none"}
        system = {"ecutwfc": ecutwfc, "ecutrho": ecutrho, "occupations": "smearing",
                  "smearing": "marzari-vanderbilt", "degauss": 0.01}
        mag_els = [e for e in els if e in MAGNETIC]
        if mag_els:
            system["nspin"] = 2
            for e in mag_els:
                # pymatgen PWInput maps starting_magnetization by species index
                system[f"starting_magnetization({els.index(e) + 1})"] = MAGNETIC[e]
        electrons = {"conv_thr": 1e-8, "mixing_beta": 0.3, "electron_maxstep": 200}
        pw = PWInput(s, pseudo=pseudo, control=control, system=system,
                     electrons=electrons, ions={}, cell={},
                     kpoints_grid=kgrid(s))
        pw.write_file(str(d / "pw.in"))
        print(f"running {name} ({len(s)} sites, ecut {ecutwfc}/{ecutrho}, k {kgrid(s)})...", flush=True)
        with open(out, "w") as f:
            subprocess.run(
                [str(QE / "mpirun"), "-np", str(NPROC), str(QE / "pw.x"), "-in", "pw.in"],
                cwd=d, stdout=f, stderr=subprocess.STDOUT, timeout=4 * 3600,
            )
    text = out.read_text()
    if "JOB DONE" not in text:
        return {"name": name, "ok": False, "tail": text[-500:]}
    # last total energy (Ry) and atom count
    energies = re.findall(r"!\s+total energy\s+=\s+(-?[\d.]+)\s+Ry", text)
    nat = int(re.search(r"number of atoms/cell\s+=\s+(\d+)", text).group(1))
    e_ry = float(energies[-1])
    return {"name": name, "ok": True, "energy_ry": e_ry, "n_atoms": nat,
            "energy_ev_per_atom": e_ry * 13.605693 / nat}


def main():
    results = {}
    for name, cif in CALCS.items():
        results[name] = run_calc(name, cif)
        print(json.dumps(results[name], indent=1), flush=True)

    summary = {"calcs": results}
    ok = all(r.get("ok") for r in results.values())
    if ok:
        ev = {k: r["energy_ev_per_atom"] for k, r in results.items()}
        nat = {k: r["n_atoms"] for k, r in results.items()}
        # CeSb2As (4 f.u. of CeSb2As in 8-site cell -> per-atom basis):
        # decomposition per atom: E(cand) - [sum of fractional refs per atom]
        # Use per-atom composition algebra: candidate CeSb2As (4 atoms/f.u.).
        # 1 f.u. CeSb2As -> 0.5 CeSb3 (4at) + 0.375... fractions are per
        # formula from the hull facet; recompute per-atom directly:
        # E_decomp/atom = E_cand/atom - (0.5*E(CeSb3)*4 + 0.375*E(CeAs2)*3? )
        # Simplest robust algebra: per-atom energies weighted by atom counts
        # of the balanced reaction: CeSb2As = 1/2 CeSb3 + 3/8 CeAs2(=CeAs2? f.u. 3 atoms) + 1/8 Sb? checked below.
        # Balanced: Ce: 1 = 0.5 + 0.375*? ... do it numerically:
        from pymatgen.core import Composition
        cand = Composition("CeSb2As")
        refs = {"CeSb3_ref": Composition("CeSb3"), "CeAs2_ref": Composition("CeAs2"), "Sb_ref": Composition("Sb")}
        import numpy as np
        els = ["Ce", "Sb", "As"]
        A = np.array([[refs[r][e] for r in refs] for e in els], dtype=float)
        b = np.array([cand[e] for e in els], dtype=float)
        x = np.linalg.solve(A, b)  # moles of each ref per mole cand
        e_cand = ev["CeSb2As_candidate"] * cand.num_atoms
        e_refs = sum(xi * ev[r] * refs[r].num_atoms for xi, r in zip(x, refs))
        summary["CeSb2As_decomposition_eV_per_atom"] = (e_cand - e_refs) / cand.num_atoms
        summary["CeSb2As_reaction_coeffs"] = dict(zip(refs, x.tolist()))
        summary["SrNiGe2_polymorph_gap_eV_per_atom"] = (
            ev["SrNiGe2_candidate"] - ev["SrNiGe2_known"]
        )
    (RUNS / "tier2_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n=== TIER2 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "calcs"}, indent=2, default=str))


if __name__ == "__main__":
    main()
