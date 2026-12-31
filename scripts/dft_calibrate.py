#!/usr/bin/env python
"""Cheap MP-reference DFT calibration of MLIP-judged discoveries.

Answers "is the MLIP judge tracking DFT, or is the agent reward-hacking?" without
the cost of a fully self-consistent hull (qe_validate.py). Two stages:

  extract  Reconstruct an eval run, MLIP-relax + score every rollout, and dump
           the S.U.N.-flagged candidates (relaxed geometry + CHGNet & MACE
           e_above_hull) to CIFs + meta. These are what the agent CLAIMS are
           discoveries.

  dft      For each candidate: QE vc-relax it, and QE vc-relax the MP elemental
           reference of each element it contains (computed ONCE, cached/reused).
           Compute the candidate's QE *formation energy* (vs those elemental
           refs), then place it on the MP convex hull by swapping the QE
           elemental refs for MP's published ones -- "formation-energy
           anchoring". Report DFT e_above_hull beside the MLIP judges' values.

Why this is the CHEAP version: only the candidate + the shared elemental refs are
computed in DFT; every competing COMPOUND reuses MP's published energy via the MP
hull. The price is an approximation -- it assumes formation energies are ~portable
across DFT settings (good to ~tens of meV/atom). Fine for calibration / hacking
detection; NOT publication-grade hull distances (use qe_validate.py for those).
Candidates containing MP-corrected species (O, halides, +U transition metals)
carry larger anchoring error and are flagged `correction_risk=True`.

Usage:
  # stage 1 (cheap, GPU): extract claimed discoveries from the relaxed-arm eval
  CHGNET_DEVICE=cuda MACE_DEVICE=cuda CUDA_VISIBLE_DEVICES=0 \
    .venv/bin/python scripts/dft_calibrate.py extract \
      mt:runs/ab3-eval-relaxed/mt_id --limit 25 --out report-results/calib

  # stage 2: DFT. --dry-run writes pw.in inputs + a cost report, runs NO pw.x.
  .venv/bin/python scripts/dft_calibrate.py dft report-results/calib --dry-run
  .venv/bin/python scripts/dft_calibrate.py dft report-results/calib --nproc 24
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import math
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import matrl  # noqa: F401
from pymatgen.core import Composition, Structure
from pymatgen.entries.computed_entries import ComputedStructureEntry

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from .env into os.environ (without overriding what's
    already set). Needed because these standalone scripts don't go through the
    verifiers env-builder that normally loads MP_API_KEY — without it, MP hull
    fetches silently return empty and the run hangs. Dependency-free (python-dotenv
    isn't installed in the eval venv)."""
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


_load_dotenv(ROOT / ".env")

# QE / pseudopotential infrastructure (set these for your installation).
PSEUDO_DIR = Path(os.environ.get("SSSP_DIR", ROOT / "pseudos" / "sssp"))
QE = Path(os.environ.get("QE_BIN", ROOT / "qe-env" / "bin"))
MAGNETIC = {"Ni": 0.5, "Ce": 0.5, "Fe": 0.5, "Co": 0.5, "Mn": 0.5, "Cr": 0.5}
# f-electron lanthanides/actinides + more 3d/5f metals: treat as spin-polarized
# for convergence (they dominate the RL model's output and fail non-magnetic).
MAGNETIC = {**MAGNETIC, **{e: 0.3 for e in
    ["Pr", "Nd", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
     "U", "Pa", "Np", "V", "Ti", "Sc", "Ru", "Rh", "Os", "Ir"]}}
# Species whose MP hull energies carry MP2020 corrections that raw PBE lacks,
# so formation-energy anchoring is noisier for compounds containing them.
CORRECTION_SPECIES = {"O", "F", "Cl", "Br", "I", "S", "N", "H",
                      "V", "Cr", "Mn", "Fe", "Co", "Ni", "Mo", "W"}


# --------------------------------------------------------------------------- #
# Stage 1: extract MLIP-claimed S.U.N. discoveries
# --------------------------------------------------------------------------- #
async def stage_extract(args) -> None:
    from matrl.evaluators.chgnet_wrapper import build_chgnet  # noqa: F401
    from matrl.evaluators.mp_convex_hull import global_hull_cache
    from matrl.evaluators.reference_db import build_ref_db
    from matrl.metrics.sun import (
        STABLE_THRESHOLD_METASTABLE,
        StructureRecord,
        compute_sun_metrics,
    )
    from chgnet.model import StructOptimizer
    from sun_from_eval import (
        mace_relax_and_score_all,
        reconstruct_mt,
        reconstruct_st,
        relax_and_score_all,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    hull = global_hull_cache()
    ref_db = build_ref_db()
    relaxer = StructOptimizer()

    kind, run_dir = args.spec.split(":", 1)
    path = sorted(glob.glob(f"{run_dir}/evals/*/*/results.jsonl"))[-1]
    rows = [json.loads(l) for l in open(path)]
    recon = reconstruct_st if kind == "st" else reconstruct_mt
    structs = [recon(r.get("completion") or []) for r in rows]
    print(f"reconstructed {sum(s is not None for s in structs)}/{len(structs)} structures")

    # CHGNet relax+score is the S.U.N. flag (the reward-MLIP judge). MACE relax is
    # only an informational reference column and is SLOW (60s/structure timeouts),
    # so it's opt-in via --mace; default skips it. DFT is the real calibration judge.
    relaxed, e_chg = relax_and_score_all(structs, hull, relaxer)
    if args.mace:
        from matrl.evaluators.mace_wrapper import build_mace
        _, e_mace = mace_relax_and_score_all(structs, hull, build_mace()._calc)
    else:
        e_mace = [float("nan")] * len(structs)

    # Novelty needs the training/reference structures for each chemsys present.
    train, seen = [], set()
    for s in relaxed:
        if s is None:
            continue
        key = tuple(sorted({str(el) for el in s.composition.elements}))
        if key in seen:
            continue
        seen.add(key)
        train.extend(r[1] for r in ref_db._fetch_chemsys(key))

    records = [
        StructureRecord(structure=s, e_above_hull=e) if s is not None else None
        for s, e in zip(relaxed, e_chg)
    ]
    valid = [(i, r) for i, r in enumerate(records) if r is not None]
    m = compute_sun_metrics(
        [r for _, r in valid], train_structures=train,
        e_above_hull_threshold=STABLE_THRESHOLD_METASTABLE,
    )

    found = []
    for (i, _), flags in zip(valid, m.per_structure):
        if not (flags.get("stable") and flags.get("unique") and flags.get("novel")):
            continue
        s = relaxed[i]
        els = sorted({str(el) for el in s.composition.elements})
        tag = f"relaxed_roll{i}_{s.composition.reduced_formula}"
        s.to(filename=str(out / f"{tag}.cif"))
        meta = {
            "tag": tag,
            "source_run": run_dir,
            "rollout_index": i,
            "formula": s.composition.reduced_formula,
            "elements": els,
            "n_sites": len(s),
            "chgnet_e_above_hull_relaxed": e_chg[i],
            "mace_e_above_hull_relaxed": e_mace[i],
            "correction_risk": bool(set(els) & CORRECTION_SPECIES),
        }
        (out / f"{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
        found.append(meta)
        if args.limit and len(found) >= args.limit:
            break

    elements = sorted({e for m_ in found for e in m_["elements"]})
    (out / "_manifest.json").write_text(json.dumps(
        {"n_candidates": len(found), "elements": elements, "candidates": found},
        indent=2, default=str))
    print(f"\nextracted {len(found)} MLIP-claimed S.U.N. candidates -> {out}")
    print(f"unique elements (=> elemental DFT refs needed): {len(elements)}  {elements}")


# --------------------------------------------------------------------------- #
# QE helpers (proven in qe_validate.py)
# --------------------------------------------------------------------------- #
def kgrid(s: Structure) -> tuple[int, int, int]:
    grid = []
    for i in range(3):
        b = s.lattice.reciprocal_lattice.abc[i]
        grid.append(max(1, int(round(b / (2 * math.pi * 0.04)))))
    return tuple(grid)


def write_pw_input(name: str, s: Structure, workdir: Path, calc: str = "vc-relax",
                   robust: bool = False) -> Path:
    from pymatgen.io.pwscf import PWInput
    els = sorted({str(e) for e in s.composition.elements})
    # SSSP metadata, next to the pseudopotential directory: <SSSP_DIR>.json
    SSSP = json.loads(PSEUDO_DIR.with_suffix(".json").read_text())
    ecutwfc = max(SSSP[e]["cutoff_wfc"] for e in els)
    ecutrho = max(SSSP[e]["cutoff_rho"] for e in els)
    pseudo = {e: SSSP[e]["filename"] for e in els}
    control = {"calculation": calc, "prefix": name, "outdir": "./tmp",
               "pseudo_dir": str(PSEUDO_DIR), "forc_conv_thr": 1e-3,
               "etot_conv_thr": 1e-5, "disk_io": "none"}
    # robust: broader smearing + conservative local-TF mixing + more steps for
    # hard magnetic/f-electron cells that oscillate under the default settings.
    degauss = 0.02 if robust else 0.01
    system = {"ecutwfc": ecutwfc, "ecutrho": ecutrho, "occupations": "smearing",
              "smearing": "marzari-vanderbilt", "degauss": degauss}
    mag_els = [e for e in els if e in MAGNETIC]
    if mag_els:
        system["nspin"] = 2
        for e in mag_els:
            system[f"starting_magnetization({els.index(e) + 1})"] = MAGNETIC[e]
    if robust:
        electrons = {"conv_thr": 1e-7, "mixing_beta": 0.2,
                     "mixing_mode": "local-TF", "electron_maxstep": 400,
                     "diagonalization": "david", "diago_david_ndim": 4}
    else:
        electrons = {"conv_thr": 1e-8, "mixing_beta": 0.3, "electron_maxstep": 200}
    pw = PWInput(s, pseudo=pseudo, control=control, system=system,
                 electrons=electrons, ions={}, cell={}, kpoints_grid=kgrid(s))
    workdir.mkdir(parents=True, exist_ok=True)
    pw.write_file(str(workdir / "pw.in"))
    return workdir / "pw.in"


def _converged(out: Path) -> bool:
    return out.exists() and "JOB DONE" in out.read_text()[-2000:]


def run_qe(name: str, s: Structure, workdir: Path, nproc: int,
           calc: str = "vc-relax") -> dict:
    out = workdir / "pw.out"
    env = {**os.environ, "OMP_NUM_THREADS": "1"}

    def _run(robust: bool):
        write_pw_input(name, s, workdir, calc=calc, robust=robust)
        tag = " [robust]" if robust else ""
        print(f"  running {name}{tag} ({len(s)} sites, k {kgrid(s)})...", flush=True)
        with open(out, "w") as f:
            subprocess.run([str(QE / "mpirun"), "--bind-to", "none", "-np", str(nproc),
                            str(QE / "pw.x"), "-in", "pw.in"], cwd=workdir, stdout=f,
                           stderr=subprocess.STDOUT, timeout=4 * 3600, env=env)

    if _converged(out):
        print(f"  skip {name} (already done)")
    elif out.exists():
        # a prior pw.out that never reached JOB DONE = already failed default
        # settings — skip straight to robust (don't re-burn time on default).
        print(f"  {name}: prior run failed — going straight to robust", flush=True)
        _run(robust=True)
    else:
        _run(robust=False)
        if not _converged(out):
            # auto-retry hard magnetic/f-electron cells with robust settings
            print(f"  {name}: default convergence failed — retrying robust", flush=True)
            _run(robust=True)
    text = out.read_text()
    if "JOB DONE" not in text:
        return {"ok": False, "tail": text[-400:]}
    e_ry = float(re.findall(r"!\s+total energy\s+=\s+(-?[\d.]+)\s+Ry", text)[-1])
    nat = int(re.search(r"number of atoms/cell\s+=\s+(\d+)", text).group(1))
    return {"ok": True, "energy_ev_per_atom": e_ry * 13.605693 / nat, "n_atoms": nat}


def read_qe_energy(workdir: Path) -> float | None:
    """eV/atom from a finished pw.out, or None if not done."""
    out = workdir / "pw.out"
    if not out.exists():
        return None
    text = out.read_text()
    if "JOB DONE" not in text:
        return None
    # Never raise: a completed-but-malformed pw.out (missing final energy line,
    # truncated) returns None like a missing/incomplete run. Callers already
    # treat None as "this ref/candidate failed -> skip". Raising here crashed
    # the whole batch in the prep phase (before per-candidate isolation).
    try:
        energies = re.findall(r"!\s+total energy\s+=\s+(-?[\d.]+)\s+Ry", text)
        nat_m = re.search(r"number of atoms/cell\s+=\s+(\d+)", text)
        if not energies or nat_m is None:
            return None
        return float(energies[-1]) * 13.605693 / int(nat_m.group(1))
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Stage 2: DFT + formation-energy anchoring onto the MP hull
# --------------------------------------------------------------------------- #
def mp_element_ref(element: str):
    """MP elemental ground-state entry (lowest energy/atom) for `element`."""
    from matrl.evaluators.mp_client import fetch_entries_in_chemsys
    ents = [e for e in fetch_entries_in_chemsys([element])
            if set(e.composition.elements) == {Composition(element).elements[0]}]
    if not ents:
        return None
    return min(ents, key=lambda e: e.energy_per_atom)


FE_ELEMENTS = {"Ac", "U", "Ce", "Er", "Tm"}  # f-electron: slow + DFT-unreliable


def stage_dft(args) -> None:
    from matrl.evaluators.mp_convex_hull import global_hull_cache
    hull = global_hull_cache()
    cdir = Path(args.candidates)
    manifest = json.loads((cdir / "_manifest.json").read_text())
    cands = manifest["candidates"]
    if args.skip_felectron:
        dropped = [c["formula"] for c in cands if set(c["elements"]) & FE_ELEMENTS]
        cands = [c for c in cands if not (set(c["elements"]) & FE_ELEMENTS)]
        print(f"--skip-felectron: dropped {len(dropped)} f-electron candidates: {dropped}")
    if args.limit:
        cands = cands[: args.limit]
    elements = sorted({e for c in cands for e in c["elements"]})
    runs = ROOT / "runs" / "dft_calib"

    # Elemental references: MP structure + MP energy/atom; DFT each once (cached).
    el_struct, mu_mp = {}, {}
    for el in elements:
        ref = mp_element_ref(el)
        if ref is None:
            print(f"!! no MP elemental ref for {el}; candidates with it will be skipped")
            continue
        el_struct[el] = ref.structure
        mu_mp[el] = float(ref.energy_per_atom)  # MP-scale (corrected) energy/atom

    # All DFT runs are INDEPENDENT (the elemental-energy dependency only enters the
    # post-DFT anchoring math), so run elements + candidates in one parallel pool.
    cand_struct = {c["tag"]: Structure.from_file(cdir / f"{c['tag']}.cif") for c in cands}
    tasks = ([(f"el_{el}", el_struct[el], runs / "elements" / el) for el in el_struct]
             + [(c["tag"], cand_struct[c["tag"]], runs / "candidates" / c["tag"]) for c in cands])

    if args.dry_run:
        for name, s, wd in tasks:
            write_pw_input(name, s, wd)
        print(f"\n[dry-run] wrote pw.in for {len(el_struct)} elemental refs + {len(cands)} candidates")
        print(f"  DFT jobs to run: {len(el_struct)} elements + {len(cands)} candidates "
              f"= {len(tasks)} vc-relax calcs")
        print(f"  inputs under {runs}/  -- inspect, then re-run without --dry-run")
        return

    # Parallel pool: args.jobs concurrent mpiruns, args.cores ranks each.
    print(f"=== running {len(tasks)} DFT jobs: {args.jobs} concurrent x {args.cores} cores "
          f"(<= {args.jobs * args.cores} cores total) ===", flush=True)
    qe_out: dict[str, dict] = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_qe, name, s, wd, args.cores): name for name, s, wd in tasks}
        for fut in as_completed(futs):
            name = futs[fut]
            try:
                qe_out[name] = fut.result()
            except Exception as e:
                qe_out[name] = {"ok": False, "tail": repr(e)}
            ok = qe_out[name].get("ok")
            print(f"  [{len(qe_out)}/{len(tasks)}] {name}: {'OK' if ok else 'FAILED'}", flush=True)

    e_elem = {el: qe_out[f"el_{el}"]["energy_ev_per_atom"]
              for el in el_struct if qe_out.get(f"el_{el}", {}).get("ok")}
    failed_el = [el for el in el_struct if el not in e_elem]
    if failed_el:
        print(f"\n!! elemental refs failed: {failed_el} -- candidates needing them are skipped")

    # Anchoring + hull scoring (cheap Python, post-DFT).
    print(f"\n=== anchoring {len(cands)} candidates onto the MP hull ===")
    results = []
    n_skipped = 0
    for c in cands:
      tag = c["tag"]
      try:  # per-candidate isolation: one bad item must never kill the batch
        r = qe_out.get(tag)
        if not r or not r.get("ok"):
            print(f"  skip {tag}: DFT failed")
            n_skipped += 1
            continue
        if not set(c["elements"]) <= set(e_elem):
            print(f"  skip {tag}: missing elemental ref(s)")
            n_skipped += 1
            continue
        s = cand_struct[tag]
        comp = s.composition
        n = comp.num_atoms
        # QE formation energy/atom (vs QE elemental refs)
        e_form_qe = r["energy_ev_per_atom"] - sum(
            comp.get_atomic_fraction(el) * e_elem[str(el)] for el in comp.elements)
        # anchor: build MP-scale total energy that reproduces e_form_qe under the
        # MP elemental references, then read e_above_hull off the MP hull.
        anchored = e_form_qe * n + sum(comp[el] * mu_mp[str(el)] for el in comp.elements)
        pd = hull.phase_diagram(s)
        entry = ComputedStructureEntry(s, anchored)
        try:
            e_hull_dft = float(pd.get_e_above_hull(entry, allow_negative=False))
        except ValueError:
            # on-hull / ground-state composition (pymatgen "No valid
            # decomposition") — clamp the signed value to 0, same as the
            # selfconsistent stage.
            try:
                e_hull_dft = max(0.0, float(pd.get_e_above_hull(entry, allow_negative=True)))
            except ValueError:
                print(f"  {tag}: hull placement failed — skipping anchored value", flush=True)
                e_hull_dft = None
        rec = {
            "tag": tag, "formula": c["formula"],
            "chgnet_e_hull": c["chgnet_e_above_hull_relaxed"],
            "mace_e_hull": c["mace_e_above_hull_relaxed"],
            "dft_e_hull": e_hull_dft,
            "dft_formation_e_per_atom": e_form_qe,
            "correction_risk": c["correction_risk"],
        }
        results.append(rec)

        def _f(v):  # tolerate None (MACE column absent when extracted w/o --mace)
            return f"{v:.3f}" if isinstance(v, (int, float)) and v == v else "  n/a"
        print(f"  {tag:32} CHGNet {_f(rec['chgnet_e_hull'])}  "
              f"MACE {_f(rec['mace_e_hull'])}  DFT {_f(e_hull_dft)}"
              f"{'  (corr-risk)' if c['correction_risk'] else ''}")
      except Exception as e:
        print(f"  {tag}: SKIPPED ({type(e).__name__}: {e})", flush=True)
        n_skipped += 1
    if n_skipped:
        print(f"  ({n_skipped}/{len(cands)} candidates skipped)")

    runs.mkdir(parents=True, exist_ok=True)
    (runs / "calibration_summary.json").write_text(json.dumps(results, indent=2, default=str))
    if results:
        stable = [r for r in results if r["dft_e_hull"] <= 0.1]
        print(f"\n=== CALIBRATION SUMMARY (n={len(results)}) ===")
        print(f"DFT-confirmed near-hull (<=0.1 eV/atom): {len(stable)}/{len(results)} "
              f"= {100*len(stable)/len(results):.0f}% of MLIP-claimed S.U.N.")
        print(f"full table -> {runs/'calibration_summary.json'}")


# --------------------------------------------------------------------------- #
# Stage 3: self-consistent hull (no MP-reference shortcut) for select candidates
# --------------------------------------------------------------------------- #
def stage_selfconsistent(args) -> None:
    """Recompute each candidate's competing hull phases in QE too, build a pure-QE
    PhaseDiagram, and read e_above_hull off it -- no MP energies, no anchoring.
    Disambiguates 'real hacking' from 'cheap-anchoring artifact' for the rejects.
    Reuses candidate + elemental DFT already in runs/dft_calib/."""
    from matrl.evaluators.mp_convex_hull import global_hull_cache
    from pymatgen.analysis.phase_diagram import PhaseDiagram
    hull = global_hull_cache()
    cdir = Path(args.candidates)
    runs = ROOT / "runs" / "dft_calib"
    manifest = {c["tag"]: c for c in json.loads((cdir / "_manifest.json").read_text())["candidates"]}
    tags = args.tags or [t for t in manifest]

    # For each candidate: its structure, decomposition competitor structures, elements.
    comp_struct, el_struct, info = {}, {}, {}
    good_tags = []
    for tag in tags:
      try:  # per-tag prep isolation: a bad candidate drops out, never crashes setup
        s = Structure.from_file(cdir / f"{tag}.cif")
        pd = hull.phase_diagram(s)
        comps = []
        try:
            decomp = pd.get_decomposition(s.composition)
        except ValueError as e:
            # pymatgen edge case for on-hull compositions (seen: CaF2, Cu3Au:
            # "No valid decomposition found") — fall back to the hull's own
            # stable entries in this chemical system as the competitor set.
            print(f"  {tag}: get_decomposition failed ({e}); using stable "
                  f"entries of the chemsys as competitors", flush=True)
            decomp = {e_: 1.0 for e_ in pd.stable_entries
                      if hasattr(e_, "structure")}
        for entry in decomp:
            f = entry.composition.reduced_formula
            comp_struct[f] = entry.structure
            comps.append(f)
        els = [str(e) for e in s.composition.elements]
        for el in els:
            if el not in el_struct:
                ref = mp_element_ref(el)
                if ref is not None:
                    el_struct[el] = ref.structure
        info[tag] = (s, comps, els)
        good_tags.append(tag)
      except Exception as e:
        print(f"  {tag}: prep SKIPPED ({type(e).__name__}: {e})", flush=True)
    tags = good_tags

    # DFT the competitor phases (candidates + elements already computed & cached).
    tasks = [(f"comp_{f}", st, runs / "competitors" / f) for f, st in comp_struct.items()]
    # ensure any missing elements get computed too
    for el, st in el_struct.items():
        if read_qe_energy(runs / "elements" / el) is None:
            tasks.append((f"el_{el}", st, runs / "elements" / el))
    print(f"=== self-consistent: {len(tasks)} competitor/element DFT jobs "
          f"({args.jobs}x{args.cores}) ===", flush=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as ex:
        futs = {ex.submit(run_qe, n, s, wd, args.cores): n for n, s, wd in tasks}
        for fut in as_completed(futs):
            n = futs[fut]
            try:
                ok = fut.result().get("ok")
            except Exception:
                ok = False
            print(f"  {n}: {'OK' if ok else 'FAILED'}", flush=True)

    # Build a pure-QE PhaseDiagram per candidate and read e_above_hull.
    print("\n=== self-consistent e_above_hull (pure QE, no anchoring) ===")
    out = []
    n_skipped = 0
    for tag in tags:
      try:  # per-candidate isolation: one bad item must never kill the batch
        s, comps, els = info[tag]
        e_cand = read_qe_energy(runs / "candidates" / tag)
        if e_cand is None:
            print(f"  {tag}: candidate DFT missing/failed -- skip")
            n_skipped += 1
            continue
        ref_entries, ok = [], True
        for f in comps:
            e = read_qe_energy(runs / "competitors" / f)
            if e is None:
                print(f"  {tag}: competitor {f} DFT failed -- skip")
                ok = False
                break
            ref_entries.append(ComputedStructureEntry(comp_struct[f], e * len(comp_struct[f])))
        if not ok:
            continue
        for el in els:
            e = read_qe_energy(runs / "elements" / el)
            if e is not None and el in el_struct:
                ref_entries.append(ComputedStructureEntry(el_struct[el], e * len(el_struct[el])))
        pd_qe = PhaseDiagram(ref_entries)
        cand_entry = ComputedStructureEntry(s, e_cand * len(s))
        try:
            e_hull_sc = float(pd_qe.get_e_above_hull(cand_entry, allow_negative=False))
        except ValueError:
            # Candidate numerically below its own QE hull (it IS the ground
            # state, e.g. known-stable validation materials at ~-1e-8):
            # allow_negative raises here; compute signed and clamp to 0.
            e_hull_sc = max(0.0, float(
                pd_qe.get_e_above_hull(cand_entry, allow_negative=True)))
        m = manifest[tag]
        rec = {"tag": tag, "formula": m["formula"], "competitors": comps,
               "chgnet_e_hull": m["chgnet_e_above_hull_relaxed"],
               "dft_e_hull_anchored": None, "dft_e_hull_selfconsistent": e_hull_sc}
        out.append(rec)
        verdict = "near-hull" if e_hull_sc <= 0.1 else "ABOVE"
        _cg = m["chgnet_e_above_hull_relaxed"]
        _cgs = f"{_cg:.3f}" if isinstance(_cg, (int, float)) and _cg == _cg else "n/a"
        print(f"  {m['formula']:10} CHGNet {_cgs}  "
              f"DFT-selfconsistent {e_hull_sc:.3f}  [{verdict}]  vs {comps}")
      except Exception as e:
        print(f"  {tag}: SKIPPED ({type(e).__name__}: {e})", flush=True)
        n_skipped += 1
    if n_skipped:
        print(f"  ({n_skipped}/{len(tags)} candidates skipped)")
    # merge anchored values from the cheap run for the comparison table
    try:
        cheap = {r["tag"]: r["dft_e_hull"] for r in
                 json.loads((runs / "calibration_summary.json").read_text())}
        for r in out:
            r["dft_e_hull_anchored"] = cheap.get(r["tag"])
    except Exception:
        pass
    (runs / "selfconsistent_summary.json").write_text(json.dumps(out, indent=2, default=str))
    print(f"\nwrote {runs/'selfconsistent_summary.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pe = sub.add_parser("extract", help="dump MLIP-claimed S.U.N. candidates")
    pe.add_argument("spec", help="e.g. mt:runs/ab3-eval-relaxed/mt_id")
    pe.add_argument("--limit", type=int, default=25)
    pe.add_argument("--out", default="report-results/calib")
    pe.add_argument("--mace", action="store_true",
                    help="also compute the MACE relaxed e_hull column (slow, opt-in)")
    pd_ = sub.add_parser("dft", help="QE DFT + MP-reference anchoring")
    pd_.add_argument("candidates", help="dir from `extract` (with _manifest.json)")
    pd_.add_argument("--limit", type=int, default=0)
    pd_.add_argument("--jobs", type=int, default=6, help="concurrent QE jobs")
    pd_.add_argument("--cores", type=int, default=8, help="MPI ranks per QE job")
    pd_.add_argument("--skip-felectron", action="store_true",
                     help="drop f-electron candidates (Ac/U/Ce/Er/Tm): slow + DFT-unreliable")
    pd_.add_argument("--dry-run", action="store_true",
                     help="write pw.in inputs + cost report, run no pw.x")
    ps = sub.add_parser("selfconsistent", help="pure-QE hull for select candidates (no anchoring)")
    ps.add_argument("candidates", help="dir from `extract` (with _manifest.json)")
    ps.add_argument("--tags", nargs="*", default=None,
                    help="candidate tags to check (default: all in manifest)")
    ps.add_argument("--jobs", type=int, default=6)
    ps.add_argument("--cores", type=int, default=8)
    args = ap.parse_args()
    if args.cmd == "extract":
        asyncio.run(stage_extract(args))
    elif args.cmd == "selfconsistent":
        stage_selfconsistent(args)
    else:
        stage_dft(args)


if __name__ == "__main__":
    main()
