#!/usr/bin/env python
"""Validate our DFT eval method against KNOWN materials before we trust it.

The lesson from the calibration saga: every ruler we used (CHGNet, MACE, cheap-
anchored DFT) turned out unreliable *after* it gave us a number. Fix: test the
ruler on materials whose stability we ALREADY KNOW (from MP), and only trust it if
it classifies them correctly. The cheap-anchored method fails this (it called
CaTiO3/NaOsO4 — real stable materials — unstable); self-consistent should pass.

Stages:
  build  Pull a labeled validation set from MP: for each chemical system, a known
         STABLE entry (e_above_hull=0) and a known ABOVE-HULL entry (e_hull>0.1),
         spanning the correction-risk chemistries (oxides/halides/fluorides) that
         broke the cheap method, plus easy metals/intermetallics. Writes CIFs +
         a manifest carrying each material's KNOWN MP e_above_hull as the label,
         in the dft_calibrate format so the same DFT stages run on it.
  score  After running `dft_calibrate.py dft <dir>` and/or `selfconsistent`,
         compare our-method e_above_hull to the MP label: agreement table +
         confusion matrix at the 0.1 stable/unstable threshold, per method. A
         method that mislabels known materials is broken — fix it before trusting.

Usage:
  .venv/bin/python scripts/validate_eval_method.py build --out report-results/validation
  # then, on that dir — BOTH stages, in order (`selfconsistent` reuses the
  # candidates' own vc-relax runs written by the `dft` stage; running it alone
  # skips every material as "candidate DFT missing" — 2026-07-16 incident):
  .venv/bin/python scripts/dft_calibrate.py dft report-results/validation --jobs 10 --cores 8
  .venv/bin/python scripts/dft_calibrate.py selfconsistent report-results/validation --jobs 10 --cores 8
  .venv/bin/python scripts/validate_eval_method.py score report-results/validation
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matrl  # noqa: F401
from pymatgen.analysis.phase_diagram import PhaseDiagram

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Load .env into os.environ (MP_API_KEY etc.) — standalone scripts don't go
    through the verifiers env-builder that normally loads it. See dft_calibrate.py."""
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except FileNotFoundError:
        pass


_load_dotenv(ROOT / ".env")

# Chemical systems spanning the risk spectrum. Correction-risk (oxide/halide/
# fluoride) systems are where the cheap method failed; metals/intermetallics are
# easy controls. For each we grab one on-hull + one above-hull known entry.
SYSTEMS = [
    ["Ca", "Ti", "O"],   # perovskite CaTiO3 — the cheap method's headline failure
    ["Na", "Os", "O"],   # NaOsO4 — the other real material it wrongly rejected
    ["Rb", "Ag", "F"],   # fluoride — matches an honest-arm reject chemistry
    ["Cs", "Pb", "Br"],  # halide perovskite — matches relaxed-arm CsPbBr3
    ["Al", "O"],         # Al2O3 oxide
    ["Li", "F"],         # LiF fluoride
    ["Ca", "F"],         # CaF2 fluoride
    ["Fe", "O"],         # Fe oxides — +U, hard case
    ["Cu", "Au"],        # intermetallic — easy control
    ["Ga", "As"],        # semiconductor — easy control
    ["Ba", "Ti", "O"],   # BaTiO3 — another oxide perovskite
]
CORRECTION_SPECIES = {"O", "F", "Cl", "Br", "I", "S", "N", "H",
                      "V", "Cr", "Mn", "Fe", "Co", "Ni", "Mo", "W"}
FE_ELEMENTS = {"Ac", "U", "Ce", "Er", "Tm", "La", "Gd", "Pr", "Nd", "Sm", "Y"}


def stage_build(args) -> None:
    from matrl.evaluators.mp_client import fetch_entries_in_chemsys

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cands = []
    for sysels in SYSTEMS:
        ents = fetch_entries_in_chemsys(sysels)
        if not ents:
            print(f"!! no MP entries for {sysels}; skipping")
            continue
        pd = PhaseDiagram(ents)
        # rank all entries by MP e_above_hull
        scored = []
        for e in ents:
            try:
                eh = float(pd.get_e_above_hull(e, allow_negative=False))
            except Exception:
                continue
            # multi-element compounds only (skip pure elements)
            if len(e.composition.elements) < 2:
                continue
            scored.append((eh, e))
        if not scored:
            continue
        scored.sort(key=lambda x: x[0])
        picks = []
        # a known-STABLE one (lowest e_hull, should be ~0)
        picks.append(("stable", scored[0][0], scored[0][1]))
        # a known-ABOVE-HULL one in a useful, DFT-reachable range (0.1-0.6)
        above = [(eh, e) for eh, e in scored if 0.1 <= eh <= 0.6 and len(e.structure) <= 20]
        if above:
            picks.append(("unstable", above[len(above) // 2][0], above[len(above) // 2][1]))
        for label, eh, e in picks:
            s = e.structure
            els = sorted({str(x) for x in s.composition.elements})
            tag = f"val_{label}_{s.composition.reduced_formula}_{len(cands)}"
            s.to(filename=str(out / f"{tag}.cif"))
            meta = {
                "tag": tag, "formula": s.composition.reduced_formula,
                "elements": els, "n_sites": len(s),
                "label": label,                       # stable | unstable (ground truth)
                "mp_e_above_hull": eh,                # the KNOWN value we must reproduce
                "correction_risk": bool(set(els) & CORRECTION_SPECIES),
                "rare_earth": bool(set(els) & FE_ELEMENTS),
                # dft_calibrate reads chgnet_e_above_hull_relaxed / mace for its table; fill NaN.
                "chgnet_e_above_hull_relaxed": float("nan"),
                "mace_e_above_hull_relaxed": float("nan"),
            }
            (out / f"{tag}.json").write_text(json.dumps(meta, indent=2, default=str))
            cands.append(meta)
            print(f"  {tag:34} MP e_hull={eh:.3f}  label={label}  corr={meta['correction_risk']}")

    elements = sorted({e for c in cands for e in c["elements"]})
    (out / "_manifest.json").write_text(json.dumps(
        {"n_candidates": len(cands), "elements": elements, "candidates": cands},
        indent=2, default=str))
    ns = sum(c["label"] == "stable" for c in cands)
    print(f"\nvalidation set: {len(cands)} materials ({ns} stable / {len(cands)-ns} above-hull), "
          f"{len(elements)} elements -> {out}")
    print("next: run  dft_calibrate.py selfconsistent " + str(out) + "  then  validate_eval_method.py score " + str(out))


def stage_score(args) -> None:
    """Compare our-method e_above_hull (from the self-consistent run) to MP labels."""
    d = Path(args.dir)
    manifest = {c["tag"]: c for c in json.loads((d / "_manifest.json").read_text())["candidates"]}
    sc = ROOT / "runs" / "dft_calib" / "selfconsistent_summary.json"
    if not sc.exists():
        print("no selfconsistent_summary.json yet — run dft_calibrate.py selfconsistent first")
        return
    ours = {r["tag"]: r.get("dft_e_hull_selfconsistent") for r in json.loads(sc.read_text())}
    print(f"{'material':30} {'MP e_hull':>9} {'our DFT':>9} {'MP label':>9} {'our call':>9}  {'match':>5}")
    print("-" * 80)
    tp = tn = fp = fn = 0
    for tag, m in manifest.items():
        o = ours.get(tag)
        if o is None:
            print(f"{m['formula']:30} {m['mp_e_above_hull']:>9.3f} {'--':>9}  (not scored)")
            continue
        mp_stable = m["mp_e_above_hull"] <= 0.1
        our_stable = o <= 0.1
        match = "OK" if mp_stable == our_stable else "MISS"
        if mp_stable and our_stable: tp += 1
        elif not mp_stable and not our_stable: tn += 1
        elif not mp_stable and our_stable: fp += 1
        else: fn += 1
        flags = ("corr " if m["correction_risk"] else "") + ("RE" if m["rare_earth"] else "")
        print(f"{m['formula']:30} {m['mp_e_above_hull']:>9.3f} {o:>9.3f} "
              f"{'stable' if mp_stable else 'above':>9} {'stable' if our_stable else 'above':>9}  {match:>5}  {flags}")
    n = tp + tn + fp + fn
    print("-" * 80)
    if n:
        print(f"agreement: {tp+tn}/{n} = {100*(tp+tn)/n:.0f}%   "
              f"(TP={tp} TN={tn} FP={fp} FN={fn})")
        print(f"FN = known-stable material our method WRONGLY calls unstable "
              f"(the cheap method's failure mode — must be 0 for a trustworthy ruler)")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pb = sub.add_parser("build", help="pull labeled known-material validation set from MP")
    pb.add_argument("--out", default="report-results/validation")
    ps = sub.add_parser("score", help="compare our-method e_hull to MP labels")
    ps.add_argument("dir", help="the validation dir from build")
    args = ap.parse_args()
    if args.cmd == "build":
        stage_build(args)
    else:
        stage_score(args)


if __name__ == "__main__":
    main()
