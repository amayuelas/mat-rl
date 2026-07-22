#!/usr/bin/env python
"""Read-only self-consistent scorer: reliable DFT precision over whatever has
already converged, WITHOUT running any QE.

The `selfconsistent` stage runs all competitor DFT then scores; when the batch
is dominated by hard f-electron cells that time out, waiting for 100% coverage
takes days. This computes the trustworthy pure-QE e_above_hull for every
candidate whose candidate + competitors + elements are ALL already converged in
runs/dft_calib/, skips the rest, and reports precision over that subset. Run it
anytime (even while `selfconsistent` is still grinding) for the current number.

Usage:
  python scripts/score_selfconsistent.py report-results/calib_rl/certify50
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "dc", str(Path(__file__).resolve().parent / "dft_calibrate.py"))
dc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dc)

from pymatgen.core import Structure  # noqa: E402
from pymatgen.entries.computed_entries import ComputedStructureEntry  # noqa: E402
from pymatgen.analysis.phase_diagram import PhaseDiagram  # noqa: E402
from matrl.evaluators.mp_convex_hull import global_hull_cache  # noqa: E402


def stratum(tag: str) -> str:
    lin = "MT" if tag.startswith("mt_") else "ST"
    trk = "uncond" if "uncond" in tag else ("ood" if "ood" in tag else "id")
    return f"{lin}_{trk}"


def main() -> None:
    cdir = Path(sys.argv[1])
    runs = dc.ROOT / "runs" / "dft_calib"
    hull = global_hull_cache()
    manifest = {c["tag"]: c for c in json.loads((cdir / "_manifest.json").read_text())["candidates"]}

    scored, skipped = [], []
    for tag, m in manifest.items():
        try:
            e_cand = dc.read_qe_energy(runs / "candidates" / tag)
            if e_cand is None:
                skipped.append((tag, "candidate not converged")); continue
            s = Structure.from_file(cdir / f"{tag}.cif")
            pd = hull.phase_diagram(s)
            try:
                decomp = pd.get_decomposition(s.composition)
            except ValueError:
                decomp = {e_: 1.0 for e_ in pd.stable_entries if hasattr(e_, "structure")}
            refs, ok = [], True
            for entry in decomp:
                f = entry.composition.reduced_formula
                e = dc.read_qe_energy(runs / "competitors" / f)
                if e is None:
                    skipped.append((tag, f"competitor {f} not converged")); ok = False; break
                refs.append(ComputedStructureEntry(entry.structure, e * len(entry.structure)))
            if not ok:
                continue
            for el in [str(x) for x in s.composition.elements]:
                e = dc.read_qe_energy(runs / "elements" / el)
                ref = dc.mp_element_ref(el)
                if e is not None and ref is not None:
                    refs.append(ComputedStructureEntry(ref.structure, e * len(ref.structure)))
            pdq = PhaseDiagram(refs)
            ce = ComputedStructureEntry(s, e_cand * len(s))
            try:
                eh = float(pdq.get_e_above_hull(ce, allow_negative=False))
            except ValueError:
                eh = max(0.0, float(pdq.get_e_above_hull(ce, allow_negative=True)))
            scored.append({"tag": tag, "formula": m["formula"],
                           "dft_e_hull_sc": eh, "stratum": stratum(tag)})
        except Exception as e:
            skipped.append((tag, f"{type(e).__name__}: {e}"))

    (runs / "selfconsistent_partial.json").write_text(json.dumps(
        {"scored": scored, "skipped": [{"tag": t, "reason": r} for t, r in skipped]},
        indent=2, default=str))

    near = [c for c in scored if c["dft_e_hull_sc"] <= 0.1]
    print(f"=== SELF-CONSISTENT (reliable) — {len(scored)}/{len(manifest)} scored, "
          f"{len(skipped)} skipped ===")
    if scored:
        print(f"DFT-confirmed near-hull (<=0.1): {len(near)}/{len(scored)} "
              f"= {100*len(near)/len(scored):.0f}%")
    st = defaultdict(lambda: [0, 0])
    for c in scored:
        st[c["stratum"]][1] += 1
        if c["dft_e_hull_sc"] <= 0.1:
            st[c["stratum"]][0] += 1
    print("\nby stratum (confirmed/scored):")
    for k in sorted(st):
        a, b = st[k]
        print(f"  {k}: {a}/{b}")
    print(f"\nfull table -> {runs/'selfconsistent_partial.json'}")


if __name__ == "__main__":
    main()
