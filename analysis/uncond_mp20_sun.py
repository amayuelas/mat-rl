"""Re-score an uncond run's S.U.N. the way PLaID++ Table 1 / LeMat do it.

Two differences from evals/judge.py (matrl/metrics/sun.py):
  - uniqueness keeps ONE representative per StructureMatcher equivalence class
    (matrl's _has_non_self_match drops every copy of a duplicated structure,
    so a motif generated 50 times counts 0 instead of 1);
  - novelty is checked against the MP-20 TRAIN split (PLaID++), with full-MP
    novelty kept alongside for reference.

Uses each judge's already-relaxed structures and E_hull (MP-2023 hull + MP2020),
so nothing is relaxed again.

    .venv/bin/python analysis/uncond_mp20_sun.py results/rl-mt-uncond-2500
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from pymatgen.analysis.structure_matcher import StructureMatcher
from pymatgen.core import Structure

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

JUDGES = ["esen", "orb-mpa", "equflashv2"]
MATCHER = StructureMatcher()


def load_mp20_train(formulas: set[str]) -> dict[str, list]:
    df = pd.read_csv(REPO / "data/mp20_canonical/train.csv")
    out: dict[str, list] = defaultdict(list)
    for cif in df["cif"]:
        s = Structure.from_str(cif, fmt="cif")
        f = s.composition.reduced_formula
        if f in formulas:
            out[f].append(s)
    return out


def load_full_mp(structs: list) -> dict[str, list]:
    from matrl.evaluators.reference_db import build_ref_db

    ref_db = build_ref_db()
    out: dict[str, list] = defaultdict(list)
    seen: set = set()
    for s in structs:
        key = tuple(sorted({str(el) for el in s.composition.elements}))
        if key in seen:
            continue
        seen.add(key)
        for r in ref_db._fetch_chemsys(key):
            out[r[1].composition.reduced_formula].append(r[1])
    return out


def classes(structs: list) -> list[list[int]]:
    """Equivalence classes (first occurrence = representative)."""
    by_f: dict[str, list[int]] = defaultdict(list)
    for i, s in enumerate(structs):
        by_f[s.composition.reduced_formula].append(i)
    groups: list[list[int]] = []
    for idx in by_f.values():
        reps: list[list[int]] = []
        for i in idx:
            for g in reps:
                try:
                    if MATCHER.fit(structs[g[0]], structs[i]):
                        g.append(i)
                        break
                except Exception:
                    pass
            else:
                reps.append([i])
        groups.extend(reps)
    return groups


def novel(s, ref: dict[str, list]) -> bool:
    for r in ref.get(s.composition.reduced_formula, []):
        try:
            if MATCHER.fit(s, r):
                return False
        except Exception:
            pass
    return True


def score(args):
    judge, structs, ehull, n_total, mp20, fullmp = args
    out = {"judge": judge, "n": n_total}
    for label, lo, hi in [("stable", None, 0.0), ("metastable_excl", 0.0, 0.1), ("le0.1", None, 0.1)]:
        idx = [i for i, e in enumerate(ehull)
               if e is not None and e == e and (lo is None or e > lo) and e <= hi]
        sub = [structs[i] for i in idx]
        groups = classes(sub)
        reps = [sub[g[0]] for g in groups]
        n_mp20 = sum(novel(s, mp20) for s in reps)
        n_full = sum(novel(s, fullmp) for s in reps)
        out[label] = {
            "count": len(idx),
            "unique_classes": len(groups),
            "sun_mp20": n_mp20,
            "sun_fullmp": n_full,
        }
    return out


def main() -> None:
    run = Path(sys.argv[1])
    per_judge = {}
    for j in JUDGES:
        df = pd.read_csv(run / f"structures/mt_uncond_relaxed_{j}.csv")
        n_total = int(json.load(open(run / "raw/mt_uncond.json"))["n"])
        ok = df[df["relax_ok"].astype(bool) & df["e_above_hull_ev_per_atom"].notna()]
        structs = [Structure.from_dict(json.loads(x)) for x in ok["structure"]]
        per_judge[j] = (structs, ok["e_above_hull_ev_per_atom"].astype(float).tolist(), n_total)

    formulas = {s.composition.reduced_formula for v in per_judge.values() for s in v[0]}
    mp20 = load_mp20_train(formulas)
    fullmp = load_full_mp([s for v in per_judge.values() for s in v[0]])

    jobs = [(j, s, e, n, mp20, fullmp) for j, (s, e, n) in per_judge.items()]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(score, jobs))

    out_dir = run / "analysis"
    out_dir.mkdir(exist_ok=True)
    (out_dir / "mp20_sun.json").write_text(json.dumps(results, indent=2))
    for r in results:
        n = r["n"]
        s, m, c = r["stable"], r["metastable_excl"], r["le0.1"]
        print(f"{r['judge']:10s} stable {s['count']/n:6.1%} | unique stable classes {s['unique_classes']:4d} | "
              f"SUN mp20 {s['sun_mp20']:4d} ({s['sun_mp20']/n:5.2%}) fullMP {s['sun_fullmp']:4d} ({s['sun_fullmp']/n:5.2%}) | "
              f"MSUN(0,0.1] mp20 {m['sun_mp20']/n:5.2%} fullMP {m['sun_fullmp']/n:5.2%} | "
              f"SUN<=0.1 mp20 {c['sun_mp20']/n:5.2%}")


if __name__ == "__main__":
    main()
