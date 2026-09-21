#!/usr/bin/env python
"""Does diversity COST stability? Testable on saved rollouts, before any retrain.

    .venv/bin/python scripts/diversity_stability_tradeoff.py \
        rl-mt-uncond-2500:mt_uncond rl-mt-r9-200:mt_id 27b-rl-overall170:mt_id

THE QUESTION. r10 pays the policy to stop recycling structures across groups.
That helps only if the recycled structures are NOT systematically its most
stable ones. If they are, the reward pushes the policy off its known-good motifs
into diverse-but-unstable territory, unique count rises, raw stable count falls,
and SUN comes out flat -- which is exactly the pattern the 4B/27B pair already
shows (27B: less duplication, 38% vs 63%, but 39 raw stable vs the 4B's 66).

THE TEST. Cluster each track's submitted structures by (reduced_formula,
spacegroup) -- measured equivalent to StructureMatcher clustering on this data
(508 vs 508 clusters, 0 missed pairs of 11,233) -- then compare the hull energy
of structures the model REPEATED against those it produced once.

    repeats MORE stable than singletons  -> diversity costs stability; expect
                                            r10 to trade, not gain
    repeats NO more stable               -> repetition is mode collapse, not
                                            selection; diversity is ~free

Reports the median and the stable/metastable RATE per group, because the means
are dominated by a long unstable tail. CPU only, no MP calls, no GPU.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def load(run: str, track: str, judge: str):
    import pandas as pd
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    path = REPO / "results" / run / "structures" / f"{track}_relaxed_{judge}.csv"
    if not path.is_file():
        return None
    df = pd.read_csv(path)
    out = []
    for _, row in df.iterrows():
        try:
            s = Structure.from_dict(json.loads(row["structure"]))
            e = float(row["e_above_hull_ev_per_atom"])
        except Exception:
            continue
        if e != e:
            continue
        try:
            spg = int(SpacegroupAnalyzer(s, symprec=0.1).get_space_group_number())
            key = (s.composition.reduced_formula, spg)
        except Exception:
            continue
        out.append((key, e))
    return out


def summarize(label: str, rows) -> None:
    clusters: dict[tuple, list[float]] = defaultdict(list)
    for key, e in rows:
        clusters[key].append(e)
    sizes = {k: len(v) for k, v in clusters.items()}
    singles = [e for k, v in clusters.items() if sizes[k] == 1 for e in v]
    repeats = [e for k, v in clusters.items() if sizes[k] > 1 for e in v]
    # Per-CLUSTER view too: one vote per distinct structure, so a single
    # structure repeated 500 times cannot dominate the comparison.
    cl_single = [st.median(v) for k, v in clusters.items() if sizes[k] == 1]
    cl_repeat = [st.median(v) for k, v in clusters.items() if sizes[k] > 1]

    def rates(v):
        if not v:
            return (float("nan"),) * 3
        return (
            st.median(v),
            sum(1 for x in v if x <= 0.0) / len(v) * 100,
            sum(1 for x in v if x < 0.1) / len(v) * 100,
        )

    print(f"\n=== {label}")
    print(f"  {len(rows)} structures, {len(clusters)} distinct, "
          f"largest cluster {max(sizes.values()) if sizes else 0}")
    print(f"  {'':<22}{'n':>7}{'median E_hull':>15}{'stable%':>10}{'metastable%':>13}")
    for name, v in [("per-rollout singletons", singles), ("per-rollout repeats", repeats),
                    ("per-cluster singletons", cl_single), ("per-cluster repeats", cl_repeat)]:
        m, s, ms = rates(v)
        print(f"  {name:<22}{len(v):>7}{m:>15.3f}{s:>10.1f}{ms:>13.1f}")
    if singles and repeats:
        dm = st.median(repeats) - st.median(singles)
        verdict = ("repeats MORE stable -> diversity likely COSTS stability"
                   if dm < -0.02 else
                   "repeats LESS stable -> diversity is not the constraint"
                   if dm > 0.02 else
                   "no material difference -> repetition is mode collapse, diversity ~free")
        print(f"  median(repeats) - median(singletons) = {dm:+.3f} eV/atom")
        print(f"  => {verdict}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="run:track pairs")
    ap.add_argument("--judge", default="orb-mpa")
    args = ap.parse_args()
    for t in args.targets:
        run, _, track = t.partition(":")
        rows = load(run, track, args.judge)
        if not rows:
            print(f"\n=== {t}: no data")
            continue
        summarize(f"{run} / {track} / {args.judge}", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
