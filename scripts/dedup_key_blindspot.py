#!/usr/bin/env python
"""How much duplication does the training reward's key MISS?

    .venv/bin/python scripts/dedup_key_blindspot.py <run> --track mt_uncond --judge orb-mpa

THE QUESTION. Training penalises a repeat only when the coarse key
``(reduced_formula, spacegroup)`` repeats -- that is what ``RepetitionMemory``
stores and what the in-group ``dup`` test uses. The EVAL metric dedups with
``StructureMatcher``. Those are different equivalence relations, so there is a
blind spot: pairs the metric calls duplicates while the reward calls them
distinct. Every such pair is a structure the policy was paid full price for and
the benchmark then collapsed.

This measures that blind spot directly on saved eval structures, before any
retrain. The number bounds what re-keying the memory can buy:

    matcher_dupes      pairs StructureMatcher considers the same
    key_dupes          pairs the coarse key considers the same
    BLIND SPOT         matcher-dupe pairs the key MISSES  <- the prize
    (key-only pairs)   key-dupe pairs the matcher does NOT match; these are
                       over-penalised today -- real structures the reward
                       treated as repeats

Clustering, not just pairs: what the metric actually reports is the number of
distinct structures, so the honest summary is how many clusters each relation
produces. If the key yields far MORE clusters than the matcher, the reward is
blind to real duplication by exactly that margin.

CPU only, no MP calls, no GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def coarse_key(struct) -> tuple[str, int] | None:
    """The training reward's key: (reduced_formula, spacegroup).

    Mirrors ``matrl.rubrics.stability._group_keys`` -- symprec 0.1 is the
    project's convention for the in-group/tolerant reading.
    """
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer

    try:
        spg = SpacegroupAnalyzer(struct, symprec=0.1).get_space_group_number()
    except Exception:
        return None
    try:
        return (struct.composition.reduced_formula, int(spg))
    except Exception:
        return None


def union_find(n: int):
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    return find, union


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--track", default="mt_uncond")
    ap.add_argument("--judge", default="orb-mpa")
    ap.add_argument("--limit", type=int, default=0, help="cap structures (0 = all)")
    ap.add_argument("--stable-only", action="store_true",
                    help="restrict to metastable structures (E_hull < 0.1) — the ones SUN counts")
    args = ap.parse_args()

    import pandas as pd
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.core import Structure

    path = REPO / "results" / args.run / "structures" / f"{args.track}_relaxed_{args.judge}.csv"
    if not path.is_file():
        print(f"missing {path}", file=sys.stderr)
        return 1
    df = pd.read_csv(path)
    structs, idx = [], []
    for i, row in df.iterrows():
        try:
            s = Structure.from_dict(json.loads(row["structure"]))
        except Exception:
            continue
        if args.stable_only:
            try:
                if float(row["e_above_hull_ev_per_atom"]) >= 0.1:
                    continue
            except (TypeError, ValueError, KeyError):
                continue
        structs.append(s)
        idx.append(i)
        if args.limit and len(structs) >= args.limit:
            break
    n = len(structs)
    print(f"{args.run}/{args.track}/{args.judge}: {n} structures"
          f"{' (metastable only)' if args.stable_only else ''}")
    if n < 2:
        return 0

    keys = [coarse_key(s) for s in structs]
    m = StructureMatcher()

    # Matcher clustering. Only pairs sharing a reduced formula can match, so
    # bucket first -- otherwise this is O(n^2) matcher calls.
    find, union = union_find(n)
    by_formula: dict[str, list[int]] = {}
    for i, s in enumerate(structs):
        try:
            by_formula.setdefault(s.composition.reduced_formula, []).append(i)
        except Exception:
            pass
    matcher_pairs = 0
    for _f, group in by_formula.items():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                i, j = group[a], group[b]
                try:
                    if m.fit(structs[i], structs[j]):
                        matcher_pairs += 1
                        union(i, j)
                except Exception:
                    continue
    matcher_clusters = len({find(i) for i in range(n)})

    # Coarse-key clustering.
    key_groups: dict[tuple, list[int]] = {}
    for i, k in enumerate(keys):
        key_groups.setdefault(k if k is not None else ("<none>", i), []).append(i)
    key_clusters = len(key_groups)

    # Blind spot: matcher-duplicate pairs the key would NOT flag.
    blind = 0
    for _f, group in by_formula.items():
        for a in range(len(group)):
            for b in range(a + 1, len(group)):
                i, j = group[a], group[b]
                try:
                    if not m.fit(structs[i], structs[j]):
                        continue
                except Exception:
                    continue
                if keys[i] is None or keys[j] is None or keys[i] != keys[j]:
                    blind += 1

    print(f"  distinct by StructureMatcher (what the METRIC counts): {matcher_clusters}")
    print(f"  distinct by (formula, spacegroup) (what the REWARD counts): {key_clusters}")
    print(f"  matcher-duplicate pairs: {matcher_pairs}")
    print(f"  ...of which the coarse key MISSES (blind spot): {blind} "
          f"({blind / matcher_pairs * 100:.1f}% of duplicate pairs)" if matcher_pairs else "")
    extra = key_clusters - matcher_clusters
    print(f"\n  => the reward sees {extra:+d} more distinct structures than the metric "
          f"({key_clusters} vs {matcher_clusters}).")
    if extra > 0:
        print(f"     Those {extra} are duplicates the policy was paid for and the benchmark collapsed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
