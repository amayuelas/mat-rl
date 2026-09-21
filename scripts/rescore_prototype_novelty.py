#!/usr/bin/env python
"""Re-score saved eval runs with PROTOTYPE (species-blind) novelty.

    .venv/bin/python scripts/rescore_prototype_novelty.py <run> [<run> ...] \
        [--tracks mt_id,mt_ood] [--judges orb-mpa] [--out results/prototype_novelty.json]

WHY: the headline S.U.N. counts a structure "novel" when no reference entry
shares its reduced formula AND matches structurally. A brand-new composition in
a stock prototype -- yet another ABO3 perovskite -- passes that test with full
credit. `novelty_reward` is saturated at 0.978-0.995 in every arm, i.e. it
carries no gradient, and this is the suspected reason.

`compute_sun_metrics(structural_novelty=True)` additionally runs
`fit_anonymous` against the reference set, which permutes species assignments:
a rocksalt decorated with different elements matches a known rocksalt. The
difference between SUN and prototype-novel SUN is the share of the headline
that is element-swapping on known motifs.

This re-scores from the SAVED relaxed structures -- no MLIP, no GPU, no
re-relaxation. Prototype matching is CPU-only and is applied solely to
structures already flagged novel (prototype-novel is a subset), so the cost is
tens-to-hundreds of candidates per judge, not the full track.

It reads `results/<run>/structures/<track>_relaxed_<judge>.csv` (structure JSON
+ e_above_hull) and writes a JSON summary. Nothing existing is modified.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def load_env() -> None:
    """MP_API_KEY lives in .env; the reference set cannot be built without it."""
    p = REPO / ".env"
    if not p.is_file():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def reference_cached(run: str, track: str, structs: list, build) -> list:
    """Build the novelty reference once and cache it.

    Building it costs ~1,281 live MP chemsys calls (~10 min) for the uncond
    track; the reference depends only on the set of chemical systems, which is
    invariant under relaxation, so it is shared by every judge of a track.
    """
    import pickle

    cache = REPO / "cache" / "novelty_reference" / f"{run}__{track}.pkl"
    if cache.is_file():
        try:
            train = pickle.loads(cache.read_bytes())
            print(f"      reference from cache ({cache.name})", flush=True)
            return train
        except Exception:
            pass
    train = build(structs)
    cache.parent.mkdir(parents=True, exist_ok=True)
    try:
        cache.write_bytes(pickle.dumps(train))
    except Exception as ex:
        print(f"      (reference cache write failed: {ex})", flush=True)
    return train


def read_relaxed(path: Path) -> tuple[list, list[float]]:
    import pandas as pd
    from pymatgen.core import Structure

    df = pd.read_csv(path)
    structs, hulls = [], []
    for _, row in df.iterrows():
        try:
            s = Structure.from_dict(json.loads(row["structure"]))
        except Exception:
            continue
        e = row.get("e_above_hull_ev_per_atom")
        try:
            e = float(e)
        except (TypeError, ValueError):
            continue
        if e != e:  # NaN
            continue
        structs.append(s)
        hulls.append(e)
    return structs, hulls


def _anon(struct) -> str | None:
    try:
        return struct.composition.anonymized_formula
    except Exception:
        return None


def bucket_by_anon(train: list) -> dict[str, list]:
    """Index references by anonymized formula.

    ``fit_anonymous`` permutes species assignments, so it can only return True
    when the anonymized formulas are EQUAL (A2B3 may match C2D3, never C2D5).
    Comparing a candidate against its own bucket is therefore exactly
    equivalent to scanning the whole reference set, at a fraction of the cost.

    This matters: the reference set for one track is ~74k entries and
    ``fit_anonymous`` measures 24 ms/pair, so a full scan is ~30 min per
    candidate. ``matrl.metrics.sun`` caps each candidate at 20 s
    (MATRL_PROTO_TIMEOUT_S) and counts a timeout as "matches", i.e. NOT a new
    prototype — so an unbucketed run silently reports ~0 new prototypes no
    matter what the structures actually are. That is a measurement artifact,
    not a result.
    """
    out: dict[str, list] = {}
    for ref in train:
        if ref is None:
            continue
        k = _anon(ref)
        if k:
            out.setdefault(k, []).append(ref)
    return out


def prototype_novel(struct, buckets: dict[str, list], matcher) -> bool:
    """True if no reference shares this structure's prototype (species-blind)."""
    k = _anon(struct)
    if not k:
        return False
    for ref in buckets.get(k, ()):
        try:
            if matcher.fit_anonymous(struct, ref):
                return False
        except Exception:
            continue
    return True


def score(run: str, track: str, judge: str, thresholds: dict[str, float]) -> dict | None:
    from evals.judge import novelty_reference
    from matrl.metrics.sun import StructureRecord, compute_sun_metrics

    path = REPO / "results" / run / "structures" / f"{track}_relaxed_{judge}.csv"
    if not path.is_file():
        return None
    structs, hulls = read_relaxed(path)
    if not structs:
        return None
    print(f"    {run}/{track}/{judge}: {len(structs)} structures — building reference…", flush=True)
    train = reference_cached(run, track, structs, novelty_reference)
    print(f"      reference entries: {len(train)}", flush=True)

    from pymatgen.analysis.structure_matcher import StructureMatcher

    buckets = bucket_by_anon(train)
    sizes = sorted((len(v) for v in buckets.values()), reverse=True)
    print(f"      anon-formula buckets: {len(buckets)} (largest {sizes[0] if sizes else 0})", flush=True)
    matcher = StructureMatcher()

    out: dict = {"n": len(structs), "n_reference": len(train), "n_buckets": len(buckets)}
    for label, thr in thresholds.items():
        # structural_novelty=False: we do the prototype test ourselves, bucketed.
        records = [StructureRecord(structure=s, e_above_hull=e) for s, e in zip(structs, hulls)]
        m = compute_sun_metrics(
            records, train_structures=train, e_above_hull_threshold=thr,
            structural_novelty=False,
        )
        sun_idx = [
            i for i, r in enumerate(m.per_structure)
            if r["stable"] and r["unique"] and r["novel"]
        ]
        t0 = time.time()
        proto = sum(1 for i in sun_idx if prototype_novel(structs[i], buckets, matcher))
        dt = time.time() - t0
        sun = len(sun_idx)
        out[label] = {
            "stable": m.n_stable, "SUN": sun, "SUN_prototype_novel": proto,
            "lost_to_prototype": sun - proto,
            "prototype_frac": (proto / sun) if sun else None,
            "seconds": round(dt, 1),
        }
        print(f"      {label:<10} SUN {sun:>4}  prototype-novel {proto:>4}  "
              f"({(proto / sun * 100 if sun else float('nan')):.0f}% survive)  [{dt:.0f}s]", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tracks", default="mt_id,mt_ood")
    ap.add_argument("--judges", default="orb-mpa")
    ap.add_argument("--out", default="results/prototype_novelty.json")
    args = ap.parse_args()
    load_env()
    if not os.environ.get("MP_API_KEY"):
        print("FATAL MP_API_KEY unset — the novelty reference would be EMPTY and "
              "every structure would score as novel", file=sys.stderr)
        return 1

    thresholds = {"stable": 0.0, "metastable": 0.1}
    results: dict = {}
    for run in args.runs:
        results[run] = {}
        for track in [t for t in args.tracks.split(",") if t]:
            for judge in [j for j in args.judges.split(",") if j]:
                r = score(run, track, judge, thresholds)
                if r is not None:
                    results[run].setdefault(track, {})[judge] = r

    out = REPO / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
