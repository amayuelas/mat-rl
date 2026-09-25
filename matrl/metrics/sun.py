"""PLaID-aligned S.U.N. (Stable, Unique, Novel) offline metrics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from pymatgen.analysis.structure_matcher import StructureMatcher

# PLaID novelty.py default (MatterGen) matcher settings.
DEFAULT_MATCHER = StructureMatcher()

STABLE_THRESHOLD_STRICT = 0.0
STABLE_THRESHOLD_METASTABLE = 0.1


@dataclass
class StructureRecord:
    structure: Any
    e_above_hull: float | None = None
    mp_id: str | None = None


@dataclass
class SUNMetrics:
    n_total: int = 0
    n_stable: int = 0
    n_unique: int = 0
    n_novel: int = 0
    n_sun: int = 0
    # Novel structures with no species-blind (fit_anonymous) match in the
    # reference set: new prototypes, not element-swaps on known motifs.
    # -1 when the structural-novelty pass was not requested.
    n_novel_prototype: int = -1
    e_above_hull_threshold: float = STABLE_THRESHOLD_STRICT
    per_structure: list[dict[str, Any]] = field(default_factory=list)


def _is_stable(e_hull: float | None, threshold: float) -> bool:
    if e_hull is None or e_hull != e_hull:
        return False
    return float(e_hull) <= threshold


def _class_representatives(
    indices: Sequence[int],
    structures: Sequence[Any],
    matcher: StructureMatcher,
) -> set[int]:
    """First occurrence of every StructureMatcher equivalence class among
    ``indices`` — uniqueness as PLaID++ / MatterGen / LeMat-GenBench define it:
    a motif generated k times counts once, not zero times.

    (Until 2026-09-24 a structure was unique only if it matched NO other
    structure in the batch, which dropped every copy of a repeated motif and
    undercounted S.U.N. on collapsed samples: r9 uncond eSEN 151 -> 81.)
    Candidates are bucketed by reduced formula first; the default matcher
    never fits across compositions, so this only skips impossible pairs.
    """
    reps: dict[str, list[int]] = {}
    out: set[int] = set()
    for i in indices:
        si = structures[i]
        if si is None:
            continue
        bucket = reps.setdefault(si.composition.reduced_formula, [])
        for j in bucket:
            try:
                if matcher.fit(structures[j], si):
                    break
            except Exception:
                continue
        else:
            bucket.append(i)
            out.add(i)
    return out


def _matches_any_train(
    structure: Any,
    train_structures: Sequence[Any],
    matcher: StructureMatcher,
) -> bool:
    if structure is None:
        return False
    for ref in train_structures:
        if ref is None:
            continue
        try:
            if matcher.fit(structure, ref):
                return True
        except Exception:
            continue
    return False


class _ProtoTimeout(Exception):
    pass


def _matches_any_train_anonymous(
    structure: Any,
    train_structures: Sequence[Any],
    matcher: StructureMatcher,
) -> bool:
    """Species-blind match: does any reference share the structural prototype?

    ``fit_anonymous`` permutes species assignments, so a rocksalt decorated with
    new elements still matches a rocksalt reference. A structure with NO
    anonymous match is a genuinely new prototype, not an element-swap on a
    known motif (the cheap-novelty pattern in Park & Walsh's Regions I-IV).
    Coverage is bounded by the reference set: refs fetched per chemical system
    catch same-chemistry decorations only.
    """
    if structure is None:
        return False
    # Per-candidate wall-clock cap: fit_anonymous permutation search can take
    # minutes per pair on complex multi-species cells (measured: 4.5 h for one
    # novelty-dense track). Timeout counts as "matches" (NOT a new prototype)
    # — conservative for the novel_prototype column. Runs in the main thread,
    # so SIGALRM is safe here (unlike the async evaluator paths).
    import os
    import signal

    budget = int(os.environ.get("MATRL_PROTO_TIMEOUT_S", "20"))

    def _alarm(signum, frame):
        raise _ProtoTimeout()

    old = signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(budget)
    try:
        for ref in train_structures:
            if ref is None:
                continue
            try:
                if matcher.fit_anonymous(structure, ref):
                    return True
            except _ProtoTimeout:
                raise
            except Exception:
                continue
        return False
    except _ProtoTimeout:
        return True  # conservative: unresolved -> not counted as new prototype
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def constraint_satisfied(structure: Any, info: dict[str, Any]) -> dict[str, Any] | None:
    """Did the generated structure honor its prompt constraint?

    Returns None for unconditional prompts (nothing to satisfy) or when the
    structure is missing. Otherwise a dict:
    - ``satisfied``: literal reading — element_set prompts say "containing the
      elements", so prompted set ⊆ generated set; formula prompts require the
      exact reduced formula.
    - ``exact``: strict reading for element_set — generated set == prompted set
      (no extra elements smuggled in; S.U.N. pressure rewards drifting to easy
      chemistries, which only this catches). Equal to ``satisfied`` for formula.
    """
    if structure is None:
        return None
    target_type = info.get("target_type")
    if target_type == "element_set":
        want = set(info.get("elements") or [])
        if not want:
            return None
        got = {str(el) for el in structure.composition.elements}
        return {"satisfied": want <= got, "exact": want == got}
    if target_type == "formula":
        want_formula = info.get("formula")
        if not want_formula:
            return None
        ok = structure.composition.reduced_formula == want_formula
        return {"satisfied": ok, "exact": ok}
    if target_type == "pb_free_perovskite":
        # Application track (lead-free perovskites): the hard constraint is
        # the ABSENCE of the forbidden elements. Routing through here means
        # the reward's constraint gate (stability._constraint_factor) zeroes
        # Pb-containing candidates if these prompts ever enter training.
        forbidden = set(info.get("forbidden_elements") or ["Pb"])
        got = {str(el) for el in structure.composition.elements}
        ok = not (forbidden & got)
        return {"satisfied": ok, "exact": ok}
    return None


def compute_sun_metrics(
    records: Sequence[StructureRecord],
    *,
    train_structures: Sequence[Any] | None = None,
    e_above_hull_threshold: float = STABLE_THRESHOLD_STRICT,
    matcher: StructureMatcher | None = None,
    structural_novelty: bool = False,
) -> SUNMetrics:
    """Compute S.U.N. counts for a batch of generated structures.

    Follows the logic in PLaID ``evals/novelty.py`` at a simplified level:
    stable → unique within batch → novel vs train set → dedupe SUN set.
    """
    m = matcher or DEFAULT_MATCHER
    structs = [r.structure for r in records]
    n = len(records)
    metrics = SUNMetrics(n_total=n, e_above_hull_threshold=e_above_hull_threshold)

    stable_flags = [
        _is_stable(r.e_above_hull, e_above_hull_threshold) for r in records
    ]
    metrics.n_stable = sum(stable_flags)

    # Unique = one representative per equivalence class among the STABLE
    # structures (LeMat-GenBench's stable -> unique -> novel funnel), so an
    # unstable copy of a motif cannot cancel its stable twin.
    reps = _class_representatives([i for i in range(n) if stable_flags[i]], structs, m)
    unique_flags = [i in reps for i in range(n)]
    metrics.n_unique = sum(unique_flags)

    train = list(train_structures or [])
    # Bucket the reference by reduced formula: the default matcher never fits
    # across compositions, so a candidate only needs its own formula's bucket
    # (an uncond batch spans thousands of chemical systems; scanning all of
    # them per candidate took >50 min per run).
    train_by_formula: dict[str, list] = {}
    for t in train:
        if t is not None:
            train_by_formula.setdefault(t.composition.reduced_formula, []).append(t)
    novel_flags: list[bool] = []
    for i in range(n):
        if not stable_flags[i] or not unique_flags[i]:
            novel_flags.append(False)
            continue
        bucket = train_by_formula.get(structs[i].composition.reduced_formula, [])
        novel_flags.append(not _matches_any_train(structs[i], bucket, m))
    metrics.n_novel = sum(novel_flags)

    # Novelty split: among novel structures, which are new *prototypes*?
    # Only novel ones are checked (anonymous matching is looser, so
    # prototype-novel ⊆ novel; skipping the rest saves matcher calls).
    prototype_flags: list[bool] = [False] * n
    if structural_novelty:
        for i in range(n):
            if not novel_flags[i]:
                continue
            prototype_flags[i] = not _matches_any_train_anonymous(structs[i], train, m)
        metrics.n_novel_prototype = sum(prototype_flags)

    # SUN: stable + unique + novel, minus generated dupes among SUN candidates.
    sun_indices: list[int] = [
        i
        for i in range(n)
        if stable_flags[i] and unique_flags[i] and novel_flags[i]
    ]
    dupes: set[int] = set()
    for i in sun_indices:
        for j in sun_indices:
            if i >= j:
                continue
            try:
                if m.fit(structs[i], structs[j]):
                    dupes.add(j)
            except Exception:
                continue
    metrics.n_sun = len([i for i in sun_indices if i not in dupes])

    for i, rec in enumerate(records):
        metrics.per_structure.append(
            {
                "stable": stable_flags[i],
                "unique": unique_flags[i],
                "novel": novel_flags[i],
                "novel_prototype": prototype_flags[i] if structural_novelty else None,
                "sun": i in sun_indices and i not in dupes,
                "e_above_hull": rec.e_above_hull,
                "mp_id": rec.mp_id,
            }
        )
    return metrics


def aggregate_eval_results(
    rows: Sequence[dict[str, Any]],
    *,
    train_structures: Sequence[Any] | None = None,
    e_above_hull_threshold: float = STABLE_THRESHOLD_STRICT,
) -> dict[str, Any]:
    """Aggregate S.U.N. from eval result rows containing structure + e_above_hull."""
    records = []
    for row in rows:
        struct = row.get("structure")
        e_hull = row.get("e_above_hull")
        if e_hull is None and isinstance(row.get("chgnet"), dict):
            e_hull = row["chgnet"].get("e_above_hull")
        records.append(
            StructureRecord(
                structure=struct,
                e_above_hull=e_hull,
                mp_id=row.get("mp_id"),
            )
        )
    m = compute_sun_metrics(
        records,
        train_structures=train_structures,
        e_above_hull_threshold=e_above_hull_threshold,
    )
    return {
        "n_total": m.n_total,
        "n_stable": m.n_stable,
        "n_unique": m.n_unique,
        "n_novel": m.n_novel,
        "n_sun": m.n_sun,
        "stable_rate": m.n_stable / m.n_total if m.n_total else 0.0,
        "sun_rate": m.n_sun / m.n_total if m.n_total else 0.0,
        "e_above_hull_threshold": e_above_hull_threshold,
    }
