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
    e_above_hull_threshold: float = STABLE_THRESHOLD_STRICT
    per_structure: list[dict[str, Any]] = field(default_factory=list)


def _is_stable(e_hull: float | None, threshold: float) -> bool:
    if e_hull is None or e_hull != e_hull:
        return False
    return float(e_hull) <= threshold


def _has_non_self_match(
    index: int,
    structures: Sequence[Any],
    matcher: StructureMatcher,
) -> bool:
    si = structures[index]
    if si is None:
        return False
    for j, sj in enumerate(structures):
        if j == index or sj is None:
            continue
        try:
            if matcher.fit(si, sj):
                return True
        except Exception:
            continue
    return False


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


def compute_sun_metrics(
    records: Sequence[StructureRecord],
    *,
    train_structures: Sequence[Any] | None = None,
    e_above_hull_threshold: float = STABLE_THRESHOLD_STRICT,
    matcher: StructureMatcher | None = None,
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

    unique_flags: list[bool] = []
    for i in range(n):
        if not stable_flags[i]:
            unique_flags.append(False)
            continue
        unique_flags.append(not _has_non_self_match(i, structs, m))
    metrics.n_unique = sum(unique_flags)

    train = list(train_structures or [])
    novel_flags: list[bool] = []
    for i in range(n):
        if not stable_flags[i] or not unique_flags[i]:
            novel_flags.append(False)
            continue
        novel_flags.append(not _matches_any_train(structs[i], train, m))
    metrics.n_novel = sum(novel_flags)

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
