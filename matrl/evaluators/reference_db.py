"""Reference structures for novelty / lookup (MP-backed when API key present)."""

from __future__ import annotations

import asyncio
import threading
import logging
import math
import os
from collections import OrderedDict, defaultdict
from typing import TYPE_CHECKING, Any

from pymatgen.analysis.structure_matcher import StructureMatcher

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)


# Entry payload stored in the formula/chemsys caches:
#   (mp_id, structure, e_above_hull, spacegroup_number, bulk_modulus_gpa, band_gap)
_RefEntry = tuple[str | None, Any, float | None, int | None, float | None, float | None]


class _LRUCache(OrderedDict):
    """Dict with a maximum key count; least-recently-used key is evicted.

    Drop-in for the plain dicts ReferenceDB used: supports `key in cache`,
    `cache[key]` (refreshes recency) and `cache[key] = rows`. Nothing here
    relied on defaultdict's implicit insertion, so no default factory.
    """

    def __init__(self, maxsize: int) -> None:
        super().__init__()
        self._maxsize = max(1, int(maxsize))

    def __getitem__(self, key):
        value = super().__getitem__(key)
        self.move_to_end(key)
        return value

    def __setitem__(self, key, value) -> None:
        if key in self:
            self.move_to_end(key)
        super().__setitem__(key, value)
        while len(self) > self._maxsize:
            self.popitem(last=False)


class ReferenceDB:
    """Materials Project structure index for novelty checks."""

    def __init__(self) -> None:
        self._matcher = StructureMatcher(ltol=0.3, stol=0.3, angle_tol=5.0)
        # BOUNDED caches (2026-09-08). These were unbounded defaultdicts, and
        # every entry holds full pymatgen Structure objects — `_fetch_chemsys`
        # stores EVERY MP entry in a chemical system, often hundreds per key.
        # Each of 8 env workers grew its own copy across thousands of rollouts
        # with no eviction. The 9B RL run was killed by the host OOM killer
        # five times, always after 4-10 h with host `available` creeping from
        # ~136 GiB to zero, while the trainer's own RSS stayed flat at ~41 GiB:
        # the kernel shot the biggest process, not the growing one. An LRU
        # bound keeps the hit rate for the agent's repeated lookups while
        # capping memory; cache misses only cost a re-fetch.
        cache_size = int(os.environ.get("MATRL_REFDB_CACHE_SIZE", "32"))
        self._by_formula: dict[str, list[_RefEntry]] = _LRUCache(cache_size)
        # Element-list lookups hit MP's chemsys endpoint, which we cache by a
        # canonical (sorted) element-tuple key so repeated `lookup_similar`
        # calls from the agent stay cheap.
        self._by_chemsys: dict[tuple[str, ...], list[_RefEntry]] = _LRUCache(cache_size)
        # Single-flight, per cache KEY. A process-wide lock used to wrap every
        # fetch, which serialized all reference lookups across every concurrent
        # rollout: measured on the r5 pilot (250 rollouts, 64-way concurrency)
        # retrieve_materials averaged 17.4 s/call and check_novelty 13.8 s/call
        # — 197 s of a 341 s rollout — while effective concurrency sat at 26 of
        # the 64 requested. Those are queue waits, not MP API latency.
        #
        # Per-key locks keep the property that actually matters (one fetch per
        # distinct key, not N duplicate MP round trips) while letting different
        # keys proceed in parallel. Guarded by a short synchronous lock so two
        # coroutines cannot create two locks for the same key — CPython would
        # not preempt inside these lines today, but relying on that is how such
        # bugs get written.
        # Also bounded: one Lock per distinct key, previously never evicted.
        # Small per entry, but the same unbounded-growth shape as the caches.
        # Sized 4x the cache so a lock is only evicted long after its key is,
        # keeping single-flight intact for anything still in the cache; the
        # worst case for an evicted lock is one duplicate MP fetch.
        self._key_locks: dict[Any, asyncio.Lock] = _LRUCache(cache_size * 4)
        self._key_locks_guard = threading.Lock()

    def _lock_for(self, key: Any) -> asyncio.Lock:
        with self._key_locks_guard:
            lock = self._key_locks.get(key)
            if lock is None:
                lock = self._key_locks[key] = asyncio.Lock()
            return lock

    @staticmethod
    def _entry_metadata(e: Any) -> tuple[str | None, float | None, int | None, float | None, float | None]:
        """Best-effort metadata from an MP entry."""
        data = getattr(e, "data", {}) or {}
        mp_id = data.get("material_id") if isinstance(data, dict) else None
        if mp_id is None:
            mp_id = getattr(e, "entry_id", None)
        e_hull = None
        bulk_k = None
        band_gap = None
        if isinstance(data, dict):
            for key in ("e_above_hull", "energy_above_hull"):
                if data.get(key) is not None:
                    try:
                        e_hull = float(data[key])
                        break
                    except (TypeError, ValueError):
                        pass
            for key in ("bulk_modulus_vrh", "bulk_modulus", "k_vrh"):
                if data.get(key) is not None:
                    try:
                        bulk_k = float(data[key])
                        break
                    except (TypeError, ValueError):
                        pass
            if data.get("band_gap") is not None:
                try:
                    band_gap = float(data["band_gap"])
                except (TypeError, ValueError):
                    pass
        spg = None
        try:
            spg = int(e.structure.get_space_group_info()[1])
        except Exception:
            pass
        return (
            str(mp_id) if mp_id is not None else None,
            e_hull,
            spg,
            bulk_k,
            band_gap,
        )

    def _fetch_mp_ids(self, formula: str) -> list[_RefEntry]:
        if formula in self._by_formula:
            return self._by_formula[formula]
        api_key = os.environ.get("MP_API_KEY")
        if not api_key:
            self._by_formula[formula] = []
            return []
        rows: list[_RefEntry] = []
        try:
            from pymatgen.core import Composition

            from matrl.evaluators.mp_client import fetch_entries_in_chemsys

            els = [str(el) for el in Composition(formula).elements]
            for e in fetch_entries_in_chemsys(els):
                if e.composition.reduced_formula != formula:
                    continue
                sid, e_hull, spg, bulk_k, band_gap = self._entry_metadata(e)
                rows.append((sid, e.structure, e_hull, spg, bulk_k, band_gap))
        except Exception as ex:
            logger.warning("ReferenceDB MP fetch failed for %s: %s", formula, ex)
        self._by_formula[formula] = rows
        return rows

    def _fetch_chemsys(self, elements: tuple[str, ...]) -> list[_RefEntry]:
        """Fetch all MP entries whose composition is a subset of `elements`.

        Cached by sorted element tuple. Returns rows sorted by e_above_hull asc.
        """
        if not elements:
            return []
        key = tuple(sorted(set(elements)))
        if key in self._by_chemsys:
            return self._by_chemsys[key]
        api_key = os.environ.get("MP_API_KEY")
        if not api_key:
            self._by_chemsys[key] = []
            return []
        rows: list[_RefEntry] = []
        try:
            from matrl.evaluators.mp_client import fetch_entries_in_chemsys

            for e in fetch_entries_in_chemsys(list(key)):
                sid, e_hull, spg, bulk_k, band_gap = self._entry_metadata(e)
                rows.append((sid, e.structure, e_hull, spg, bulk_k, band_gap))
        except Exception as ex:
            logger.warning("ReferenceDB MP chemsys fetch failed for %s: %s", key, ex)
        # Stable sort by e_above_hull ascending; None last.
        rows.sort(key=lambda r: (r[2] is None, r[2] if r[2] is not None else 0.0))
        self._by_chemsys[key] = rows
        return rows

    async def max_similarity(self, structure: "Structure") -> tuple[float, str | None]:
        """Return (similarity in [0,1], mp_id of nearest match or None)."""
        formula = structure.composition.reduced_formula
        async with self._lock_for(("formula", formula)):

            def _run() -> tuple[float, str | None]:
                refs = self._fetch_mp_ids(formula)
                best_sim = 0.0
                nearest: str | None = None
                for sid, ref, _e_hull, _spg, _bulk, _bg in refs:
                    if ref is None:
                        continue
                    try:
                        if not self._matcher.fit(structure, ref):
                            continue
                        rms = self._matcher.get_rms_dist(structure, ref)
                        sim = min(1.0, math.exp(-float(rms)))
                    except Exception:
                        sim = 0.9 if self._matcher.fit(structure, ref) else 0.0
                    if sim > best_sim:
                        best_sim = sim
                        nearest = sid
                return min(1.0, best_sim), nearest

            return await asyncio.to_thread(_run)

    @staticmethod
    def _parse_lookup_query(query: str) -> tuple[str, str | tuple[str, ...]]:
        """Return ('formula', formula) or ('chemsys', element-tuple).

        Element-list mode: comma-separated, e.g. "Li, Fe, O" or "Li,Fe,P,O".
        Anything else is treated as a reduced formula.
        """
        q = (query or "").strip()
        if "," in q:
            els = tuple(p.strip() for p in q.split(",") if p.strip())
            return "chemsys", els
        return "formula", q

    async def lookup(self, query: str) -> list[dict[str, Any]]:
        """Look up known MP entries.

        ``query`` may be either a reduced formula (e.g. ``"LiFePO4"``) or a
        comma-separated element list (e.g. ``"Li, Fe, P, O"``). Formula mode
        returns exact-composition matches; chemsys mode returns entries whose
        composition is a subset of the queried elements, sorted by
        ``e_above_hull`` ascending. Both modes return dicts with the same
        shape: ``{mp_id, formula, e_above_hull, spacegroup_number, bulk_modulus_gpa,
        band_gap, structure}``.
        """
        kind, parsed = self._parse_lookup_query(query)
        async with self._lock_for((kind, parsed)):

            def _run() -> list[dict[str, Any]]:
                if kind == "chemsys":
                    refs = self._fetch_chemsys(parsed)  # type: ignore[arg-type]
                else:
                    refs = self._fetch_mp_ids(parsed)  # type: ignore[arg-type]
                out: list[dict[str, Any]] = []
                for sid, struct, e_hull, spg, bulk_k, band_gap in refs:
                    if struct is None:
                        continue
                    try:
                        formula = struct.composition.reduced_formula
                    except Exception:
                        formula = None
                    out.append(
                        {
                            "mp_id": sid,
                            "formula": formula,
                            "e_above_hull": e_hull,
                            "spacegroup_number": spg,
                            "bulk_modulus_gpa": bulk_k,
                            "band_gap": band_gap,
                            "structure": struct,
                        }
                    )
                return out

            return await asyncio.to_thread(_run)


def build_ref_db() -> ReferenceDB:
    return ReferenceDB()
