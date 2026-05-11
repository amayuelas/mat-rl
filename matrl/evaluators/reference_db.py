"""Reference structures for novelty / lookup (MP-backed when API key present)."""

from __future__ import annotations

import asyncio
import logging
import math
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any

from pymatgen.analysis.structure_matcher import StructureMatcher

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)


class ReferenceDB:
    """Materials Project structure index for novelty checks."""

    def __init__(self) -> None:
        self._matcher = StructureMatcher(ltol=0.3, stol=0.3, angle_tol=5.0)
        self._by_formula: dict[str, list[tuple[str | None, Any]]] = defaultdict(list)
        self._async_lock = asyncio.Lock()

    def _fetch_mp_ids(self, formula: str) -> list[tuple[str | None, Any]]:
        if formula in self._by_formula:
            return self._by_formula[formula]
        api_key = os.environ.get("MP_API_KEY")
        if not api_key:
            self._by_formula[formula] = []
            return []
        rows: list[tuple[str | None, Any]] = []
        try:
            from pymatgen.core import Composition
            from pymatgen.ext.matproj import MPRester

            els = [str(el) for el in Composition(formula).elements]
            with MPRester(api_key=api_key) as m:
                ents = m.get_entries_in_chemsys(els, compatible_only=True)
                for e in ents:
                    if e.composition.reduced_formula != formula:
                        continue
                    sid = e.data.get("material_id") if hasattr(e, "data") else None
                    if sid is None:
                        sid = getattr(e, "entry_id", None)
                    rows.append((str(sid) if sid else None, e.structure))
        except Exception as ex:
            logger.warning("ReferenceDB MP fetch failed for %s: %s", formula, ex)
        self._by_formula[formula] = rows
        return rows

    async def max_similarity(self, structure: "Structure") -> tuple[float, str | None]:
        """Return (similarity in [0,1], mp_id of nearest match or None)."""
        async with self._async_lock:

            def _run() -> tuple[float, str | None]:
                formula = structure.composition.reduced_formula
                refs = self._fetch_mp_ids(formula)
                best_sim = 0.0
                nearest: str | None = None
                for sid, ref in refs:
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

    async def lookup(self, formula: str) -> list[dict[str, Any]]:
        """Return known MP entries with the given reduced formula."""
        async with self._async_lock:

            def _run() -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for sid, ref in self._fetch_mp_ids(formula):
                    out.append({"material_id": sid, "structure": ref})
                return out

            return await asyncio.to_thread(_run)


def build_ref_db() -> ReferenceDB:
    return ReferenceDB()
