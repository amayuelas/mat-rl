"""Shared Materials Project convex hull data for formation energy / e_above_hull."""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from pymatgen.analysis.phase_diagram import PhaseDiagram
from pymatgen.entries.computed_entries import ComputedStructureEntry

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)


class MPConvexHullCache:
    """Caches MP entries and PhaseDiagram objects per chemical system."""

    def __init__(self) -> None:
        self._entries: dict[tuple[str, ...], list[Any]] = {}
        self._pd: dict[tuple[str, ...], PhaseDiagram] = {}

    def _els_key(self, structure: "Structure") -> tuple[str, ...]:
        return tuple(sorted(str(e) for e in structure.composition.elements))

    def entries(self, structure: "Structure") -> list[Any]:
        key = self._els_key(structure)
        if key in self._entries:
            return self._entries[key]
        api_key = os.environ.get("MP_API_KEY")
        if not api_key:
            logger.warning("MP_API_KEY unset; thermodynamic references unavailable")
            self._entries[key] = []
            return []
        try:
            from pymatgen.ext.matproj import MPRester

            with MPRester(api_key=api_key) as m:
                ents = m.get_entries_in_chemsys(
                    [str(el) for el in structure.composition.elements],
                    compatible_only=True,
                )
        except Exception as e:
            logger.warning("MPRester failed: %s", e)
            ents = []
        self._entries[key] = ents
        return ents

    def phase_diagram(self, structure: "Structure") -> PhaseDiagram | None:
        key = self._els_key(structure)
        if key in self._pd:
            return self._pd[key]
        ents = self.entries(structure)
        if not ents:
            return None
        pd = PhaseDiagram(ents)
        self._pd[key] = pd
        return pd

    def formation_energy_per_atom(self, structure: "Structure", e_tot: float) -> float:
        pd = self.phase_diagram(structure)
        if pd is None:
            return float("nan")
        entry = ComputedStructureEntry(structure, e_tot)
        try:
            return float(pd.get_form_energy_per_atom(entry))
        except Exception as e:
            logger.warning("get_form_energy_per_atom failed for %s: %s", structure.composition.reduced_formula, e)
            return float("nan")

    def e_above_hull(self, structure: "Structure", e_tot: float) -> float:
        pd = self.phase_diagram(structure)
        if pd is None:
            return float("nan")
        entry = ComputedStructureEntry(structure, e_tot)
        try:
            return float(pd.get_e_above_hull(entry, allow_negative=False))
        except Exception as e:
            logger.warning("get_e_above_hull failed for %s: %s", structure.composition.reduced_formula, e)
            return float("nan")


# Process-wide cache so CHGNet/MACE share MP hulls.
_GLOBAL_HULL = MPConvexHullCache()


def global_hull_cache() -> MPConvexHullCache:
    return _GLOBAL_HULL
