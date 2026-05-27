"""Composition and structure property helpers (bulk modulus, HHI).

Phase 1: informational fields in tool responses and offline metrics.
Phase 2: wired into rubric rewards (see ``matrl.rubrics.properties``).
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

# Herfindahl-Hirschman Index (supply concentration) per element, 0–1 scale.
# Lower HHI → more diversified / less supply-concentrated composition.
# Source: simplified static table (USGS-inspired relative production weights).
_ELEMENT_HHI: dict[str, float] = {
    "H": 0.12,
    "He": 0.05,
    "Li": 0.45,
    "Be": 0.08,
    "B": 0.35,
    "C": 0.15,
    "N": 0.20,
    "O": 0.10,
    "F": 0.18,
    "Na": 0.40,
    "Mg": 0.38,
    "Al": 0.42,
    "Si": 0.35,
    "P": 0.40,
    "S": 0.30,
    "Cl": 0.25,
    "K": 0.38,
    "Ca": 0.36,
    "Sc": 0.55,
    "Ti": 0.48,
    "V": 0.52,
    "Cr": 0.50,
    "Mn": 0.46,
    "Fe": 0.44,
    "Co": 0.55,
    "Ni": 0.50,
    "Cu": 0.48,
    "Zn": 0.45,
    "Ga": 0.58,
    "Ge": 0.60,
    "As": 0.55,
    "Se": 0.50,
    "Br": 0.40,
    "Rb": 0.65,
    "Sr": 0.55,
    "Y": 0.62,
    "Zr": 0.58,
    "Nb": 0.65,
    "Mo": 0.60,
    "Tc": 0.70,
    "Ru": 0.68,
    "Rh": 0.72,
    "Pd": 0.70,
    "Ag": 0.55,
    "Cd": 0.58,
    "In": 0.62,
    "Sn": 0.50,
    "Sb": 0.55,
    "Te": 0.52,
    "I": 0.45,
    "Cs": 0.68,
    "Ba": 0.50,
    "La": 0.65,
    "Ce": 0.60,
    "Pr": 0.70,
    "Nd": 0.68,
    "Sm": 0.72,
    "Eu": 0.75,
    "Gd": 0.70,
    "Tb": 0.75,
    "Dy": 0.72,
    "Ho": 0.78,
    "Er": 0.75,
    "Tm": 0.80,
    "Yb": 0.78,
    "Lu": 0.80,
    "Hf": 0.65,
    "Ta": 0.68,
    "W": 0.55,
    "Re": 0.72,
    "Os": 0.75,
    "Ir": 0.78,
    "Pt": 0.70,
    "Au": 0.65,
    "Hg": 0.60,
    "Tl": 0.70,
    "Pb": 0.48,
    "Bi": 0.55,
    "Po": 0.75,
    "At": 0.80,
    "Rn": 0.85,
}
_DEFAULT_ELEMENT_HHI = 0.65


def hhi_from_composition(composition: Any) -> float:
    """Weighted mean element HHI for a pymatgen Composition (lower is better)."""
    try:
        comp = composition
        if hasattr(comp, "composition"):
            comp = comp.composition
        total = 0.0
        weight = 0.0
        for el, amt in comp.get_el_amt_dict().items():
            sym = str(el)
            hhi = _ELEMENT_HHI.get(sym, _DEFAULT_ELEMENT_HHI)
            total += float(amt) * hhi
            weight += float(amt)
        if weight <= 0:
            return _DEFAULT_ELEMENT_HHI
        return total / weight
    except Exception:
        return _DEFAULT_ELEMENT_HHI


def hhi_from_structure(structure: "Structure") -> float:
    return hhi_from_composition(structure.composition)


async def bulk_modulus_from_structure(
    structure: "Structure",
    *,
    mace: Any | None = None,
    mp_bulk_modulus: float | None = None,
) -> float | None:
    """Best-effort bulk modulus (GPa, K_VRH) for a structure.

    Priority: explicit MP value on a reference entry → MACE elastic tensor → None.
    """
    if mp_bulk_modulus is not None:
        try:
            v = float(mp_bulk_modulus)
            if v == v and v > 0:
                return v
        except (TypeError, ValueError):
            pass

    if mace is None:
        return None

    try:
        result = await mace.score(structure)
        k = result.get("bulk_modulus_gpa")
        if k is not None:
            v = float(k)
            if v == v and v > 0:
                return v
    except Exception as ex:
        logger.debug("bulk_modulus_from_structure failed: %s", ex)
    return None


def bulk_modulus_from_mp_entry(entry: dict[str, Any]) -> float | None:
    """Read bulk modulus from a ReferenceDB lookup row if present."""
    for key in ("bulk_modulus_gpa", "bulk_modulus", "k_vrh"):
        val = entry.get(key)
        if val is not None:
            try:
                v = float(val)
                if v == v and v > 0:
                    return v
            except (TypeError, ValueError):
                continue
    return None


async def structure_properties(
    structure: "Structure",
    *,
    mace: Any | None = None,
    mp_bulk_modulus: float | None = None,
) -> dict[str, Any]:
    """Compute informational properties for tool responses / metrics."""
    hhi = hhi_from_structure(structure)
    bulk = await bulk_modulus_from_structure(
        structure, mace=mace, mp_bulk_modulus=mp_bulk_modulus
    )

    def _sync() -> dict[str, Any]:
        return {
            "hhi": round(hhi, 4),
            "bulk_modulus_gpa": round(bulk, 2) if bulk is not None else None,
        }

    return await asyncio.to_thread(_sync)
