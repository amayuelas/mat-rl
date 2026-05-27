"""Parse Wyckoff text back to pymatgen Structure."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from pymatgen.core import Lattice, Structure

if TYPE_CHECKING:
    pass

_SPACEGROUP_LINE = re.compile(r"^\s*spacegroup:\s*(\d+)\s*$", re.IGNORECASE)
_LATTICE_LINE = re.compile(
    r"^\s*a=([\d.+-]+)\s+b=([\d.+-]+)\s+c=([\d.+-]+)\s+"
    r"alpha=([\d.+-]+)\s+beta=([\d.+-]+)\s+gamma=([\d.+-]+)\s*$",
    re.IGNORECASE,
)
_SITE_LINE = re.compile(
    r"^\s*([A-Za-z]+)\s+(\d+)([a-zA-Z])\s+"
    r"([\d.+-]+)\s+([\d.+-]+)\s+([\d.+-]+)\s*$"
)


def parse_declared_spacegroup(text: str) -> int | None:
    """Return declared space group number from Wyckoff text header, or None."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return None
    m0 = _SPACEGROUP_LINE.match(lines[0])
    if not m0:
        return None
    return int(m0.group(1))


def wyckoff_to_structure(text: str) -> Structure:
    """Inverse of structure_to_wyckoff_text. Raises ValueError on malformed input."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("Wyckoff text needs at least spacegroup and lattice lines")
    m0 = _SPACEGROUP_LINE.match(lines[0])
    if not m0:
        raise ValueError(f"Bad spacegroup line: {lines[0]!r}")
    sg_num = int(m0.group(1))
    m1 = _LATTICE_LINE.match(lines[1])
    if not m1:
        raise ValueError(f"Bad lattice line: {lines[1]!r}")
    a, b, c, alpha, beta, gamma = (float(m1.group(i)) for i in range(1, 7))
    lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    species: list[str] = []
    coords: list[list[float]] = []
    for ln in lines[2:]:
        ms = _SITE_LINE.match(ln)
        if not ms:
            raise ValueError(f"Bad site line: {ln!r}")
        el = ms.group(1)
        species.append(el)
        coords.append([float(ms.group(4)), float(ms.group(5)), float(ms.group(6))])
    if not species:
        raise ValueError("No atomic sites in Wyckoff text")
    try:
        return Structure.from_spacegroup(sg_num, lattice, species, coords)
    except Exception as e:
        raise ValueError(f"Could not build structure from Wyckoff text: {e}") from e


def is_charge_balanced(structure: Structure, max_sites: int = 50) -> bool:
    """Heuristic charge balance via BV / oxidation-state guess (spec §8.2)."""
    s = structure.copy()
    if len(s) > max_sites:
        return False
    try:
        s.add_oxidation_state_by_guess(max_sites=max_sites)
    except Exception:
        return False
    try:
        return abs(getattr(s, "charge", 0.0)) < 1e-3
    except Exception:
        return False
