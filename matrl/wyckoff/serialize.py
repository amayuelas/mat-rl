"""Serialize pymatgen Structure to Wyckoff text (PLaID++-style schema).

TODO(decision): Replace with PLaID++ exact serializer for tokenization parity
(Xu et al., 2025) once that code is available.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from pyxtal import pyxtal
from pymatgen.core import Lattice

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)


def structure_to_wyckoff_text(structure: "Structure") -> str:
    """Serialize via Pyxtal to deterministic Wyckoff lines (spec §8.1)."""
    xtal = pyxtal()
    xtal.from_seed(structure, tol=0.01)
    # Pyxtal lattice angles may be in radians; pymatgen Lattice uses degrees.
    pmg_lat = Lattice(xtal.lattice.matrix)
    lines = [
        f"spacegroup: {int(xtal.group.number)}",
        f"a={pmg_lat.a:.4f} b={pmg_lat.b:.4f} c={pmg_lat.c:.4f} "
        f"alpha={pmg_lat.alpha:.4f} beta={pmg_lat.beta:.4f} gamma={pmg_lat.gamma:.4f}",
    ]
    for site in xtal.atom_sites:
        mul = int(site.wp.multiplicity)
        letter = site.wp.letter
        el = str(site.specie)
        pos = site.position
        lines.append(
            f"{el} {mul}{letter} {float(pos[0]):.4f} {float(pos[1]):.4f} {float(pos[2]):.4f}"
        )
    return "\n".join(lines)
