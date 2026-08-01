"""Frozen MP convex hull and MP2020-compatible candidate corrections.

The reference hull is Matbench Discovery's ``2023-02-07-ppd-mp.pkl.gz``:
154,718 Materials Project entries from the v2022.10.28 release. MLIP services
return raw total energies; candidate-side MP2020 corrections are applied here
before formation energy and energy above hull are evaluated.
"""

from __future__ import annotations

import gzip
import logging
import os
import pickle
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pymatgen.entries.compatibility import MaterialsProject2020Compatibility
from pymatgen.entries.computed_entries import ComputedStructureEntry
from pymatgen.io.vasp.sets import MPRelaxSet

if TYPE_CHECKING:
    from pymatgen.analysis.phase_diagram import PatchedPhaseDiagram
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

_DEFAULT_PPD_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "2023-02-07-ppd-mp.pkl.gz"
)


class MPConvexHullCache:
    """Lazily load one frozen MP hull and score corrected candidate entries."""

    def __init__(
        self,
        phase_diagram: "PatchedPhaseDiagram | None" = None,
        phase_diagram_path: str | Path | None = None,
    ) -> None:
        configured_path = os.environ.get("MATRL_MP_PHASE_DIAGRAM_PATH", "").strip()
        self.path = Path(phase_diagram_path or configured_path or _DEFAULT_PPD_PATH)
        self._pd = phase_diagram
        self._load_lock = threading.Lock()
        self._compatibility = MaterialsProject2020Compatibility(check_potcar=False)

    def phase_diagram(self, structure: "Structure | None" = None) -> "PatchedPhaseDiagram":
        """Return the process-wide frozen hull, loading it on first use."""
        if self._pd is not None:
            return self._pd
        with self._load_lock:
            if self._pd is not None:
                return self._pd
            if not self.path.is_file():
                raise FileNotFoundError(
                    f"Matbench Discovery phase diagram not found: {self.path}. "
                    "Run scripts/download_mp_phase_diagram.py or set "
                    "MATRL_MP_PHASE_DIAGRAM_PATH."
                )
            started = time.perf_counter()
            print(
                f"[matrl hull] loading frozen MP phase diagram from {self.path}",
                flush=True,
            )
            # Pickle is code-executing input. The default is the trusted,
            # checksum-verified Matbench Discovery artifact; callers using the
            # path override are responsible for supplying a trusted file.
            with gzip.open(self.path, "rb") as handle:
                self._pd = pickle.load(handle)  # noqa: S301
            entries = len(getattr(self._pd, "all_entries", ()))
            print(
                "[matrl hull] loaded frozen MP phase diagram "
                f"with {entries} entries in {time.perf_counter() - started:.1f}s",
                flush=True,
            )
            return self._pd

    def corrected_entry(
        self, structure: "Structure", e_tot: float
    ) -> ComputedStructureEntry:
        """Build the same MP2020-compatible candidate entry as PLaID evals.

        ``MPRelaxSet`` supplies the element-specific Hubbard settings. Its
        in-memory POSCAR representation provides the same cleaned structure as
        writing and reading POSCAR, without per-reward temporary-file I/O.
        """
        vasp_set = MPRelaxSet(structure)
        poscar = vasp_set.poscar
        incar = vasp_set.incar
        hubbards: dict[str, float] = {}
        if "LDAUU" in incar:
            hubbards = dict(zip(poscar.site_symbols, incar["LDAUU"], strict=True))
        is_hubbard = bool(incar.get("LDAU", True) and sum(hubbards.values()) > 0)
        parameters: dict[str, Any] = {
            "hubbards": hubbards,
            "is_hubbard": is_hubbard,
            "run_type": "GGA+U" if is_hubbard else "GGA",
        }
        entry = ComputedStructureEntry(
            poscar.structure,
            float(e_tot),
            correction=0.0,
            parameters=parameters,
        )
        processed = self._compatibility.process_entry(entry, inplace=True)
        if processed is None:
            raise ValueError(
                "MaterialsProject2020Compatibility rejected candidate "
                f"{structure.composition.reduced_formula}"
            )
        return processed

    def formation_energy_per_atom(self, structure: "Structure", e_tot: float) -> float:
        return self.score(structure, e_tot)[0]

    def e_above_hull(self, structure: "Structure", e_tot: float) -> float:
        return self.score(structure, e_tot)[1]

    def score(self, structure: "Structure", e_tot: float) -> tuple[float, float]:
        """Return formation energy/atom and e-hull from one corrected entry."""
        try:
            entry = self.corrected_entry(structure, e_tot)
            phase_diagram = self.phase_diagram()
            return (
                float(phase_diagram.get_form_energy_per_atom(entry)),
                float(phase_diagram.get_e_above_hull(entry, allow_negative=True)),
            )
        except Exception as exc:  # noqa: BLE001 - reward contract returns NaN
            logger.warning(
                "MP hull scoring failed for %s: %s",
                structure.composition.reduced_formula,
                exc,
            )
            return float("nan"), float("nan")


_GLOBAL_HULL = MPConvexHullCache()


def global_hull_cache() -> MPConvexHullCache:
    return _GLOBAL_HULL
