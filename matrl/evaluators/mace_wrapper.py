"""Async MACE-MP-0 scoring for formation-energy consistency checks."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import urllib.request
from typing import TYPE_CHECKING, Any
from urllib.parse import urlparse

from matrl.evaluators.mp_convex_hull import MPConvexHullCache, global_hull_cache

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

# Default: MACE MP-0 medium weights from mace-foundations (override with MACE_MODEL_PATH).
_DEFAULT_MACE = (
    "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mp_0b/"
    "mace_agnesi_medium.model"
)


def _ensure_local_mace_weights(url_or_path: str) -> str:
    """MACECalculator expects a local path; download HTTP(S) defaults once into cache."""
    if not (url_or_path.startswith("http://") or url_or_path.startswith("https://")):
        return url_or_path
    parsed = urlparse(url_or_path)
    fname = os.path.basename(parsed.path) or f"mace_{hashlib.sha256(url_or_path.encode()).hexdigest()[:12]}.model"
    cache_root = os.environ.get(
        "MATRL_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "matrl")
    )
    dest = os.path.join(cache_root, "mace", fname)
    if os.path.isfile(dest) and os.path.getsize(dest) > 4096:
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    logger.info("Downloading MACE weights from %s", url_or_path)
    tmp = f"{dest}.part"
    urllib.request.urlretrieve(url_or_path, tmp)
    os.replace(tmp, dest)
    return dest


def _mace_total_energy(calc: Any, structure: "Structure") -> tuple[float, bool]:
    try:
        from pymatgen.io.ase import AseAtomsAdaptor

        atoms = AseAtomsAdaptor.get_atoms(structure)
        atoms.calc = calc
        e = float(atoms.get_potential_energy())
        return e, True
    except Exception as e:
        logger.warning("MACE energy failed: %s", e)
        from matrl.evaluators.guards import recover_cuda_after

        recover_cuda_after(e)
        return 0.0, False


class MACEEvaluator:
    """Async wrapper around MACE — used only as a consistency check."""

    def __init__(self, hull_cache: MPConvexHullCache | None = None) -> None:
        from mace.calculators import MACECalculator

        raw = os.environ.get("MACE_MODEL_PATH", _DEFAULT_MACE)
        path = _ensure_local_mace_weights(raw)
        device = os.environ.get("MACE_DEVICE", "cuda")
        self._calc = MACECalculator(
            model_paths=[path], device=device, default_dtype="float32"
        )
        self._hull = hull_cache or global_hull_cache()
        self._async_lock = asyncio.Lock()

    async def score(self, structure: "Structure") -> dict[str, Any]:
        async with self._async_lock:

            def _run() -> dict[str, Any]:
                from matrl.evaluators.guards import pathological_cell

                if pathological_cell(structure):
                    return {"formation_energy": float("nan"), "e_above_hull": float("nan")}
                e_tot, valid = _mace_total_energy(self._calc, structure)
                if not valid:
                    return {"formation_energy": float("nan"), "e_above_hull": float("nan")}
                if hasattr(self._hull, "score"):
                    e_form, e_hull = self._hull.score(structure, e_tot)
                else:
                    e_form = self._hull.formation_energy_per_atom(structure, e_tot)
                    e_hull = self._hull.e_above_hull(structure, e_tot)
                return {"formation_energy": float(e_form), "e_above_hull": float(e_hull)}

            return await asyncio.to_thread(_run)


def build_mace() -> MACEEvaluator:
    return MACEEvaluator(global_hull_cache())
