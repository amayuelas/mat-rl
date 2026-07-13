"""Async CHGNet scoring: single-point ``score`` + few-step ``relax_score``."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

from matrl.evaluators.guards import pathological_cell, recover_cuda_after
from matrl.evaluators.mp_convex_hull import MPConvexHullCache, global_hull_cache

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)


def _chgnet_total_energy(model: Any, structure: "Structure") -> tuple[float, bool]:
    try:
        out = model.predict_structure(structure)
    except Exception as e:
        logger.warning("CHGNet predict_structure failed: %s", e)
        from matrl.evaluators.guards import recover_cuda_after

        recover_cuda_after(e)
        return 0.0, False
    # Dict-like prediction
    if isinstance(out, dict):
        e = out.get("e")
    else:
        e = getattr(out, "e", None)
    if e is None:
        logger.warning("CHGNet output missing energy: %s", type(out))
        return 0.0, False
    import numpy as np

    arr = np.asarray(e, dtype=float).ravel()
    # CHGNet's `predict_structure` returns 'e' as energy PER ATOM (in eV/atom),
    # not total. Multiplying by n_sites recovers the total energy that
    # `pymatgen.PhaseDiagram` / `ComputedStructureEntry` expects. If a future
    # CHGNet version emits per-site arrays (one entry per atom), `arr.sum()`
    # is already the total — handled below.
    if arr.size == 1:
        return float(arr[0]) * len(structure), True
    if arr.size == len(structure):
        return float(arr.sum()), True
    return float(arr.sum()), True


class CHGNetEvaluator:
    """Async wrapper around CHGNet for single-point energy evaluation."""

    def __init__(self, hull_cache: MPConvexHullCache | None = None) -> None:
        from chgnet.model.model import CHGNet

        # Mirror MACE_DEVICE: lets orchestrator-side scoring run on CPU so it
        # never competes with trainer/inference GPUs (CHGNet.load defaults to
        # cuda when available).
        device = os.environ.get("CHGNET_DEVICE")
        self._model = CHGNet.load(use_device=device) if device else CHGNet.load()
        self._hull = hull_cache or global_hull_cache()
        self._async_lock = asyncio.Lock()
        self._opt = None  # lazy StructOptimizer (reuses self._model)

    def _optimizer(self):
        if self._opt is None:
            from chgnet.model import StructOptimizer

            self._opt = StructOptimizer(model=self._model)
        return self._opt

    def _score_total(self, structure: "Structure", e_tot: float) -> dict[str, Any]:
        e_form = self._hull.formation_energy_per_atom(structure, e_tot)
        e_hull = self._hull.e_above_hull(structure, e_tot)
        ok = not (e_form != e_form or e_hull != e_hull)
        return {
            "formation_energy": float(e_form),
            "e_above_hull": float(e_hull),
            "valid": ok,
        }

    async def relax_score(
        self, structure: "Structure", steps: int = 20, fmax: float = 0.1
    ) -> dict[str, Any]:
        """Relax ``steps`` of CHGNet geometry optimization, then score the
        relaxed structure. Returns the same keys as ``score`` plus
        ``relaxed_structure``. Field-standard (PLaID++-style) stability signal.
        """
        async with self._async_lock:

            def _run() -> dict[str, Any]:
                nan = {"formation_energy": float("nan"), "e_above_hull": float("nan"),
                       "valid": False, "relaxed_structure": structure}
                if pathological_cell(structure):
                    return nan
                try:
                    res = self._optimizer().relax(
                        structure, fmax=fmax, steps=steps, verbose=False
                    )
                    relaxed = res["final_structure"]
                except Exception as e:
                    logger.warning("CHGNet relax failed: %s", e)
                    recover_cuda_after(e)
                    return nan
                e_tot, valid = _chgnet_total_energy(self._model, relaxed)
                if not valid:
                    return {**nan, "relaxed_structure": relaxed}
                return {**self._score_total(relaxed, e_tot), "relaxed_structure": relaxed}

            return await asyncio.to_thread(_run)

    async def score(self, structure: "Structure") -> dict[str, Any]:
        async with self._async_lock:

            def _run() -> dict[str, Any]:
                if pathological_cell(structure):
                    return {
                        "formation_energy": float("nan"),
                        "e_above_hull": float("nan"),
                        "valid": False,
                    }
                e_tot, valid = _chgnet_total_energy(self._model, structure)
                if not valid:
                    return {
                        "formation_energy": float("nan"),
                        "e_above_hull": float("nan"),
                        "valid": False,
                    }
                e_form = self._hull.formation_energy_per_atom(structure, e_tot)
                e_hull = self._hull.e_above_hull(structure, e_tot)
                ok = not (e_form != e_form or e_hull != e_hull)
                return {
                    "formation_energy": float(e_form),
                    "e_above_hull": float(e_hull),
                    "valid": ok,
                }

            return await asyncio.to_thread(_run)


def build_chgnet() -> CHGNetEvaluator:
    return CHGNetEvaluator(global_hull_cache())
