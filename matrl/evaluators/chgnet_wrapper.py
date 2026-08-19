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


class _Worker:
    """One CHGNet model instance pinned to a device, with a lazy optimizer."""

    def __init__(self, device: str | None) -> None:
        from chgnet.model.model import CHGNet

        self.model = CHGNet.load(use_device=device) if device else CHGNet.load()
        self._opt = None

    def optimizer(self):
        if self._opt is None:
            from chgnet.model import StructOptimizer

            self._opt = StructOptimizer(model=self.model)
        return self._opt


class CHGNetEvaluator:
    """Async wrapper around CHGNet with a parallel worker pool.

    Devices: ``CHGNET_DEVICES`` (comma list, e.g. ``cuda:6,cuda:7``) or the
    legacy single ``CHGNET_DEVICE``; ``CHGNET_WORKERS_PER_DEVICE`` (default 1)
    replicates workers on each device — CHGNet is small (~50 MB) and the
    pathological-cell guard caps graph memory, so 2-3 workers share a 40 GB
    GPU comfortably, overlapping Python graph construction with kernels.
    Timing-only: per-structure results are identical to the serial evaluator;
    only concurrency changes. Default (no env) = 1 worker = old behavior.
    """

    backend = "chgnet"

    def __init__(self, hull_cache: MPConvexHullCache | None = None) -> None:
        devices_env = os.environ.get("CHGNET_DEVICES", "").strip()
        if devices_env:
            devices = [d.strip() for d in devices_env.split(",") if d.strip()]
        else:
            single = os.environ.get("CHGNET_DEVICE")
            devices = [single]  # None -> CHGNet default
        per_dev = max(1, int(os.environ.get("CHGNET_WORKERS_PER_DEVICE", "1")))
        self._workers: asyncio.Queue[_Worker] = asyncio.Queue()
        n = 0
        for d in devices:
            for _ in range(per_dev):
                self._workers.put_nowait(_Worker(d))
                n += 1
        if n > 1:
            logger.info("CHGNet pool: %d workers on %s", n, devices)
        self._hull = hull_cache or global_hull_cache()

    def _score_total(self, structure: "Structure", e_tot: float) -> dict[str, Any]:
        if hasattr(self._hull, "score"):
            e_form, e_hull = self._hull.score(structure, e_tot)
        else:
            e_form = self._hull.formation_energy_per_atom(structure, e_tot)
            e_hull = self._hull.e_above_hull(structure, e_tot)
        ok = not (e_form != e_form or e_hull != e_hull)
        return {
            "formation_energy": float(e_form),
            "e_above_hull": float(e_hull),
            "valid": ok,
        }

    async def total_energies(
        self, structures: list["Structure"]
    ) -> list[float | None]:
        """Raw CHGNet total energies (eV), index-aligned with ``structures``.

        Mirrors ``RemoteMLIPEvaluator.total_energies`` so the elastic
        (bulk-modulus) workflow can strain a cell with whichever engine
        ``build_reward_engine()`` selected. One worker handles the whole list:
        the strained cells of a single call belong together, and this keeps the
        rest of the pool free for reward traffic.
        """
        worker = await self._workers.get()
        try:

            def _run() -> list[float | None]:
                out: list[float | None] = []
                for structure in structures:
                    if pathological_cell(structure):
                        out.append(None)
                        continue
                    e_tot, ok = _chgnet_total_energy(worker.model, structure)
                    out.append(float(e_tot) if ok else None)
                return out

            return await asyncio.to_thread(_run)
        finally:
            self._workers.put_nowait(worker)

    async def relax_score(
        self, structure: "Structure", steps: int = 20, fmax: float = 0.1
    ) -> dict[str, Any]:
        """Relax ``steps`` of CHGNet geometry optimization, then score the
        relaxed structure. Returns the same keys as ``score`` plus
        ``relaxed_structure``. Field-standard (PLaID++-style) stability signal.
        """
        worker = await self._workers.get()
        try:

            def _run() -> dict[str, Any]:
                nan = {"formation_energy": float("nan"), "e_above_hull": float("nan"),
                       "valid": False, "relaxed_structure": structure}
                if pathological_cell(structure):
                    return nan
                try:
                    res = worker.optimizer().relax(
                        structure, fmax=fmax, steps=steps, verbose=False
                    )
                    relaxed = res["final_structure"]
                except Exception as e:
                    logger.warning("CHGNet relax failed: %s", e)
                    recover_cuda_after(e)
                    return nan
                e_tot, valid = _chgnet_total_energy(worker.model, relaxed)
                if not valid:
                    return {**nan, "relaxed_structure": relaxed}
                return {**self._score_total(relaxed, e_tot), "relaxed_structure": relaxed}

            return await asyncio.to_thread(_run)
        finally:
            self._workers.put_nowait(worker)

    async def score(self, structure: "Structure") -> dict[str, Any]:
        worker = await self._workers.get()
        try:

            def _run() -> dict[str, Any]:
                if pathological_cell(structure):
                    return {
                        "formation_energy": float("nan"),
                        "e_above_hull": float("nan"),
                        "valid": False,
                    }
                e_tot, valid = _chgnet_total_energy(worker.model, structure)
                if not valid:
                    return {
                        "formation_energy": float("nan"),
                        "e_above_hull": float("nan"),
                        "valid": False,
                    }
                return self._score_total(structure, e_tot)

            return await asyncio.to_thread(_run)
        finally:
            self._workers.put_nowait(worker)


def build_chgnet() -> CHGNetEvaluator:
    return CHGNetEvaluator(global_hull_cache())
