"""Remote MLIP scoring over HTTP (Modal service in scripts/modal_mlip_server.py).

Duck-types the CHGNetEvaluator interface (``score`` / ``relax_score``) so the
stability envs can swap it in without touching the rubric. The service returns
RAW total energies (eV); formation energy and e_above_hull are computed here
against the same ``MPConvexHullCache`` the local evaluators use, so the hull
reference lives in exactly one place.

Endpoints (set via constructor args or env):
    MATRL_MLIP_SCORE_URL  POST {"cifs": [...]} ->
        {"energies_ev": [float|null, ...], "errors": {"<idx>": msg}}
    MATRL_MLIP_RELAX_URL  POST {"cifs": [...], "steps": int, "fmax": float} ->
        adds {"relaxed_cifs": [str|null, ...]}

Failure convention mirrors chgnet_wrapper: any transport / server / parse
error yields NaN formation_energy / e_above_hull with ``valid: False`` —
score() and relax_score() never raise.

Micro-batching: concurrent ``score`` calls coalesce into one HTTP request via
a drain-queue pattern — no timer; whatever queued while a request was in
flight is flushed as the next batch. ``relax_score`` posts per call (the
server already batch-relaxes within a request).

Transport is aiohttp (already a transitive dep of the project venv), with a
urllib-in-a-thread fallback so the module works even without it.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

from matrl.evaluators.guards import pathological_cell
from matrl.evaluators.mp_convex_hull import MPConvexHullCache, global_hull_cache

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

_NAN = float("nan")


def _nan_result() -> dict[str, Any]:
    return {"formation_energy": _NAN, "e_above_hull": _NAN, "valid": False}


class RemoteMLIPEvaluator:
    """Score/relax structures against a remote MLIP HTTP service."""

    def __init__(
        self,
        score_url: str | None = None,
        relax_url: str | None = None,
        hull_cache: MPConvexHullCache | None = None,
        timeout_s: float | None = None,
        max_batch: int | None = None,
    ) -> None:
        self._score_url = score_url or os.environ.get("MATRL_MLIP_SCORE_URL", "").strip()
        self._relax_url = relax_url or os.environ.get("MATRL_MLIP_RELAX_URL", "").strip()
        if not self._score_url:
            raise ValueError(
                "RemoteMLIPEvaluator needs a score URL: pass score_url= or set "
                "MATRL_MLIP_SCORE_URL"
            )
        self._hull = hull_cache  # lazy: global_hull_cache() on first use
        self._timeout_s = timeout_s if timeout_s is not None else float(
            os.environ.get("MATRL_MLIP_TIMEOUT_S", "3600")
        )
        self._max_batch = max_batch if max_batch is not None else int(
            os.environ.get("MATRL_MLIP_MAX_BATCH", "256")
        )
        # Micro-batch state: pending (cif, future) pairs + the single drainer.
        self._pending: list[tuple[str, asyncio.Future]] = []
        self._flush_task: asyncio.Task | None = None
        self._session: Any = None  # aiohttp.ClientSession, lazily created

    # -- hull ----------------------------------------------------------------

    def _hull_cache(self) -> MPConvexHullCache:
        if self._hull is None:
            self._hull = global_hull_cache()
        return self._hull

    def _score_total(self, structure: "Structure", e_tot: float) -> dict[str, Any]:
        hull = self._hull_cache()
        e_form = hull.formation_energy_per_atom(structure, e_tot)
        e_hull = hull.e_above_hull(structure, e_tot)
        ok = not (e_form != e_form or e_hull != e_hull)
        return {
            "formation_energy": float(e_form),
            "e_above_hull": float(e_hull),
            "valid": ok,
        }

    # -- transport -----------------------------------------------------------

    async def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON, return parsed JSON. Raises on transport/HTTP errors;
        callers convert failures to the NaN/invalid convention. Tests
        monkeypatch this method."""
        try:
            import aiohttp
        except ImportError:
            return await asyncio.to_thread(self._post_urllib, url, payload)
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self._timeout_s)
            )
        async with self._session.post(url, json=payload) as resp:
            resp.raise_for_status()
            return await resp.json()

    def _post_urllib(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        import json
        import urllib.request

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:  # noqa: S310
            return json.loads(resp.read().decode())

    async def aclose(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    # -- micro-batched score --------------------------------------------------

    def _ensure_flusher(self) -> None:
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.get_running_loop().create_task(
                self._flush_loop()
            )

    async def _flush_loop(self) -> None:
        """Drain the pending queue in batches. Anything enqueued while a
        request is in flight goes out in the next batch — no timers."""
        while self._pending:
            batch = self._pending[: self._max_batch]
            del self._pending[: len(batch)]
            energies: list[Any]
            try:
                resp = await self._post(
                    self._score_url, {"cifs": [cif for cif, _ in batch]}
                )
                energies = resp.get("energies_ev") or []
                errors = resp.get("errors") or {}
                if errors:
                    logger.warning("remote MLIP score errors: %s", errors)
            except Exception as e:  # noqa: BLE001 — resolve futures, never leak
                logger.warning("remote MLIP score request failed: %s", e)
                energies = []
            for i, (_, fut) in enumerate(batch):
                if not fut.done():
                    fut.set_result(energies[i] if i < len(energies) else None)

    async def score(self, structure: "Structure") -> dict[str, Any]:
        if pathological_cell(structure):
            return _nan_result()
        try:
            cif = structure.to(fmt="cif")
        except Exception as e:  # noqa: BLE001
            logger.warning("CIF serialization failed: %s", e)
            return _nan_result()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending.append((cif, fut))
        self._ensure_flusher()
        e_tot = await fut
        if e_tot is None:
            return _nan_result()
        try:
            e_tot = float(e_tot)
        except (TypeError, ValueError):
            return _nan_result()
        if e_tot != e_tot:  # NaN from server
            return _nan_result()
        try:
            return self._score_total(structure, e_tot)
        except Exception as e:  # noqa: BLE001
            logger.warning("hull scoring failed: %s", e)
            return _nan_result()

    # -- relax ---------------------------------------------------------------

    async def relax_score(
        self, structure: "Structure", steps: int = 20, fmax: float = 0.1
    ) -> dict[str, Any]:
        nan = {**_nan_result(), "relaxed_structure": structure}
        if pathological_cell(structure):
            return nan
        if not self._relax_url:
            logger.warning(
                "relax_score called but no relax URL (MATRL_MLIP_RELAX_URL) set"
            )
            return nan
        try:
            cif = structure.to(fmt="cif")
        except Exception as e:  # noqa: BLE001
            logger.warning("CIF serialization failed: %s", e)
            return nan
        try:
            resp = await self._post(
                self._relax_url,
                {"cifs": [cif], "steps": int(steps), "fmax": float(fmax)},
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("remote MLIP relax request failed: %s", e)
            return nan
        energies = resp.get("energies_ev") or [None]
        relaxed_cifs = resp.get("relaxed_cifs") or [None]
        e_tot = energies[0] if energies else None
        if e_tot is None:
            errors = resp.get("errors") or {}
            if errors:
                logger.warning("remote MLIP relax errors: %s", errors)
            return nan
        relaxed = structure
        rcif = relaxed_cifs[0] if relaxed_cifs else None
        if rcif:
            try:
                from pymatgen.core import Structure as _S

                relaxed = _S.from_str(rcif, fmt="cif")
            except Exception as e:  # noqa: BLE001
                # Energy is still for the relaxed geometry; composition (all
                # the hull needs) is unchanged, so fall back to the input cell.
                logger.warning("relaxed CIF parse failed, keeping input cell: %s", e)
                relaxed = structure
        try:
            e_tot = float(e_tot)
            if e_tot != e_tot:
                return {**nan, "relaxed_structure": relaxed}
            return {**self._score_total(relaxed, e_tot), "relaxed_structure": relaxed}
        except Exception as e:  # noqa: BLE001
            logger.warning("hull scoring failed: %s", e)
            return {**nan, "relaxed_structure": relaxed}


def build_remote_mlip() -> RemoteMLIPEvaluator:
    """Factory mirroring ``build_chgnet``: URLs from env, shared hull cache."""
    return RemoteMLIPEvaluator(hull_cache=global_hull_cache())
