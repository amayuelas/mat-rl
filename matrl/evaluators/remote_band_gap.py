"""Band-gap client: the predictor runs in its own process, over HTTP.

This is what makes `predict_band_gap` usable in a real training env. The
band-gap head sits on a MatterSim backbone, MatterSim requires ``e3nn>=0.5``,
and mace-torch pins ``e3nn==0.4.4`` — irreconcilable in one interpreter, and a
non-issue across a socket. Same split the MLIP fleet already uses
(scripts/local_mlip_server.py + RemoteMLIPEvaluator); serve it with
scripts/band_gap_server.py and point ``MATRL_BAND_GAP_URL`` at it.

Duck-types the local ``BandGapEvaluator``: one ``async score(structure)``
returning ``{"band_gap_ev": float}``, so the tool layer cannot tell them apart.
"""

from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT_S = 120.0
# Requests that arrive while one is in flight go out together. A rollout batch
# has many agents calling the tool at once and the model is far faster than the
# round trip, so this is most of the throughput.
DEFAULT_MAX_BATCH = 32


def health_url_for(band_gap_url: str) -> str:
    base = band_gap_url.rstrip("/")
    if base.endswith("/band_gap"):
        base = base[: -len("/band_gap")]
    return f"{base}/health"


class RemoteBandGapEvaluator:
    """Calls a band-gap server; raises on failure so a call is refunded."""

    def __init__(
        self,
        url: str | None = None,
        *,
        timeout_s: float | None = None,
        max_batch: int | None = None,
    ) -> None:
        self._url = (url or os.environ.get("MATRL_BAND_GAP_URL", "")).strip()
        if not self._url:
            raise ValueError(
                "RemoteBandGapEvaluator needs a URL: pass url= or set "
                "MATRL_BAND_GAP_URL (e.g. http://127.0.0.1:8306/band_gap)"
            )
        self._timeout_s = float(
            timeout_s
            if timeout_s is not None
            else os.environ.get("MATRL_BAND_GAP_TIMEOUT_S", DEFAULT_TIMEOUT_S)
        )
        self._max_batch = int(
            max_batch
            if max_batch is not None
            else os.environ.get("MATRL_BAND_GAP_MAX_BATCH", DEFAULT_MAX_BATCH)
        )
        self.backend: str | None = None
        self._session: Any = None
        self._pending: list[tuple[str, asyncio.Future]] = []
        self._flush_task: asyncio.Task | None = None

    # -- transport -----------------------------------------------------------

    async def _post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        """POST JSON, return parsed JSON. Tests monkeypatch this method."""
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

    def check_server(self, timeout_s: float = 30.0) -> str:
        """Probe /health at build time, so a missing server fails the launch.

        Without this the first tool call of the first rollout discovers it,
        which reads like a model failure rather than a deployment one.
        """
        import json
        import urllib.request

        url = health_url_for(self._url)
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
        if not payload.get("ready"):
            raise RuntimeError(f"band-gap server at {url} is not ready: {payload!r}")
        self.backend = str(payload.get("backend") or "bandgap")
        return self.backend

    # -- micro-batched scoring ------------------------------------------------

    def _ensure_flusher(self) -> None:
        if self._flush_task is None or self._flush_task.done():
            self._flush_task = asyncio.get_running_loop().create_task(self._flush())

    async def _flush(self) -> None:
        """Drain the pending queue in batches; no timers.

        Anything enqueued while a request is in flight goes out in the next
        batch — same shape as RemoteMLIPEvaluator's score flusher.
        """
        while self._pending:
            batch = self._pending[: self._max_batch]
            del self._pending[: len(batch)]
            try:
                resp = await self._post(self._url, {"cifs": [c for c, _ in batch]})
                served = resp.get("backend")
                if served:
                    self.backend = str(served)
                gaps = resp.get("band_gaps_ev") or []
                errors = resp.get("errors") or {}
            except Exception as e:  # noqa: BLE001 — resolve futures, never leak
                logger.warning("band-gap request failed: %s", e)
                gaps, errors = [], {"__batch__": str(e)}
            for i, (_, fut) in enumerate(batch):
                if fut.done():
                    continue
                value = gaps[i] if i < len(gaps) else None
                if value is None:
                    error = errors.get(str(i)) or errors.get("__batch__") or "no value"
                    fut.set_exception(RuntimeError(f"band-gap server: {error}"))
                else:
                    fut.set_result(float(value))

    async def score(self, structure: "Structure") -> dict[str, float]:
        cif = structure.to(fmt="cif")
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending.append((cif, fut))
        self._ensure_flusher()
        return {"band_gap_ev": await fut}


def build_band_gap_evaluator(device: str | None = None) -> Any:
    """Remote band-gap server when ``MATRL_BAND_GAP_URL`` is set, else in-process.

    Prefer the server: in-process needs MatterSim installed alongside the
    training stack, which its e3nn pin makes impossible wherever mace-torch is
    present.
    """
    url = os.environ.get("MATRL_BAND_GAP_URL", "").strip()
    if url:
        evaluator = RemoteBandGapEvaluator(url)
        backend = evaluator.check_server()
        print(f"[matrl env] band-gap tool: remote {backend} at {url}", flush=True)
        return evaluator

    from matrl.evaluators.mattersim_properties import BandGapEvaluator, _device

    checkpoint = (
        os.environ.get("MATRL_BAND_GAP_MODEL_PATH", "").strip()
        or str(_bundled_checkpoint())
    )
    print(
        "[matrl env] band-gap tool: in-process MatterSim "
        f"({checkpoint}) — set MATRL_BAND_GAP_URL to serve it out of process",
        flush=True,
    )
    return BandGapEvaluator(checkpoint, device or _device())


def _bundled_checkpoint():
    from pathlib import Path

    return Path(__file__).resolve().parents[2] / "weights" / "band_gap.pt"
