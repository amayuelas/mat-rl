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

Backend pinning: matrl's policy is to train the reward against **equflashv2**
and judge with held-out models (orb-mpa / eqv3 / esen). Set
``MATRL_MLIP_EXPECT_BACKEND=equflashv2`` and ``build_remote_mlip`` checks the
server's ``/health`` at construction, raising if a different model is serving
that port — a stale judge server on the reward port would otherwise train the
policy against the wrong energy model, silently and expensively. Responses are
also checked per request (logged once, never raised, to keep the never-raise
scoring contract).

Timing: every request records its wall span and the server's own ``wall_s``;
``timing_stats()`` returns the accumulated view so an RL run or an eval pass
can report what the MLIP cost without external profiling. Note that scoring is
concurrent — see ``timing_stats`` for why summed in-flight time is not elapsed
time, and which number to quote.

Failure convention mirrors chgnet_wrapper: any transport / server / parse
error yields NaN formation_energy / e_above_hull with ``valid: False`` —
score() and relax_score() never raise.

Micro-batching: concurrent ``score`` and ``relax_score`` calls coalesce into
HTTP requests via drain queues — no timer; whatever queued while a request is
in flight is flushed as the next batch. Relaxations are grouped by identical
``(steps, fmax)`` settings so every structure in a request has one optimizer
configuration. The service can only batch structures that arrive together in
one request; it cannot coalesce independent HTTP requests itself.

Transport is aiohttp (already a transitive dep of the project venv), with a
urllib-in-a-thread fallback so the module works even without it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import TYPE_CHECKING, Any

from matrl.evaluators.guards import pathological_cell
from matrl.evaluators.mp_convex_hull import MPConvexHullCache, global_hull_cache

if TYPE_CHECKING:
    from pymatgen.core import Structure

logger = logging.getLogger(__name__)

# Fallback relaxation depth for callers that pass neither steps nor fmax. The
# reward path sets these explicitly from matrl.rubrics.stability; these only
# cover direct/ad-hoc calls. Kept in sync with the same env vars so a single
# export changes every path. See stability.RELAX_STEPS for why the default is
# the short protocol rather than full PLaID (500/0.02): relax is served one
# structure at a time, making the deep protocol ~7x slower end to end.
_DEFAULT_RELAX_STEPS = int(os.environ.get("MATRL_RELAX_STEPS", "20"))
_DEFAULT_RELAX_FMAX = float(os.environ.get("MATRL_RELAX_FMAX", "0.1"))

_NAN = float("nan")


def _nan_result() -> dict[str, Any]:
    return {"formation_energy": _NAN, "e_above_hull": _NAN, "valid": False}


def health_url_for(score_url: str) -> str:
    """/health URL implied by a /score URL (both server flavors expose it)."""
    base = score_url.rstrip("/")
    for suffix in ("/score", "/relax"):
        if base.endswith(suffix):
            return base[: -len(suffix)] + "/health"
    return base + "/health"


def probe_backend(score_url: str, timeout_s: float = 30.0) -> str:
    """Blocking probe -> the backend name the server is actually serving.

    Tries ``GET /health`` first (the local FastAPI server); falls back to an
    empty ``POST /score`` — which every backend answers with its ``backend``
    field and no compute — so the probe also works against Modal deployments,
    where each endpoint is its own hostname and there is no /health route.
    Raises RuntimeError if neither route yields a name.
    """
    import json
    import urllib.request

    health = health_url_for(score_url)
    errors = []
    try:
        with urllib.request.urlopen(health, timeout=timeout_s) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
        backend = str(payload.get("backend") or "").strip()
        if backend:
            return backend
        errors.append(f"{health}: no 'backend' field in {payload!r}")
    except Exception as e:  # noqa: BLE001 — fall through to the POST probe
        errors.append(f"{health}: {e}")

    try:
        req = urllib.request.Request(
            score_url,
            data=json.dumps({"cifs": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
        backend = str(payload.get("backend") or "").strip()
        if backend:
            return backend
        errors.append(f"{score_url}: no 'backend' field in {payload!r}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"{score_url}: {e}")

    raise RuntimeError(
        "could not determine the served MLIP backend — " + "; ".join(errors)
    )


class RemoteMLIPEvaluator:
    """Score/relax structures against a remote MLIP HTTP service."""

    def __init__(
        self,
        score_url: str | None = None,
        relax_url: str | None = None,
        hull_cache: MPConvexHullCache | None = None,
        timeout_s: float | None = None,
        max_batch: int | None = None,
        relax_max_batch: int | None = None,
        expect_backend: str | None = None,
    ) -> None:
        self._score_url = score_url or os.environ.get("MATRL_MLIP_SCORE_URL", "").strip()
        # MATRL_MLIP_RELAX_URL accepts a COMMA-SEPARATED list of replicas.
        # RL is reward-bound: an ST step is 64x8=512 rollouts x ~1 relax, an MT
        # step 8x8=64 x ~3.6. At the measured ~6s serial that is ~51 min/step
        # (ST) and ~23 min/step (MT) against ONE server — the training GPUs
        # would idle for days. N replicas divide that ~N-fold.
        self._relax_url = relax_url or os.environ.get("MATRL_MLIP_RELAX_URL", "").strip()
        self._relax_urls = [u.strip() for u in self._relax_url.split(",") if u.strip()]
        # Concurrent relax requests PER replica. The server-side dispatcher
        # batches whatever is in flight, so this is the knob that decides batch
        # size: too low and batches stay tiny, too high and nothing improves
        # once the autobatcher's memory scaler caps the physical batch (~39 on
        # a 40GB A100). 32 comfortably saturates that without unbounded fan-out.
        self._relax_inflight = max(1, int(
            os.environ.get("MATRL_MLIP_RELAX_INFLIGHT", "32")
        ))
        # Survive a poison-guard restart (~3.5min: kill, reload, capacity probe)
        # instead of scoring every in-flight structure as a non-discovery.
        self._relax_retries = max(0, int(
            os.environ.get("MATRL_MLIP_RELAX_RETRIES", "4")
        ))
        self._relax_retry_backoff_s = float(
            os.environ.get("MATRL_MLIP_RELAX_RETRY_BACKOFF_S", "20")
        )
        if self._relax_urls:
            self._relax_url = self._relax_urls[0]   # back-compat for single-URL callers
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
        # This bounds the finite work list sent to TorchSim, not the GPU's
        # simultaneous working set. InFlightAutoBatcher subdivides this list
        # by its memory scaler and hot-swaps structures as they converge.
        #
        # DEFAULT 1 — deliberately not batched, pending verification on this
        # cluster. The server's batched relax triggers `CUDA error:
        # device-side assert triggered` on HETEROGENEOUS batches: 20
        # multi-turn cells spanning natoms 2..40 all relax fine one at a time
        # but fail as a batch, while a batch of 8 identical cells is fine —
        # which is why a naive benchmark misses it. The failure is not
        # contained: the assert corrupts the process CUDA context, so the
        # server's own serial-ASE fallback fails too and every later request
        # on that process fails until restart. One bad batch cost 3490
        # structures in a judging pass and reported stable=0 on all four MT
        # tracks whose cells were individually at 0.0007-0.02 eV/atom.
        #
        # Batching was never where the win came from anyway: coalescing helps
        # because the drain queue keeps ONE relax request in flight (an ~18x
        # concurrency penalty otherwise), and observed batch sizes were 2-3.
        #
        # The InFlightAutoBatcher + split-retry/per-member isolation added
        # upstream is intended to fix exactly this, but note that
        # torch.cuda.empty_cache() does not clear a sticky device-side
        # assert. Raise MATRL_MLIP_RELAX_MAX_BATCH (upstream's default was
        # 512) only once that path is verified on mixed-size cells here.
        self._relax_max_batch = (
            relax_max_batch
            if relax_max_batch is not None
            else int(os.environ.get("MATRL_MLIP_RELAX_MAX_BATCH", "1"))
        )
        self.expect_backend = (
            expect_backend
            if expect_backend is not None
            else os.environ.get("MATRL_MLIP_EXPECT_BACKEND", "").strip()
        ) or None
        # Backend name as reported by the server (from /health or responses).
        self.backend: str | None = None
        self._backend_warned = False
        # Micro-batch state: pending calls + one drainer per endpoint. The
        # relax queue is keyed by optimizer settings because one /relax payload
        # has a single steps/fmax pair for every CIF it contains.
        self._score_pending: list[tuple[str, asyncio.Future]] = []
        self._score_flush_task: asyncio.Task | None = None
        self._relax_pending: dict[
            tuple[int, float], list[tuple[str, asyncio.Future]]
        ] = {}
        self._relax_flush_tasks: list[asyncio.Task] = []
        self._session: Any = None  # aiohttp.ClientSession, lazily created
        self._timing: dict[str, dict[str, float]] = {}

    # -- identity ------------------------------------------------------------

    def check_backend(self, timeout_s: float = 30.0) -> str:
        """Verify the live server serves ``expect_backend``; return its name.

        Raises RuntimeError on mismatch or if /health is unreachable. Called at
        construction by ``build_remote_mlip`` when MATRL_MLIP_EXPECT_BACKEND is
        set, so a misrouted reward server fails the launch instead of quietly
        training against the wrong model.
        """
        served = probe_backend(self._score_url, timeout_s=timeout_s)
        self.backend = served
        if self.expect_backend and served != self.expect_backend:
            raise RuntimeError(
                f"MLIP backend mismatch at {health_url_for(self._score_url)}: "
                f"expected {self.expect_backend!r}, server is serving "
                f"{served!r}. Point MATRL_MLIP_SCORE_URL at the "
                f"{self.expect_backend} server (scripts/run_mlip_servers.sh "
                f"prints the per-backend ports) or clear "
                f"MATRL_MLIP_EXPECT_BACKEND."
            )
        return served

    def _note_backend(self, resp: dict[str, Any]) -> None:
        """Record/verify the backend named in a response payload."""
        served = resp.get("backend")
        if not served:
            return
        self.backend = str(served)
        if (
            self.expect_backend
            and self.backend != self.expect_backend
            and not self._backend_warned
        ):
            self._backend_warned = True
            logger.error(
                "MLIP backend mismatch: expected %s, server at %s is serving "
                "%s — scores are NOT from the configured model",
                self.expect_backend, self._score_url, self.backend,
            )

    # -- timing --------------------------------------------------------------

    def _record(
        self, endpoint: str, n_structs: int, t0: float, resp: dict[str, Any] | None
    ) -> None:
        t1 = time.perf_counter()
        b = self._timing.setdefault(
            endpoint,
            {"requests": 0.0, "structures": 0.0, "failed_requests": 0.0,
             "inflight_s": 0.0, "server_s": 0.0,
             "first_start": t0, "last_end": t1},
        )
        b["requests"] += 1
        b["structures"] += n_structs
        b["inflight_s"] += t1 - t0
        # Wall span of the whole endpoint's traffic: requests issued
        # concurrently overlap, so summed in-flight time is NOT elapsed time.
        b["first_start"] = min(b["first_start"], t0)
        b["last_end"] = max(b["last_end"], t1)
        if resp is None:
            b["failed_requests"] += 1
        else:
            try:
                b["server_s"] += float(resp.get("wall_s") or 0.0)
            except (TypeError, ValueError):
                pass

    def timing_stats(self) -> dict[str, Any]:
        """Accumulated cost of this evaluator.

        Three different seconds, deliberately kept apart:

        ``server_s``     the model's own compute, as reported by the service.
                         Sums correctly — this is the GPU cost.
        ``wall_span_s``  first request issued to last response received. With
                         concurrent scoring this is the elapsed time a caller
                         actually waits, and the honest denominator for
                         throughput.
        ``inflight_s``   sum of per-request waits. Requests issued in parallel
                         overlap, so this OVERCOUNTS elapsed time (N
                         simultaneous 25 s waits are 25 s, not N*25 s). Useful
                         only as a queueing-pressure signal: inflight_s much
                         greater than wall_span_s means requests are stacking
                         up behind the server.
        """
        out: dict[str, Any] = {"backend": self.backend, "endpoints": {}}
        total_server = total_span = 0.0
        for name, b in self._timing.items():
            n = b["structures"]
            span = max(b["last_end"] - b["first_start"], 0.0)
            out["endpoints"][name] = {
                "requests": int(b["requests"]),
                "failed_requests": int(b["failed_requests"]),
                "structures": int(n),
                "server_s": round(b["server_s"], 3),
                "wall_span_s": round(span, 3),
                "inflight_s": round(b["inflight_s"], 3),
                "server_s_per_structure": round(b["server_s"] / n, 4) if n else None,
                "wall_s_per_structure": round(span / n, 4) if n else None,
                "structures_per_s": round(n / span, 3) if span > 0 else None,
                "mean_concurrency": (
                    round(b["inflight_s"] / span, 2) if span > 0 else None
                ),
            }
            total_server += b["server_s"]
            total_span += span
        out["total_server_s"] = round(total_server, 3)
        out["total_wall_span_s"] = round(total_span, 3)
        return out

    # -- hull ----------------------------------------------------------------

    def _hull_cache(self) -> MPConvexHullCache:
        if self._hull is None:
            self._hull = global_hull_cache()
        return self._hull

    def _score_total(self, structure: "Structure", e_tot: float) -> dict[str, Any]:
        hull = self._hull_cache()
        if hasattr(hull, "score"):
            e_form, e_hull = hull.score(structure, e_tot)
        else:  # lightweight test/third-party hull implementations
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

    def _ensure_score_flusher(self) -> None:
        if self._score_flush_task is None or self._score_flush_task.done():
            self._score_flush_task = asyncio.get_running_loop().create_task(
                self._flush_score_loop()
            )

    async def _flush_score_loop(self) -> None:
        """Drain the pending queue in batches. Anything enqueued while a
        request is in flight goes out in the next batch — no timers."""
        while self._score_pending:
            batch = self._score_pending[: self._max_batch]
            del self._score_pending[: len(batch)]
            energies: list[Any]
            t0 = time.perf_counter()
            try:
                resp = await self._post(
                    self._score_url, {"cifs": [cif for cif, _ in batch]}
                )
                self._note_backend(resp)
                self._record("score", len(batch), t0, resp)
                energies = resp.get("energies_ev") or []
                errors = resp.get("errors") or {}
                if errors:
                    logger.warning("remote MLIP score errors: %s", errors)
            except Exception as e:  # noqa: BLE001 — resolve futures, never leak
                self._record("score", len(batch), t0, None)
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
        self._score_pending.append((cif, fut))
        self._ensure_score_flusher()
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

    def _ensure_relax_flusher(self) -> None:
        """Run ONE flusher per relax replica.

        A single flusher was correct when there was one server: concurrent
        requests to the SAME process cost ~18x (measured equflashv2/A100 — one
        relax alone 1.78s, four concurrent 23.8s each), because a relax is a
        Python loop over many small CUDA launches and is acutely GIL-bound.

        That measurement is now stale in BOTH of its premises. The server grew a
        `_RelaxDispatcher` (mlip_service_core) that coalesces requests from every
        client into one physical GPU batch, and `local_mlip_server` no longer
        wraps /relax in a process-wide lock. Concurrent requests are now BATCHED
        rather than thrashing — measured 2026-08-07 on equflashv2/A100 with 48
        heterogeneous cells (natoms 2-38):

            serial (1 in flight)     13.1 structures/min
            48 concurrent           182   structures/min
            256 concurrent          240   structures/min   <- plateau

        ~18x, all 432 relaxations successful, batches of up to 39 (the
        InFlightAutoBatcher's memory scaler on a 40GB card, not the request cap).

        So the client runs MATRL_MLIP_RELAX_INFLIGHT flushers per replica and
        lets the server coalesce. Set it to 1 to restore the old serialized
        behaviour against a server without a dispatcher.
        """
        loop = asyncio.get_running_loop()
        alive = [t for t in self._relax_flush_tasks if not t.done()]
        want = [u for u in self._relax_urls for _ in range(self._relax_inflight)]
        for url in want[len(alive):]:
            alive.append(loop.create_task(self._flush_relax_loop(url)))
        self._relax_flush_tasks = alive

    async def _flush_relax_loop(self, url: str) -> None:
        """Coalesce relax calls with matching optimizer settings.

        One task per replica issues /relax requests, so a given server never
        has two optimizations competing. Calls arriving while a request is in
        flight go out in the next bounded batch — on whichever replica frees
        up first.
        """
        while self._relax_pending:
            settings = next(iter(self._relax_pending))
            pending = self._relax_pending[settings]
            batch = pending[: self._relax_max_batch]
            del pending[: len(batch)]
            if not pending:
                del self._relax_pending[settings]

            steps, fmax = settings
            t0 = time.perf_counter()
            energies: list[Any] = []
            relaxed_cifs: list[Any] = []
            errors: dict[str, Any] = {}
            try:
                # RETRY across a server restart. A failed relax used to resolve
                # to None, which sun_from_eval scores as "not stable" -- so a
                # ~4min poison-guard restart silently converted hundreds of
                # structures into non-discoveries and produced a file that
                # looked like a legitimately poor result. Measured 2026-08-10:
                # reference_st_id failed 674/738 requests and reported 42 novel;
                # the same rollouts re-judged cleanly gave 287.
                # A dead socket fails instantly, so without a backoff 32-way
                # concurrency burns the whole queue during one restart window.
                attempts = max(1, self._relax_retries + 1)
                resp = None
                last_exc: Exception | None = None
                for attempt in range(attempts):
                    try:
                        resp = await self._post(
                            url,
                            {
                                "cifs": [cif for cif, _ in batch],
                                "steps": steps,
                                "fmax": fmax,
                            },
                        )
                        break
                    except Exception as e:  # noqa: BLE001
                        last_exc = e
                        if attempt + 1 >= attempts:
                            raise
                        delay = self._relax_retry_backoff_s * (2**attempt)
                        logger.warning(
                            "remote MLIP relax attempt %d/%d failed (%s); "
                            "retrying in %.0fs",
                            attempt + 1, attempts, e, delay,
                        )
                        await asyncio.sleep(delay)
                if resp is None:  # defensive: loop either breaks or raises
                    raise last_exc or RuntimeError("relax retries exhausted")
                self._note_backend(resp)
                self._record("relax", len(batch), t0, resp)
                energies = resp.get("energies_ev") or []
                relaxed_cifs = resp.get("relaxed_cifs") or []
                errors = resp.get("errors") or {}
                batch_error = errors.get("__batch__")
                if batch_error:
                    logger.warning("remote MLIP relax batch error: %s", batch_error)
            except Exception as e:  # noqa: BLE001 — resolve every future
                self._record("relax", len(batch), t0, None)
                logger.warning("remote MLIP relax request failed: %s", e)

            for i, (_, fut) in enumerate(batch):
                if fut.done():
                    continue
                error = errors.get(str(i))
                if error:
                    logger.warning("remote MLIP relax error: %s", error)
                fut.set_result(
                    (
                        energies[i] if i < len(energies) else None,
                        relaxed_cifs[i] if i < len(relaxed_cifs) else None,
                    )
                )

    async def relax_score(
        self,
        structure: "Structure",
        steps: int = _DEFAULT_RELAX_STEPS,
        fmax: float = _DEFAULT_RELAX_FMAX,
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
        settings = (int(steps), float(fmax))
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._relax_pending.setdefault(settings, []).append((cif, fut))
        self._ensure_relax_flusher()
        e_tot, rcif = await fut
        if e_tot is None:
            return nan
        relaxed = structure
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


def build_reward_engine():
    """The ONE stability reward engine both training envs (single- and
    multi-turn) share — matched-pair runs must never diverge here.

    Selection:
    - ``MATRL_MLIP_SCORE_URL`` set -> remote MLIP service (backend-verified
      against ``MATRL_MLIP_EXPECT_BACKEND`` when that is set).
    - ``MATRL_MLIP_EXPECT_BACKEND`` set WITHOUT a score URL -> RuntimeError.
      The launch clearly intended a pinned remote engine; silently falling
      back to local CHGNet would train the two lineages on different rewards,
      which is exactly the failure this guard exists to prevent.
    - neither -> local CHGNet (historical default).
    """
    url = os.environ.get("MATRL_MLIP_SCORE_URL", "").strip()
    expect = os.environ.get("MATRL_MLIP_EXPECT_BACKEND", "").strip()
    if url:
        ev = build_remote_mlip()
        logger.info("reward engine: remote MLIP backend=%s", ev.backend)
        return ev
    if expect:
        raise RuntimeError(
            f"MATRL_MLIP_EXPECT_BACKEND={expect!r} is set but "
            "MATRL_MLIP_SCORE_URL is empty — refusing to silently fall back "
            "to local CHGNet. Export the score/relax URLs (source "
            "scripts/r3_reward_env.sh) or unset MATRL_MLIP_EXPECT_BACKEND."
        )
    from matrl.evaluators.chgnet_wrapper import build_chgnet

    logger.info("reward engine: local CHGNet (no MATRL_MLIP_SCORE_URL)")
    return build_chgnet()


def build_remote_mlip() -> RemoteMLIPEvaluator:
    """Factory mirroring ``build_chgnet``: URLs from env, shared hull cache.

    When ``MATRL_MLIP_EXPECT_BACKEND`` is set, the served backend is verified
    against it before the evaluator is handed out — a mismatch (or an
    unreachable server) raises here, at launch, rather than producing a run
    scored by the wrong model.
    """
    hull = global_hull_cache()
    # Loading the frozen hull takes tens of seconds. Treat it as environment
    # startup, not latency charged to the first RL reward/tool call.
    hull.phase_diagram()
    ev = RemoteMLIPEvaluator(hull_cache=hull)
    if ev.expect_backend:
        served = ev.check_backend()
        logger.info("remote MLIP backend verified: %s", served)
    return ev
