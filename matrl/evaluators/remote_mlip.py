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
``(steps, fmax)`` settings. The server then combines compatible requests from
independent clients into one bounded logical work list.

Transport is aiohttp (already a transitive dep of the project venv), with a
urllib-in-a-thread fallback so the module works even without it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import random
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
_CUDA_CONTEXT_POISONED = "cuda_context_poisoned"
_CUDA_STRUCTURE_ERROR = "cuda_structure_error"


def _nan_result(
    *,
    failure_kind: str | None = None,
    error_code: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "formation_energy": _NAN,
        "e_above_hull": _NAN,
        "valid": False,
    }
    if failure_kind:
        result["failure_kind"] = failure_kind
    if error_code:
        result["error_code"] = error_code
    if error:
        result["error"] = error
    return result


def _format_integer_ranges(values: frozenset[int]) -> str:
    """Format an integer set compactly, e.g. ``1-3,5,8-10``."""
    ordered = sorted(values)
    if not ordered:
        return ""
    ranges: list[str] = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value == previous + 1:
            previous = value
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = value
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)

# These are finite HTTP/TorchSim work lists, not GPU-resident batch sizes.
# InFlightAutoBatcher dynamically admits and hot-swaps structures from the
# larger list. ORB currently disables that scheduler; eqv3 is serial.
_AUTOBATCHED_RELAX_BACKENDS = {"equflashv2", "eqv2", "esen"}

_INVALID_STRUCTURE_ERROR_TOKENS = (
    "unsupported element",
    "pathological",
    "min interatomic",
    "n_atoms=",
    "non-finite",
    "volume/atom",
    "prescreen failed",
)


def _default_relax_work_list_max(backend: str | None) -> int:
    return 512 if backend in _AUTOBATCHED_RELAX_BACKENDS else 32


def _invalid_structure_error_code(error: Any) -> str | None:
    """Classify deterministic backend rejections that deserve reward zero."""
    if not error:
        return None
    message = str(error).lower()
    if "unsupported element" in message:
        return "unsupported_element"
    if any(token in message for token in _INVALID_STRUCTURE_ERROR_TOKENS):
        return "invalid_structure"
    return None


def _is_cuda_resource_exhaustion(error: Any) -> bool:
    if not error:
        return False
    message = str(error).lower()
    return (
        "cuda out of memory" in message
        or "cuda error: out of memory" in message
    )


def _is_cuda_poison_error(error: Any) -> bool:
    if not error:
        return False
    message = str(error).lower()
    if any(
        token in message
        for token in (
            "device-side assert",
            "illegal memory access",
            "unspecified launch failure",
            "misaligned address",
            "scattergatherkernel.cu",
            "cublas_status_execution_failed",
        )
    ):
        return True
    return (
        "index out of bounds" in message
        and any(context in message for context in ("cuda", "kernel", ".cu:"))
    )


def _response_is_cuda_poison(response: dict[str, Any]) -> bool:
    return response.get("error_code") == _CUDA_CONTEXT_POISONED or any(
        _is_cuda_poison_error(error)
        for error in (response.get("errors") or {}).values()
    )


def _failure_metadata(
    error: Any,
    *,
    batch_failure: bool,
    response_code: str | None,
    default_code: str,
) -> tuple[str, str]:
    """Keep indexed structure failures separate from service failures."""
    invalid_code = _invalid_structure_error_code(error)
    if invalid_code:
        return "invalid_structure", invalid_code
    if _is_cuda_resource_exhaustion(error):
        return "infrastructure", "resource_exhausted"
    if batch_failure:
        return "infrastructure", response_code or default_code
    return "structure_error", response_code or default_code


class _RetryableMLIPResponse(RuntimeError):
    """A syntactically successful HTTP response whose work should be replayed."""

    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        errors = response.get("errors") or {}
        detail = errors.get("__batch__") or next(iter(errors.values()), None)
        super().__init__(str(detail or response.get("error_code")))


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
    health_explicitly_not_ready = False
    try:
        with urllib.request.urlopen(health, timeout=timeout_s) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
        backend = str(payload.get("backend") or "").strip()
        if backend and payload.get("ready") is not False:
            return backend
        health_explicitly_not_ready = payload.get("ready") is False
        errors.append(f"{health}: server not ready: {payload!r}")
    except Exception as e:  # noqa: BLE001 — fall through to the POST probe
        errors.append(f"{health}: {e}")

    # A real /health endpoint is authoritative. Do not let the identity-only
    # POST fallback override its explicit not-ready state; the fallback exists
    # for Modal deployments where /health itself is unavailable.
    if health_explicitly_not_ready:
        raise RuntimeError(
            "could not determine the served MLIP backend — " + "; ".join(errors)
        )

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
        if backend and not payload.get("retryable"):
            return backend
        errors.append(f"{score_url}: server not ready: {payload!r}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"{score_url}: {e}")

    raise RuntimeError(
        "could not determine the served MLIP backend — " + "; ".join(errors)
    )


def probe_supported_atomic_numbers(
    score_url: str, timeout_s: float = 30.0
) -> frozenset[int] | None:
    """Read the loaded checkpoint's advertised capability from ``/health``.

    ``None`` means the deployment has no health route (for example an older
    Modal endpoint), in which case the server remains the authoritative
    prescreen. A present but malformed capability is a launch error.
    """
    import json
    import urllib.request

    health = health_url_for(score_url)
    try:
        with urllib.request.urlopen(health, timeout=timeout_s) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode())
    except Exception:  # noqa: BLE001 - capability is optional on old servers
        return None
    if payload.get("ready") is False:
        return None
    values = payload.get("supported_atomic_numbers")
    if values is None:
        return None
    try:
        supported = frozenset(int(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"invalid supported_atomic_numbers from {health}: {values!r}"
        ) from exc
    if not supported or any(z < 1 or z > 118 for z in supported):
        raise RuntimeError(
            f"invalid supported_atomic_numbers from {health}: {sorted(supported)}"
        )
    return supported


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
        self.expect_backend = (
            expect_backend
            if expect_backend is not None
            else os.environ.get("MATRL_MLIP_EXPECT_BACKEND", "").strip()
        ) or None
        # Multiple requests let work arriving during a long relaxation reach
        # the server queue. The GPU still has exactly one execution owner.
        self._relax_inflight = max(1, int(
            os.environ.get("MATRL_MLIP_RELAX_INFLIGHT", "4")
        ))
        # Survive a poison-guard restart (~3.5min: kill, reload, capacity probe)
        # instead of scoring every in-flight structure as a non-discovery.
        self._relax_retries = max(0, int(
            os.environ.get("MATRL_MLIP_RELAX_RETRIES", "7")
        ))
        self._relax_retry_backoff_s = float(
            os.environ.get("MATRL_MLIP_RELAX_RETRY_BACKOFF_S", "10")
        )
        self._relax_retry_max_backoff_s = float(
            os.environ.get("MATRL_MLIP_RELAX_RETRY_MAX_BACKOFF_S", "60")
        )
        # Environment workers may be constructed while the poison guard is
        # reloading the model. Wait through that bounded readiness window;
        # backend mismatches still fail immediately once a server responds.
        self._backend_ready_timeout_s = max(0.0, float(
            os.environ.get("MATRL_MLIP_BACKEND_READY_TIMEOUT_S", "360")
        ))
        self._backend_ready_backoff_s = max(0.1, float(
            os.environ.get("MATRL_MLIP_BACKEND_READY_BACKOFF_S", "5")
        ))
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
        # DEADLOCK BOUND. Callers hand their CIF to a flusher task and await a
        # bare Future. If that task ever dies before resolving it — an
        # exception anywhere outside its inner try, e.g. in _failure_metadata
        # or set_result — the future is orphaned and the caller waits FOREVER.
        # It is also silent: self._relax_flush_tasks holds the task, so
        # asyncio never reports "exception was never retrieved". That is what
        # froze the 27B RL run on 2026-09-09 (all rollouts blocked, 8 H200s at
        # 0% for over an hour, nothing in any log). A bounded wait turns that
        # into an ordinary failed reward — which the rubric already handles —
        # and the next enqueue respawns the dead flusher.
        self._future_timeout_s = float(
            os.environ.get("MATRL_MLIP_FUTURE_TIMEOUT_S", "1800")
        )
        # Give autobatched backends the whole bounded backlog so TorchSim can
        # dynamically admit as many systems as fit and hot-swap new ones as
        # structures converge. Non-autobatched/unknown backends stay at 32.
        configured_relax_batch = os.environ.get("MATRL_MLIP_RELAX_MAX_BATCH")
        self._relax_max_batch_configured = (
            relax_max_batch is not None or configured_relax_batch is not None
        )
        self._relax_max_batch = max(1, int(
            relax_max_batch
            if relax_max_batch is not None
            else configured_relax_batch
            if configured_relax_batch is not None
            else _default_relax_work_list_max(self.expect_backend)
        ))
        # Backend name as reported by the server (from /health or responses).
        self.backend: str | None = None
        self._supported_atomic_numbers: frozenset[int] | None = None
        self._backend_warned = False
        # Micro-batch state: pending calls + one drainer per endpoint. The
        # relax queue is keyed by optimizer settings because one /relax payload
        # has a single steps/fmax pair for every CIF it contains.
        self._score_pending: list[tuple[str, asyncio.Future]] = []
        self._score_flush_task: asyncio.Task | None = None
        self._relax_pending: dict[
            tuple[int, float], list[tuple[str, asyncio.Future]]
        ] = {}
        self._relax_flush_tasks: dict[asyncio.Task, str] = {}
        self._session: Any = None  # aiohttp.ClientSession, lazily created
        self._timing: dict[str, dict[str, float]] = {}

    # -- identity ------------------------------------------------------------

    def check_backend(
        self,
        timeout_s: float = 30.0,
        readiness_timeout_s: float | None = None,
    ) -> str:
        """Verify the live server serves ``expect_backend``; return its name.

        A temporarily unreachable/not-ready server is retried within a bounded
        readiness window. A reachable backend mismatch fails immediately.
        Called at construction by ``build_remote_mlip`` when
        MATRL_MLIP_EXPECT_BACKEND is set, so a misrouted reward server fails the
        launch instead of quietly training against the wrong model.
        """
        ready_timeout = (
            self._backend_ready_timeout_s
            if readiness_timeout_s is None
            else max(0.0, readiness_timeout_s)
        )
        deadline = time.monotonic() + ready_timeout
        attempt = 0
        while True:
            try:
                served = probe_backend(self._score_url, timeout_s=timeout_s)
                break
            except RuntimeError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                attempt += 1
                delay = min(self._backend_ready_backoff_s, remaining)
                logger.warning(
                    "MLIP backend not ready (attempt %d): %s; retrying in %.1fs",
                    attempt,
                    exc,
                    delay,
                )
                time.sleep(delay)
        self.backend = served
        self._supported_atomic_numbers = probe_supported_atomic_numbers(
            self._score_url, timeout_s=timeout_s
        )
        if not self._relax_max_batch_configured:
            self._relax_max_batch = _default_relax_work_list_max(served)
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
        served = str(served)
        if self.expect_backend and served != self.expect_backend:
            message = (
                f"MLIP backend mismatch: expected {self.expect_backend!r}, "
                f"server at {self._score_url} is serving {served!r}"
            )
            if not self._backend_warned:
                self._backend_warned = True
                logger.error(message)
            raise RuntimeError(message)
        self.backend = served
        values = resp.get("supported_atomic_numbers")
        if values is not None:
            supported = frozenset(int(value) for value in values)
            if not supported or any(z < 1 or z > 118 for z in supported):
                raise RuntimeError(
                    "MLIP response advertised invalid supported_atomic_numbers: "
                    f"{sorted(supported)}"
                )
            self._supported_atomic_numbers = supported
        if not self._relax_max_batch_configured:
            self._relax_max_batch = _default_relax_work_list_max(self.backend)

    def _structure_capability_error(
        self, structure: "Structure"
    ) -> tuple[str, str] | None:
        """Return a deterministic pre-transport capability failure, if any."""
        backend = self.backend or self.expect_backend
        supported = self._supported_atomic_numbers
        if supported is None:
            return None
        atomic_numbers = {
            int(element.Z)
            for site in structure
            for element in site.species.elements
        }
        bad = sorted(atomic_numbers - supported)
        if not bad:
            return None
        return (
            "unsupported_element",
            f"unsupported element Z={bad} (backend {backend} supports "
            f"Z={_format_integer_ranges(supported)})",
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
            errors: dict[str, Any] = {}
            response_code: str | None = None
            t0 = time.perf_counter()
            try:
                resp = await self._post_with_poison_isolation(
                    self._score_url,
                    {"cifs": [cif for cif, _ in batch]},
                    endpoint="score",
                    retry_responses=True,
                )
                self._note_backend(resp)
                self._record("score", len(batch), t0, resp)
                energies = resp.get("energies_ev") or []
                errors = resp.get("errors") or {}
                response_code = resp.get("error_code")
                if errors:
                    logger.warning("remote MLIP score errors: %s", errors)
            except Exception as e:  # noqa: BLE001 — resolve futures, never leak
                self._record("score", len(batch), t0, None)
                logger.warning("remote MLIP score request failed: %s", e)
                energies = []
                errors = {"__batch__": str(e)}
            for i, (_, fut) in enumerate(batch):
                if not fut.done():
                    indexed_error = errors.get(str(i))
                    batch_error = errors.get("__batch__")
                    error = indexed_error or batch_error
                    failure_kind, error_code = _failure_metadata(
                        error,
                        batch_failure=indexed_error is None,
                        response_code=response_code,
                        default_code="score_failed",
                    )
                    fut.set_result((
                        energies[i] if i < len(energies) else None,
                        error,
                        failure_kind,
                        error_code,
                    ))

    async def score(self, structure: "Structure") -> dict[str, Any]:
        if pathological_cell(structure):
            return _nan_result(
                failure_kind="invalid_structure", error_code="pathological_cell"
            )
        capability_error = self._structure_capability_error(structure)
        if capability_error:
            code, message = capability_error
            return _nan_result(
                failure_kind="invalid_structure", error_code=code, error=message
            )
        try:
            cif = structure.to(fmt="cif")
        except Exception as e:  # noqa: BLE001
            logger.warning("CIF serialization failed: %s", e)
            return _nan_result()
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._score_pending.append((cif, fut))
        self._ensure_score_flusher()
        e_tot, error, failure_kind, error_code = await self._await_flusher(fut, "score", 4)
        if e_tot is None:
            return _nan_result(
                failure_kind=failure_kind,
                error_code=error_code,
                error=str(error) if error else None,
            )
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

    async def total_energies(
        self, structures: list["Structure"]
    ) -> list[float | None]:
        """Raw MLIP total energies (eV), index-aligned with ``structures``.

        Same batched ``/score`` transport as :meth:`score`, minus the hull
        lookup: callers that need the potential's own energy surface (the
        elastic/bulk-modulus workflow) must not pay for formation energies.
        ``None`` marks a structure the backend could not or would not score —
        pre-transport guards included — so a caller can refuse a partial fit
        instead of silently averaging over holes.
        """
        loop = asyncio.get_running_loop()
        out: list[float | None] = [None] * len(structures)
        pending: list[tuple[int, asyncio.Future]] = []
        for i, structure in enumerate(structures):
            if pathological_cell(structure):
                continue
            if self._structure_capability_error(structure):
                continue
            try:
                cif = structure.to(fmt="cif")
            except Exception as e:  # noqa: BLE001
                logger.warning("CIF serialization failed: %s", e)
                continue
            fut: asyncio.Future = loop.create_future()
            self._score_pending.append((cif, fut))
            pending.append((i, fut))
        if not pending:
            return out
        self._ensure_score_flusher()
        for i, fut in pending:
            e_tot, error, _failure_kind, _error_code = await self._await_flusher(fut, "score", 4)
            if e_tot is None:
                if error:
                    logger.warning("remote MLIP energy failed: %s", error)
                continue
            try:
                value = float(e_tot)
            except (TypeError, ValueError):
                continue
            if value != value:  # NaN from server
                continue
            out[i] = value
        return out

    # -- relax ---------------------------------------------------------------

    @staticmethod
    def _response_is_retryable(resp: dict[str, Any]) -> bool:
        if resp.get("retryable"):
            return True
        return any(
            token in str(error).lower()
            for error in (resp.get("errors") or {}).values()
            for token in (
                "device-side assert", "illegal memory access",
                "unspecified launch failure", "misaligned address",
                "scattergatherkernel.cu",
                "cublas_status_execution_failed", "dispatcher failed",
                "worker failed", "initialization failed",
            )
        )

    async def _post_with_retry(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        endpoint: str,
        retry_responses: bool,
    ) -> dict[str, Any]:
        """Replay caller-owned work across overload or a server restart.

        Delays are capped and jittered so concurrent workers do not wake in lockstep.
        Queue backpressure has a deadline rather than consuming the finite
        outage retry budget: a healthy 500-step work list can take minutes to
        release capacity. The payload remains in this client throughout.
        """
        outage_attempt = 0
        queue_attempt = 0
        queue_deadline = time.monotonic() + self._timeout_s
        while True:
            response: dict[str, Any] | None = None
            try:
                response = await self._post(url, payload)
                # A poisoned process must be replaced before any replay. Hand
                # the retained payload to the cross-process isolator instead
                # of spending all outage attempts on the unchanged work list.
                if _response_is_cuda_poison(response):
                    return response
                if not retry_responses or not self._response_is_retryable(response):
                    return response
                response_exc: Exception = _RetryableMLIPResponse(response)
            except Exception as exc:  # noqa: BLE001 - bounded replay boundary
                response_exc = exc

            if response and response.get("error_code") == "queue_full":
                remaining = queue_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"remote MLIP {endpoint} queue remained full for "
                        f"{self._timeout_s:.0f}s"
                    ) from response_exc
                base_delay = min(30.0, 2.0 * (2 ** min(queue_attempt, 4)))
                queue_attempt += 1
                delay = min(remaining, base_delay * random.uniform(0.8, 1.2))
                logger.warning(
                    "remote MLIP %s queue full; retaining payload and "
                    "retrying in %.1fs (%.1fs deadline remaining)",
                    endpoint, delay, remaining,
                )
                await asyncio.sleep(delay)
                continue

            if outage_attempt >= self._relax_retries:
                raise response_exc
            base_delay = min(
                self._relax_retry_max_backoff_s,
                self._relax_retry_backoff_s * (2**outage_attempt),
            )
            outage_attempt += 1
            delay = max(0.0, base_delay * random.uniform(0.8, 1.2))
            logger.warning(
                "remote MLIP %s attempt %d/%d failed (%s); retrying in %.1fs",
                endpoint,
                outage_attempt,
                self._relax_retries + 1,
                response_exc,
                delay,
            )
            await asyncio.sleep(delay)

    @staticmethod
    def _isolated_poison_response(
        response: dict[str, Any], payload: dict[str, Any]
    ) -> dict[str, Any]:
        detail = str(
            (response.get("errors") or {}).get("__batch__")
            or next(iter((response.get("errors") or {}).values()), None)
            or "structure repeatedly poisoned a fresh CUDA context"
        )
        isolated = {
            **response,
            "energies_ev": [None],
            "errors": {"0": detail},
            "error_code": _CUDA_STRUCTURE_ERROR,
            "retryable": False,
        }
        if "steps" in payload or "relaxed_cifs" in response:
            isolated["relaxed_cifs"] = [None]
        return isolated

    @staticmethod
    def _merge_isolated_responses(
        responses: list[tuple[int, dict[str, Any]]],
    ) -> dict[str, Any]:
        """Reassemble recursively isolated sub-batches in original order."""
        total = sum(size for size, _ in responses)
        energies: list[Any] = [None] * total
        include_relaxed = any(
            "relaxed_cifs" in response for _, response in responses
        )
        relaxed: list[Any] = [None] * total
        errors: dict[str, Any] = {}
        fallback_notes: dict[str, Any] = {}
        offset = 0
        wall_s = 0.0
        backend: str | None = None
        error_code: str | None = None
        for size, response in responses:
            backend = backend or response.get("backend")
            source_energies = response.get("energies_ev") or []
            source_relaxed = response.get("relaxed_cifs") or []
            for local_i in range(size):
                if local_i < len(source_energies):
                    energies[offset + local_i] = source_energies[local_i]
                if include_relaxed and local_i < len(source_relaxed):
                    relaxed[offset + local_i] = source_relaxed[local_i]
            for key, value in (response.get("errors") or {}).items():
                if key == "__batch__":
                    errors[key] = value
                else:
                    errors[str(offset + int(key))] = value
            for key, value in (response.get("fallback_notes") or {}).items():
                fallback_notes[str(offset + int(key))] = value
            if response.get("error_code") == _CUDA_STRUCTURE_ERROR:
                error_code = _CUDA_STRUCTURE_ERROR
            try:
                wall_s += float(response.get("wall_s") or 0.0)
            except (TypeError, ValueError):
                pass
            offset += size
        merged: dict[str, Any] = {
            "backend": backend,
            "energies_ev": energies,
            "errors": errors,
            "wall_s": wall_s,
            "retryable": False,
        }
        if include_relaxed:
            merged["relaxed_cifs"] = relaxed
        if fallback_notes:
            merged["fallback_notes"] = fallback_notes
        if error_code:
            merged["error_code"] = error_code
        return merged

    async def _post_with_poison_isolation(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        endpoint: str,
        retry_responses: bool,
        _singleton_retry: bool = True,
    ) -> dict[str, Any]:
        """Bisect a deterministic CUDA poison across replaced processes.

        Recursion never occurs inside the poisoned server. Each child waits
        through ``server_restarting`` and transport failures in
        ``_post_with_retry``, so it reaches a freshly loaded model instance.
        """
        response = await self._post_with_retry(
            url,
            payload,
            endpoint=endpoint,
            retry_responses=retry_responses,
        )
        if not _response_is_cuda_poison(response):
            return response

        cifs = list(payload.get("cifs") or [])
        if len(cifs) <= 1:
            if _singleton_retry:
                logger.warning(
                    "remote MLIP %s singleton poisoned CUDA; retrying once "
                    "after process replacement",
                    endpoint,
                )
                return await self._post_with_poison_isolation(
                    url,
                    payload,
                    endpoint=endpoint,
                    retry_responses=retry_responses,
                    _singleton_retry=False,
                )
            return self._isolated_poison_response(response, payload)

        midpoint = len(cifs) // 2
        child_payloads = [
            {**payload, "cifs": cifs[:midpoint]},
            {**payload, "cifs": cifs[midpoint:]},
        ]
        logger.warning(
            "remote MLIP %s batch of %d poisoned CUDA; isolating as %d + %d "
            "across process replacements",
            endpoint,
            len(cifs),
            len(child_payloads[0]["cifs"]),
            len(child_payloads[1]["cifs"]),
        )
        # Sequential by design: the first child may itself request another
        # replacement, and the second must not enter that dying model.
        children: list[tuple[int, dict[str, Any]]] = []
        for child in child_payloads:
            child_response = await self._post_with_poison_isolation(
                url,
                child,
                endpoint=endpoint,
                retry_responses=retry_responses,
            )
            children.append((len(child["cifs"]), child_response))
        return self._merge_isolated_responses(children)

    async def _post_relax_with_retry(
        self, url: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        return await self._post_with_poison_isolation(
            url, payload, endpoint="relax", retry_responses=True
        )

    def _ensure_relax_flusher(self) -> None:
        """Run a bounded set of HTTP work-list flushers per relax replica.

        A single flusher was correct when there was one server: concurrent
        requests to the SAME process cost ~18x (measured equflashv2/A100 — one
        relax alone 1.78s, four concurrent 23.8s each), because a relax is a
        Python loop over many small CUDA launches and is acutely GIL-bound.

        That measurement is now stale in BOTH of its premises. The server grew a
        `_RelaxDispatcher` (mlip_service_core) that coalesces requests from every
        client into one TorchSim work list, and `local_mlip_server` no longer
        wraps /relax in a process-wide lock. Concurrent requests are now BATCHED
        rather than thrashing — measured 2026-08-07 on equflashv2/A100 with 48
        heterogeneous cells (natoms 2-38):

            serial (1 in flight)     13.1 structures/min
            48 concurrent           182   structures/min
            256 concurrent          240   structures/min   <- plateau

        ~18x, all 432 relaxations successful, GPU-resident sets of up to 39
        (chosen by InFlightAutoBatcher's memory scaler on a 40GB card, not the
        request/work-list cap).

        So the client runs MATRL_MLIP_RELAX_INFLIGHT flushers per replica and
        lets the server coalesce. Set it to 1 to restore the old serialized
        behaviour against a server without a dispatcher.
        """
        loop = asyncio.get_running_loop()
        alive = {
            task: url
            for task, url in self._relax_flush_tasks.items()
            if not task.done()
        }
        for url in self._relax_urls:
            have = sum(alive_url == url for alive_url in alive.values())
            for _ in range(self._relax_inflight - have):
                task = loop.create_task(self._flush_relax_loop(url))
                alive[task] = url
        self._relax_flush_tasks = alive

    async def _flush_relax_loop(self, url: str) -> None:
        """Coalesce relax calls with matching optimizer settings.

        A bounded number of tasks per replica issue /relax work lists. The
        server still has one GPU execution owner; calls arriving while it is
        busy wait in its bounded queue. For an autobatched backend, one flusher
        drains the full currently-pending list (up to 512) so TorchSim can
        schedule it globally rather than receiving artificial 8/32 chunks.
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
            # Convergence provenance, optional on older servers (None when
            # absent): `steps` is a cap, so the judge needs these to tell a
            # converged relax from one that ran out of budget.
            nsteps: list[Any] = []
            final_fmax: list[Any] = []
            errors: dict[str, Any] = {}
            response_code: str | None = None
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
                resp = await self._post_relax_with_retry(
                    url,
                    {
                        "cifs": [cif for cif, _ in batch],
                        "steps": steps,
                        "fmax": fmax,
                    },
                )
                self._note_backend(resp)
                self._record("relax", len(batch), t0, resp)
                energies = resp.get("energies_ev") or []
                relaxed_cifs = resp.get("relaxed_cifs") or []
                nsteps = resp.get("nsteps") or []
                final_fmax = resp.get("final_fmax") or []
                errors = resp.get("errors") or {}
                response_code = resp.get("error_code")
                batch_error = errors.get("__batch__")
                if batch_error:
                    logger.warning("remote MLIP relax batch error: %s", batch_error)
            except Exception as e:  # noqa: BLE001 — resolve every future
                self._record("relax", len(batch), t0, None)
                logger.warning("remote MLIP relax request failed: %s", e)
                errors = {"__batch__": str(e)}

            # EVERY future in `batch` must be resolved before this returns.
            # These futures are already popped off _relax_pending, so nothing
            # else will ever see them: one escaping exception here strands its
            # caller forever (see _future_timeout_s).
            try:
                for i, (_, fut) in enumerate(batch):
                    if fut.done():
                        continue
                    indexed_error = errors.get(str(i))
                    batch_error = errors.get("__batch__")
                    error = indexed_error or batch_error
                    if error:
                        logger.warning("remote MLIP relax error: %s", error)
                    error_text = str(error) if error else None
                    failure_kind, error_code = _failure_metadata(
                        error_text,
                        batch_failure=indexed_error is None,
                        response_code=response_code,
                        default_code="relax_failed",
                    )
                    fut.set_result(
                        (
                            energies[i] if i < len(energies) else None,
                            relaxed_cifs[i] if i < len(relaxed_cifs) else None,
                            {
                                "steps": steps,
                                "fmax": fmax,
                                "nsteps": nsteps[i] if i < len(nsteps) else None,
                                "final_fmax": (
                                    final_fmax[i] if i < len(final_fmax) else None
                                ),
                            },
                            error_text,
                            failure_kind,
                            error_code,
                        )
                    )
            finally:
                for _, fut in batch:
                    if not fut.done():
                        logger.error(
                            "remote MLIP relax future unresolved after the "
                            "resolution loop — failing it rather than "
                            "stranding its caller"
                        )
                        fut.set_result(
                            (None, None, None, "relax resolution aborted",
                             "infrastructure", "relax_resolution_aborted")
                        )


    async def _await_flusher(self, fut: "asyncio.Future", kind: str, n_fields: int):
        """Await a flusher-resolved future with a bound (see _future_timeout_s)."""
        try:
            return await asyncio.wait_for(fut, self._future_timeout_s)
        except asyncio.TimeoutError:
            logger.error(
                "remote MLIP %s future was never resolved after %.0fs — the "
                "flusher task died without resolving it. Failing this call so "
                "the rollout can proceed; the next enqueue respawns a flusher.",
                kind,
                self._future_timeout_s,
            )
            return (None,) * (n_fields - 3) + (
                "flusher future timed out",
                "infrastructure",
                f"{kind}_flusher_timeout",
            )

    async def relax_score(
        self,
        structure: "Structure",
        steps: int = _DEFAULT_RELAX_STEPS,
        fmax: float = _DEFAULT_RELAX_FMAX,
    ) -> dict[str, Any]:
        nan = {**_nan_result(), "relaxed_structure": structure}
        if pathological_cell(structure):
            return {
                **nan,
                "failure_kind": "invalid_structure",
                "error_code": "pathological_cell",
            }
        capability_error = self._structure_capability_error(structure)
        if capability_error:
            code, message = capability_error
            return {
                **nan,
                "failure_kind": "invalid_structure",
                "error_code": code,
                "error": message,
            }
        if not self._relax_url:
            logger.warning(
                "relax_score called but no relax URL (MATRL_MLIP_RELAX_URL) set"
            )
            return {
                **nan,
                "failure_kind": "infrastructure",
                "error_code": "relax_url_missing",
                "error": "MATRL_MLIP_RELAX_URL is not configured",
            }
        try:
            cif = structure.to(fmt="cif")
        except Exception as e:  # noqa: BLE001
            logger.warning("CIF serialization failed: %s", e)
            return nan
        settings = (int(steps), float(fmax))
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._relax_pending.setdefault(settings, []).append((cif, fut))
        self._ensure_relax_flusher()
        e_tot, rcif, relax_info, error, failure_kind, error_code = (
            await self._await_flusher(fut, "relax", 6)
        )
        if e_tot is None:
            return {
                **nan,
                "failure_kind": failure_kind,
                "error_code": error_code,
                **({"error": error} if error else {}),
            }
        # Carried alongside the score so a judge can report how many relaxes
        # actually converged under the protocol's step cap.
        nan["relax_info"] = relax_info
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
            return {
                **self._score_total(relaxed, e_tot),
                "relaxed_structure": relaxed,
                "relax_info": relax_info,
            }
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
