"""Framework-free core of the MLIP scoring/relaxation service.

Extracted from scripts/modal_mlip_server.py so the same backend code can run
either inside Modal containers (scripts/modal_mlip_server.py, the thin
wrapper) or on a bare cluster GPU behind a plain FastAPI/uvicorn process
(scripts/local_mlip_server.py). This module imports NO modal and NO fastapi:
only stdlib at import time; heavy deps (ase, torch, torch-sim, orb-models,
fairchem) are imported lazily inside methods, exactly as before.

Request/response contract (unchanged from the Modal service):

  serve_score({"cifs": [...]})
      -> {"backend", "energies_ev": [float|None,...], "errors": {"<i>": msg},
          "wall_s": float}
  serve_relax({"cifs": [...], "steps": 500, "fmax": 0.02})
      -> {"backend", "energies_ev", "relaxed_cifs": [str|None,...],
          "errors", "batched": bool, "wall_s": float}
  stats_snapshot()
      -> cumulative timing/compute accounting for this warm process (see
         ServiceStats): request + structure counts, wall seconds, per-structure
         latency percentiles, GPU-seconds and peak GPU memory.

PLaID-exact defaults: steps=500, fmax=0.02, FIRE + Frechet cell filter.
The service returns RAW total energies (eV) + relaxed structures only;
formation energy / e_above_hull stay in matrl (MPConvexHullCache).

Backends (see BACKENDS registry at the bottom):
  orb      orb_v3_conservative_inf_omat  (torch-sim batched relax)
  orb-mpa  orb_v3_conservative_inf_mpa   (MP-hull-comparable variant)
  eqv3     equiformer_v3 fork, OCPCalculator (serial relax only)
  eqv2     fairchem-1.10 eqV2_86M_omat_mp_salex (torch-sim batched)
  esen     fairchem-1.10 esen_30m_oam           (torch-sim batched)

Each backend: load(device="cuda") once, then serve_score/serve_relax per
request. Device notes: "cuda" uses the default GPU; for a reserved GPU on a
shared cluster host prefer CUDA_VISIBLE_DEVICES=7 with --device cuda (most
robust), though --device cuda:7 also works: load() calls
torch.cuda.set_device() so lazily-built torch-sim models land on the same
device as the calculator.
"""

from __future__ import annotations

import gc
import os
import threading
import time
from collections.abc import Callable, Mapping


# Exact keys of equflashv2-OAM's checkpoint ``config.model.type_map``.  The
# learned shift/scale tensors have 89 rows, but those rows are type-map indices,
# not atomic numbers: the checkpoint contains Z=1..83 and Z=89..94.
EQUFLASHV2_SUPPORTED_ATOMIC_NUMBERS = (
    frozenset(range(1, 84)) | frozenset(range(89, 95))
)
PERIODIC_TABLE_ATOMIC_NUMBERS = frozenset(range(1, 119))
CUDA_CONTEXT_POISONED = "cuda_context_poisoned"


def _checkpoint_supported_atomic_numbers(checkpoint_path: str) -> frozenset[int]:
    """Read the model's actual atomic-number index space from its checkpoint.

    GGNN/EquFlash checkpoints carry an explicit (and potentially sparse)
    ``type_map``. FairChem/equiformer/eSEN checkpoints index atomic numbers
    directly into embeddings of length ``max_num_elements``. Derive both here
    so a checkpoint override cannot silently retain another model's policy.
    """
    import torch

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise RuntimeError(
            f"checkpoint {checkpoint_path!r} has no readable configuration"
        )
    config = checkpoint.get("config")
    if not isinstance(config, Mapping):
        raise RuntimeError(
            f"checkpoint {checkpoint_path!r} has no config mapping"
        )
    model = config.get("model")
    if not isinstance(model, Mapping):
        raise RuntimeError(
            f"checkpoint {checkpoint_path!r} has no config.model mapping"
        )

    # FairChem "hydra" checkpoints (eSEN, eqV2-hydra) nest the backbone's
    # settings under config.model.backbone; flat checkpoints keep them on
    # config.model. Look in both, model first.
    sections = [model]
    backbone = model.get("backbone")
    if isinstance(backbone, Mapping):
        sections.append(backbone)

    type_map = next(
        (s["type_map"] for s in sections if isinstance(s.get("type_map"), Mapping) and s["type_map"]),
        None,
    )
    if type_map:
        supported = frozenset(int(z) for z in type_map)
    else:
        max_num_elements = next(
            (s["max_num_elements"] for s in sections if s.get("max_num_elements") is not None),
            None,
        )
        if max_num_elements is None:
            raise RuntimeError(
                f"checkpoint {checkpoint_path!r} declares neither type_map nor "
                "max_num_elements under config.model or config.model.backbone"
            )
        # FairChem models use the atomic number itself as an embedding index,
        # so nn.Embedding(N, ...) accepts Z < N. Cap at the real periodic table.
        supported = frozenset(
            range(1, min(int(max_num_elements) - 1, 118) + 1)
        )

    if not supported or not supported <= PERIODIC_TABLE_ATOMIC_NUMBERS:
        raise RuntimeError(
            f"checkpoint {checkpoint_path!r} produced invalid atomic-number "
            f"capability {sorted(supported)}"
        )
    return supported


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


class _RelaxTicket:
    """One synchronous HTTP caller waiting on the shared relax dispatcher."""

    def __init__(self, payload: dict) -> None:
        self.payload = payload
        self.done = threading.Event()
        self.response: dict | None = None


class _RelaxDispatcher:
    """Coalesce relax requests from every HTTP client of one server process.

    The client evaluator already combines coroutines in one environment process.
    This second rendezvous point is deliberately server-side: requests from
    different Prime/Verifiers workers share it too. There is no batching timer.
    The first request starts immediately; requests accumulated while the GPU is
    busy are drained together as the next batch.
    """

    def __init__(self, backend: MLIPBackend) -> None:
        self.backend = backend
        # This is a logical work-list bound, NOT the simultaneous CUDA batch.
        # Autobatched backends should see a deep list so InFlightAutoBatcher can
        # fill the GPU, remove converged states, and hot-swap queued work. A
        # backend without that scheduler retains a smaller conservative bound.
        self.max_structures = max(
            1,
            int(os.environ.get(
                "MATRL_MLIP_SERVER_RELAX_MAX_BATCH",
                str(backend.default_relax_work_list_max),
            )),
        )
        # Bound work waiting behind the one GPU executor. Backpressure is
        # returned as a retryable response; the caller still owns the payload
        # and can replay it, including across a server restart.
        self.queue_capacity = max(
            self.max_structures,
            int(os.environ.get("MATRL_MLIP_SERVER_RELAX_QUEUE_CAPACITY", "512")),
        )
        self._condition = threading.Condition()
        self._pending: list[_RelaxTicket] = []
        self._worker: threading.Thread | None = None
        self._physical_batches = 0
        self._logical_requests = 0
        self._max_requests_per_batch = 0
        self._last_batch_structures = 0
        self._max_batch_structures_observed = 0
        self._rejected_requests = 0

    def _failure_response(
        self, payload: dict, *, code: str, message: str, retryable: bool
    ) -> dict:
        n = len(payload.get("cifs") or [])
        return {
            "backend": self.backend.backend,
            "energies_ev": [None] * n,
            "relaxed_cifs": [None] * n,
            "errors": {"__batch__": message[:300]},
            "error_code": code,
            "retryable": retryable,
            "batched": False,
        }

    def _restart_response(self, payload: dict, message: str) -> dict:
        return self._failure_response(
            payload,
            code=CUDA_CONTEXT_POISONED,
            message=message,
            retryable=True,
        )

    @staticmethod
    def _settings(payload: dict) -> tuple[int, float]:
        return int(payload.get("steps", 500)), float(payload.get("fmax", 0.02))

    def submit(self, payload: dict) -> dict:
        ticket = _RelaxTicket(payload)
        n_structures = len(payload.get("cifs") or [])
        with self._condition:
            if self.backend.restart_requested:
                return self._failure_response(
                    payload,
                    code="server_restarting",
                    message="MLIP process is restarting after a fatal GPU failure",
                    retryable=True,
                )
            if n_structures > self.max_structures:
                self._rejected_requests += 1
                return self._failure_response(
                    payload,
                    code="request_too_large",
                    message=(
                        f"relax request has {n_structures} structures; server "
                        f"work-list limit is {self.max_structures}"
                    ),
                    retryable=False,
                )
            queued_structures = sum(
                len(item.payload.get("cifs") or []) for item in self._pending
            )
            if queued_structures + n_structures > self.queue_capacity:
                self._rejected_requests += 1
                return self._failure_response(
                    payload,
                    code="queue_full",
                    message=(
                        f"relax queue full: {queued_structures} queued + "
                        f"{n_structures} requested > capacity {self.queue_capacity}"
                    ),
                    retryable=True,
                )
            self._pending.append(ticket)
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(
                    target=self._run,
                    name=f"{self.backend.backend}-relax-dispatcher",
                    daemon=True,
                )
                self._worker.start()
            self._condition.notify()
        ticket.done.wait()
        if ticket.response is None:  # defensive: the dispatcher always sets it
            raise RuntimeError("relax dispatcher completed without a response")
        return ticket.response

    def snapshot(self) -> dict:
        with self._condition:
            queued_structures = sum(
                len(item.payload.get("cifs") or []) for item in self._pending
            )
            return {
                "pending_requests": len(self._pending),
                "queued_structures": queued_structures,
                "queue_capacity": self.queue_capacity,
                "rejected_requests": self._rejected_requests,
                "max_structures_per_work_list": self.max_structures,
                # Backward-compatible name; this was historically mislabeled
                # as a physical GPU batch even for TorchSim-autobatched models.
                "max_structures_per_batch": self.max_structures,
                "work_lists_executed": self._physical_batches,
                "physical_batches": self._physical_batches,
                "logical_requests": self._logical_requests,
                "max_requests_per_batch": self._max_requests_per_batch,
                "last_batch_structures": self._last_batch_structures,
                "max_batch_structures_observed": self._max_batch_structures_observed,
            }

    def quarantine(self, reason: str) -> None:
        """Release queued callers without letting them touch a poisoned GPU."""
        with self._condition:
            queued, self._pending = self._pending, []
            self._condition.notify_all()
        for ticket in queued:
            ticket.response = self._failure_response(
                ticket.payload,
                code="server_restarting",
                message=reason,
                retryable=True,
            )
            ticket.response["coalesced_requests"] = 0
            ticket.done.set()

    def _take_batch(self) -> list[_RelaxTicket]:
        first = self._pending.pop(0)
        settings = self._settings(first.payload)
        tickets = [first]
        n_structures = len(first.payload.get("cifs") or [])
        i = 0
        while i < len(self._pending):
            candidate = self._pending[i]
            candidate_n = len(candidate.payload.get("cifs") or [])
            if self._settings(candidate.payload) != settings:
                i += 1
                continue
            if n_structures + candidate_n > self.max_structures:
                i += 1
                continue
            tickets.append(self._pending.pop(i))
            n_structures += candidate_n
        return tickets

    @staticmethod
    def _merge(tickets: list[_RelaxTicket]) -> tuple[dict, list[int]]:
        steps, fmax = _RelaxDispatcher._settings(tickets[0].payload)
        sizes = [len(ticket.payload.get("cifs") or []) for ticket in tickets]
        return {
            "cifs": [
                cif for ticket in tickets for cif in (ticket.payload.get("cifs") or [])
            ],
            "steps": steps,
            "fmax": fmax,
        }, sizes

    @staticmethod
    def _split_response(response: dict, sizes: list[int]) -> list[dict]:
        energies = response.get("energies_ev") or []
        relaxed = response.get("relaxed_cifs") or []
        # Optional per-structure convergence lists (see _serve_relax_serial /
        # _run_relax_subsets); sliced like energies when present.
        per_structure_extras = {
            key: response[key]
            for key in ("nsteps", "final_fmax")
            if isinstance(response.get(key), list)
        }
        errors = response.get("errors") or {}
        fallback_notes = response.get("fallback_notes") or {}
        shared_errors = {k: v for k, v in errors.items() if not str(k).isdigit()}
        out: list[dict] = []
        offset = 0
        for size in sizes:
            local_errors = dict(shared_errors)
            for local_i in range(size):
                if str(offset + local_i) in errors:
                    local_errors[str(local_i)] = errors[str(offset + local_i)]
            local_fallback_notes = {
                str(local_i): fallback_notes[str(offset + local_i)]
                for local_i in range(size)
                if str(offset + local_i) in fallback_notes
            }
            item = {
                **response,
                "energies_ev": list(energies[offset : offset + size]),
                "relaxed_cifs": list(relaxed[offset : offset + size]),
                "errors": local_errors,
            }
            for key, values in per_structure_extras.items():
                item[key] = list(values[offset : offset + size])
            if fallback_notes:
                item["fallback_notes"] = local_fallback_notes
            out.append(item)
            offset += size
        return out

    def _run(self) -> None:
        while True:
            tickets: list[_RelaxTicket] = []
            fatal: BaseException | None = None
            restart_reason: str | None = None
            try:
                # Keep the complete dispatcher transaction inside one recovery
                # boundary.  A malformed backend response is just as capable
                # of stranding HTTP callers as an exception from GPU execution.
                with self._condition:
                    while not self._pending:
                        self._condition.wait()
                    tickets = self._take_batch()
                payload, sizes = self._merge(tickets)
                if self.backend.restart_requested:
                    restart_reason = "MLIP process is already restarting"
                    responses = [
                        self._failure_response(
                            ticket.payload,
                            code="server_restarting",
                            message=restart_reason,
                            retryable=True,
                        )
                        for ticket in tickets
                    ]
                else:
                    response = self.backend._execute_relax(payload)
                    responses = self._split_response(response, sizes)
                    if response.get("error_code") == CUDA_CONTEXT_POISONED:
                        restart_reason = str(
                            (response.get("errors") or {}).get("__batch__")
                            or next(
                                iter((response.get("errors") or {}).values()), None
                            )
                            or "CUDA context poisoned during relaxation"
                        )
                    with self._condition:
                        self._physical_batches += 1
                        self._logical_requests += len(tickets)
                        self._max_requests_per_batch = max(
                            self._max_requests_per_batch, len(tickets)
                        )
                        batch_structures = sum(sizes)
                        self._last_batch_structures = batch_structures
                        self._max_batch_structures_observed = max(
                            self._max_batch_structures_observed, batch_structures
                        )
            except Exception as exc:  # noqa: BLE001 - settle accepted tickets
                if _looks_like_cuda_poison(exc):
                    restart_reason = f"CUDA context poisoned: {exc}"
                    responses = [
                        self._restart_response(ticket.payload, restart_reason)
                        for ticket in tickets
                    ]
                else:
                    responses = [
                        self._failure_response(
                            ticket.payload,
                            code="worker_failed",
                            message=f"server dispatcher failed: {exc}",
                            retryable=True,
                        )
                        for ticket in tickets
                    ]
            except BaseException as exc:
                # BaseException in a daemon thread does not terminate Python.
                # Settle its accepted tickets, then request a process-level
                # restart and re-raise so the worker itself also dies.
                fatal = exc
                restart_reason = f"fatal dispatcher exit: {type(exc).__name__}: {exc}"
                responses = [
                    self._failure_response(
                        ticket.payload,
                        code="server_restarting",
                        message=restart_reason,
                        retryable=True,
                    )
                    for ticket in tickets
                ]

            for ticket, item in zip(tickets, responses, strict=True):
                item["coalesced_requests"] = len(tickets)
                ticket.response = item
                ticket.done.set()

            if restart_reason is not None:
                # No accepted HTTP caller should remain asleep while the model
                # reloads. Requests already queued behind the poisoned batch
                # are still caller-owned and will be replayed by the client.
                self.backend.request_restart(restart_reason)
                if fatal is not None:
                    raise fatal
                return


def _hf_download(repo: str, filename: str, token: str | None) -> str:
    """hf_hub_download with a direct-URL fallback (mirrors modal_bench_mlips.py)."""
    import huggingface_hub
    from huggingface_hub import hf_hub_download

    # No explicit HF_TOKEN -> use the cached login ($HF_HOME/token), which is
    # what hf_hub_download does anyway; the direct-URL fallback below must
    # send the same token or a gated repo answers 401 there too.
    if not token:
        try:
            token = huggingface_hub.get_token()
        except Exception:  # noqa: BLE001
            token = None
    print(f"huggingface_hub {huggingface_hub.__version__}; downloading {repo}/{filename}")
    try:
        return hf_hub_download(repo, filename, token=token)
    except Exception as ex:  # noqa: BLE001
        # Log the true cause (LocalEntryNotFoundError hides it), then fall
        # back to a direct authenticated download.
        cause = ex
        while cause is not None:
            print(f"  hf_hub_download failure chain: {type(cause).__name__}: {cause}")
            cause = cause.__cause__
        import urllib.request

        url = f"https://huggingface.co/{repo}/resolve/main/{filename}"
        # Under Modal this resolves to /root/.cache/huggingface (the mounted
        # volume) exactly as before; on a cluster export HF_HOME so it lands
        # on /share instead of the local disk.
        cache_root = os.environ.get(
            "HF_HOME", os.path.expanduser("~/.cache/huggingface")
        )
        dest = os.path.join(
            cache_root, "direct", repo.replace("/", "__"), filename
        )
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        if not (os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000):
            req = urllib.request.Request(url)
            if token:
                req.add_header("Authorization", f"Bearer {token}")
            print(f"  fallback: direct download {url}")
            with urllib.request.urlopen(req) as r, open(dest + ".part", "wb") as f:
                while True:
                    chunk = r.read(1 << 22)
                    if not chunk:
                        break
                    f.write(chunk)
            os.replace(dest + ".part", dest)
        return dest


def _atoms_from_cif(cif: str):
    import io

    from ase.io import read

    return read(io.StringIO(cif), format="cif")


def _cif_from_atoms(atoms) -> str:
    import io

    from ase.io import write

    # Recent ASE CIF writers emit bytes; older ones emit str. Support both.
    buf = io.BytesIO()
    try:
        write(buf, atoms, format="cif")
        return buf.getvalue().decode("utf-8")
    except TypeError:
        sbuf = io.StringIO()
        write(sbuf, atoms, format="cif")
        return sbuf.getvalue()


def _atoms_fmax(atoms) -> float | None:
    """Max per-atom force norm (eV/Å) at the final geometry, or None.

    `steps` is a cap, not a criterion: a relax that hit the cap and one that
    converged both return an energy. This is the number that tells them apart
    (evals/judge.py derives `converged = final_fmax <= fmax`). Atomic forces
    only -- the cell-force rows FrechetCellFilter adds are excluded so the
    serial and torch-sim paths report the same quantity.
    """
    try:
        import numpy as np

        forces = np.asarray(atoms.get_forces(), dtype=float)
        if forces.size == 0:
            return None
        value = float(np.linalg.norm(forces, axis=1).max())
        return value if value == value else None
    except Exception:  # noqa: BLE001 -- provenance must never fail a relax
        return None


def _final_fmax_per_system(final, n_systems: int) -> list[float | None]:
    """Per-system max force norm from a torch-sim final state (see _atoms_fmax).

    Returns a list of exactly ``n_systems`` entries, all None when the state
    does not expose ``forces`` + ``system_idx`` (older torch-sim, or a model
    that ran without force output).
    """
    try:
        forces = getattr(final, "forces", None)
        system_idx = getattr(final, "system_idx", None)
        if forces is None or system_idx is None:
            return [None] * n_systems
        norms = forces.detach().norm(dim=1).cpu()
        idx = system_idx.detach().cpu()
        out: list[float | None] = []
        for k in range(n_systems):
            sel = norms[idx == k]
            out.append(float(sel.max()) if sel.numel() else None)
        return out
    except Exception:  # noqa: BLE001 -- provenance must never fail a relax
        return [None] * n_systems


_PENDING_DIR = os.environ.get(
    "MATRL_MLIP_PENDING_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                 "runs", "mlip-servers", "pending"),
)


def _pending_path() -> str:
    return os.path.join(_PENDING_DIR, f"{os.getpid()}.json")


def _dump_pending_batch(payload: dict) -> None:
    """Persist the batch about to hit the GPU. Never raises: a diagnostic must
    not be able to take down the reward server it exists to diagnose."""
    try:
        import json

        os.makedirs(_PENDING_DIR, exist_ok=True)
        with open(_pending_path(), "w") as fh:
            json.dump(
                {
                    "t": time.time(),
                    "steps": payload.get("steps"),
                    "fmax": payload.get("fmax"),
                    "cifs": payload.get("cifs") or [],
                },
                fh,
            )
    except Exception:  # noqa: BLE001
        pass


def _clear_pending_batch() -> None:
    try:
        os.unlink(_pending_path())
    except Exception:  # noqa: BLE001
        pass


_CUDA_CONTEXT_POISON_TOKENS = (
    "device-side assert",
    "illegal memory access",
    "unspecified launch failure",
    "misaligned address",
    "scattergatherkernel.cu",
    "cublas_status_execution_failed",
)


def _looks_like_cuda_poison(error: object) -> bool:
    errors = list(_exception_chain(error)) if isinstance(error, BaseException) else []
    messages = [str(item).lower() for item in errors] or [str(error).lower()]
    if any(
        token in message
        for message in messages
        for token in _CUDA_CONTEXT_POISON_TOKENS
    ):
        return True
    # An ordinary Python/CPU IndexError is structure-local. The same wording
    # only proves a sticky CUDA failure when the message also names its GPU or
    # kernel context.
    return any(
        "index out of bounds" in message
        and any(context in message for context in ("cuda", "kernel", ".cu:"))
        for message in messages
    )


def _exception_chain(error: BaseException):
    """Yield an exception and its explicit/implicit causes without cycling."""
    pending = [error]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)


def _looks_like_cuda_oom(error: object) -> bool:
    """Recognize recoverable CUDA allocation failure, including wrappers."""
    chain = list(_exception_chain(error)) if isinstance(error, BaseException) else []
    try:
        import torch

        oom_type = torch.cuda.OutOfMemoryError
        if any(isinstance(item, oom_type) for item in chain):
            return True
    except Exception:  # noqa: BLE001 - text fallback works without torch
        pass
    messages = [str(item).lower() for item in chain] or [str(error).lower()]
    return any(
        "cuda out of memory" in message
        or "cuda error: out of memory" in message
        for message in messages
    )


def _release_cuda_cache(error: BaseException | None = None) -> None:
    """Drop failed-call tracebacks, then release unoccupied CUDA cache."""
    if error is not None:
        for item in _exception_chain(error):
            item.__traceback__ = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001, S110 - best-effort cleanup
        pass


def _batch_looks_poisoned(resp: dict | None) -> bool:
    """True if this batch's errors carry a CUDA fingerprint.

    Deliberately NOT "any error": _prescreen rejects pathological cells all day
    long with ordinary messages, and retaining those would bury the one batch
    that matters. Only CUDA-flavoured failures are worth keeping.
    """
    return any(
        _looks_like_cuda_poison(error)
        for error in ((resp or {}).get("errors") or {}).values()
    )


def _retain_pending_batch(why: str) -> None:
    """Keep the dumped batch under a name nothing else will clear."""
    try:
        src = _pending_path()
        if not os.path.exists(src):
            return
        dst = os.path.join(_PENDING_DIR, f"poisoned_{os.getpid()}_{int(time.time())}_{why}.json")
        os.rename(src, dst)
        print(f"[equflashv2] RETAINED poisoning batch -> {dst}", flush=True)
    except Exception:  # noqa: BLE001
        pass


def _prescreen(
    atoms,
    max_atoms: int = 128,
    min_dist: float = 0.5,
    supported_atomic_numbers: frozenset[int] | None = None,
) -> str | None:
    """Cheap pathological-cell guard (mirrors matrl.evaluators.guards).

    The min_dist check is not cosmetic. Near-coincident atoms give every atom
    a huge neighbour count, and the MLIP then indexes past the end of its edge
    tensor:

        ScatterGatherKernel.cu:409 Assertion `idx_dim >= 0 && idx_dim <
        index_size && "index out of bounds"` failed

    That is a CUDA *device-side assert*, which corrupts the process CUDA
    context — every later request in the server returns nulls while still
    answering HTTP 200, so training silently scores rollouts against a dead
    model until the poison guard notices. Observed twice on 2026-08-08 during
    the r4 ST run (16:40, 18:59). A cell with atoms 0.3 A apart is not a
    structure worth relaxing anyway, so reject it here and let it score 0.
    """
    try:
        import numpy as np

        n = len(atoms)
        if n < 1 or n > max_atoms:
            return f"n_atoms={n} outside (0, {max_atoms}]"
        # Non-finite coordinates poison get_volume/get_all_distances below,
        # so check before using them.
        if not np.all(np.isfinite(atoms.get_positions())):
            return "non-finite positions"
        if not np.all(np.isfinite(np.asarray(atoms.get_cell()))):
            return "non-finite cell"
        vol = atoms.get_volume()
        if not (0.5 < vol / n < 500):
            return f"volume/atom={vol / n:.1f} pathological"
        # The r4 failure was reproduced with Mt (Z=109): an element absent
        # from equflashv2-OAM's type_map becomes a negative one-hot index and
        # fires a device-side assert, poisoning the whole CUDA context. Check
        # explicit membership because this checkpoint has a non-contiguous
        # capability set (1..83 and 89..94), not a maximum atomic number.
        atomic_numbers = {int(z) for z in atoms.get_atomic_numbers()}
        if supported_atomic_numbers is not None:
            bad = sorted(atomic_numbers - supported_atomic_numbers)
        else:
            bad = []
        if bad:
            return (
                f"unsupported element Z={bad} "
                "(backend supports Z="
                f"{_format_integer_ranges(supported_atomic_numbers)})"
            )
        if n > 1:
            d = atoms.get_all_distances(mic=True)
            np.fill_diagonal(d, np.inf)
            dmin = float(d.min())
            if not (dmin >= min_dist):  # catches NaN too
                return f"min interatomic distance={dmin:.3f} A < {min_dist} A"
    except Exception as e:  # noqa: BLE001
        return f"prescreen failed: {e}"
    return None


def _pin_cuda_device(device: str) -> None:
    """Make a 'cuda:N' device string stick for libraries that only expose a
    cpu/gpu switch (OCPCalculator, torch-sim FairChemModel): set the process
    default CUDA device so '.to("cuda")' resolves to the reserved GPU."""
    if device.startswith("cuda:"):
        import torch

        torch.cuda.set_device(torch.device(device))



def _figshare_download(url: str, dest_name: str) -> str:
    """Download a figshare file once into the (HF_HOME-based) cache dir."""
    cache_root = os.path.join(
        os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")),
        "figshare",
    )
    dest = os.path.join(cache_root, dest_name)
    os.makedirs(cache_root, exist_ok=True)
    if os.path.isfile(dest) and os.path.getsize(dest) > 1_000_000:
        return dest
    import urllib.request

    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(dest + ".part", "wb") as f:
        while True:
            chunk = r.read(1 << 22)
            if not chunk:
                break
            f.write(chunk)
    if os.path.getsize(dest + ".part") < 1_000_000:
        raise RuntimeError(
            f"figshare download too small ({os.path.getsize(dest + '.part')} B)"
            " — likely a WAF challenge page; use the api.figshare.com URL"
        )
    os.replace(dest + ".part", dest)
    return dest


class ServiceStats:
    """Cumulative timing/compute accounting for one warm server process.

    Every /score and /relax request is recorded here (see
    MLIPBackend.serve_score / serve_relax, which wrap the implementations), so
    "how much GPU time did this backend cost" is answerable from the running
    service itself — no external profiler, no re-run. Latency samples are kept
    per endpoint in a bounded ring so percentiles stay honest without growing
    without bound over a multi-day RL run.

    GPU-seconds here means *service-busy* GPU-seconds (wall time inside a
    request on a process that owns its GPU), which is the number that matters
    for reserving GPUs: a warm server idling between requests is billed by the
    reservation, not by this counter.
    """

    MAX_SAMPLES = 4096

    def __init__(self) -> None:
        import threading

        self._lock = threading.Lock()
        self.started_at = time.time()
        self.load_s: float | None = None
        self.device: str | None = None
        self._ep: dict[str, dict] = {}

    def _bucket(self, endpoint: str) -> dict:
        return self._ep.setdefault(
            endpoint,
            {"requests": 0, "structures": 0, "ok": 0, "errors": 0,
             "wall_s": 0.0, "batched_requests": 0, "samples": []},
        )

    def record(
        self, endpoint: str, n_structs: int, resp: dict, wall_s: float
    ) -> None:
        """Record one served request (called under the server's own thread)."""
        n_ok = sum(1 for e in (resp.get("energies_ev") or []) if e is not None)
        with self._lock:
            b = self._bucket(endpoint)
            b["requests"] += 1
            b["structures"] += n_structs
            b["ok"] += n_ok
            b["errors"] += len(resp.get("errors") or {})
            b["wall_s"] += wall_s
            if resp.get("batched"):
                b["batched_requests"] += 1
            if n_structs > 0:
                # Per-structure latency: the number that scales with batch
                # size, and the one the RL reward loop actually feels.
                b["samples"].append(wall_s / n_structs)
                if len(b["samples"]) > self.MAX_SAMPLES:
                    del b["samples"][: len(b["samples"]) - self.MAX_SAMPLES]

    @staticmethod
    def _percentiles(samples: list[float]) -> dict:
        if not samples:
            return {}
        xs = sorted(samples)

        def pct(p: float) -> float:
            # Nearest-rank; n is small enough that interpolation buys nothing.
            i = min(len(xs) - 1, max(0, int(round(p * (len(xs) - 1)))))
            return round(xs[i], 6)

        return {
            "n": len(xs),
            "mean_s": round(sum(xs) / len(xs), 6),
            "p50_s": pct(0.50),
            "p90_s": pct(0.90),
            "p99_s": pct(0.99),
            "max_s": round(xs[-1], 6),
        }

    def snapshot(self) -> dict:
        """JSON-safe view of everything recorded so far."""
        with self._lock:
            eps = {
                name: {
                    **{k: v for k, v in b.items() if k != "samples"},
                    "wall_s": round(b["wall_s"], 3),
                    "per_structure_s": self._percentiles(b["samples"]),
                    "structures_per_s": (
                        round(b["structures"] / b["wall_s"], 3)
                        if b["wall_s"] > 0 else None
                    ),
                }
                for name, b in self._ep.items()
            }
            load_s, device, started = self.load_s, self.device, self.started_at
        busy_s = sum(e["wall_s"] for e in eps.values())
        uptime_s = time.time() - started
        return {
            "uptime_s": round(uptime_s, 1),
            "load_s": round(load_s, 2) if load_s is not None else None,
            "device": device,
            "endpoints": eps,
            # Compute accounting: this process owns one GPU, so busy wall
            # seconds are GPU-seconds spent serving.
            "gpu_seconds_busy": round(busy_s, 2),
            "gpu_utilization_frac": (
                round(busy_s / uptime_s, 4) if uptime_s > 0 else None
            ),
            **_gpu_memory_stats(),
        }


def _gpu_memory_stats() -> dict:
    """Peak/current allocated GPU memory, or {} when torch/CUDA is absent."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {}
        return {
            "gpu_name": torch.cuda.get_device_name(),
            "gpu_mem_allocated_mb": round(
                torch.cuda.memory_allocated() / 1024**2, 1
            ),
            "gpu_mem_peak_mb": round(
                torch.cuda.max_memory_allocated() / 1024**2, 1
            ),
            "gpu_mem_reserved_peak_mb": round(
                torch.cuda.max_memory_reserved() / 1024**2, 1
            ),
        }
    except Exception:  # noqa: BLE001 - stats must never break serving
        return {}


class MLIPBackend:
    """Backend-agnostic request handling; subclasses provide calc + relax.

    serve_score/serve_relax are template methods: they time the request and
    record it in ``self.stats``, then delegate to ``_score_impl`` /
    ``_relax_impl``. Subclasses override the ``_impl`` methods (never the
    public ones) so timing accounting holds for every backend on both the
    Modal and the local server.
    """

    backend = "base"
    # None means this service has not established a narrower runtime limit.
    # Capability sets belong to the backend, not to the shared parser.
    supported_atomic_numbers: frozenset[int] | None = None
    # Largest finite list sent into one relaxation call. Subclasses using
    # TorchSim InFlightAutoBatcher raise this so TorchSim—not HTTP plumbing—
    # chooses the GPU-resident batch dynamically.
    default_relax_work_list_max = 32

    def __init__(self) -> None:
        self.stats = ServiceStats()
        # FastAPI executes sync endpoints in a thread pool. One backend owns
        # one GPU/model, so concurrent HTTP requests must wait here instead of
        # launching overlapping CUDA work against the same model instance.
        self._execution_lock = threading.Lock()
        self._restart_lock = threading.Lock()
        self._restart_requested = False
        self._restart_callback: Callable[[str], None] | None = None
        self._relax_dispatcher = _RelaxDispatcher(self)

    @property
    def restart_requested(self) -> bool:
        with self._restart_lock:
            return self._restart_requested

    def set_restart_callback(self, callback: Callable[[str], None]) -> None:
        """Install the framework-specific process replacement hook."""
        with self._restart_lock:
            self._restart_callback = callback

    def request_restart(self, reason: str) -> None:
        """Quarantine this model instance and replace its process exactly once."""
        callback: Callable[[str], None] | None
        with self._restart_lock:
            if self._restart_requested:
                return
            self._restart_requested = True
            callback = self._restart_callback
        print(
            f"[{self.backend}] process restart requested: {reason}",
            flush=True,
        )
        self._relax_dispatcher.quarantine(reason)
        if callback is not None:
            callback(reason)

    def _failure_response(
        self,
        payload: dict,
        *,
        code: str,
        message: str,
        retryable: bool,
        relax: bool,
    ) -> dict:
        n = len(payload.get("cifs") or [])
        response = {
            "backend": self.backend,
            "energies_ev": [None] * n,
            "errors": {"__batch__": message[:300]},
            "error_code": code,
            "retryable": retryable,
        }
        if relax:
            response.update({"relaxed_cifs": [None] * n, "batched": False})
        return response

    def load(self, device: str = "cuda") -> None:  # pragma: no cover - abstract
        raise NotImplementedError

    def load_timed(self, device: str = "cuda") -> float:
        """Load and warm the backend before the server reports readiness."""
        t0 = time.perf_counter()
        self.load(device=device)
        self.warmup()
        load_s = time.perf_counter() - t0
        self.stats.load_s = load_s
        self.stats.device = device
        return load_s

    def warmup(self) -> None:
        """Optional backend warmup/probe performed before health is available."""

    def stats_snapshot(self) -> dict:
        snapshot = {
            "backend": self.backend,
            "supported_atomic_numbers": (
                sorted(self.supported_atomic_numbers)
                if self.supported_atomic_numbers is not None
                else None
            ),
            **self.stats.snapshot(),
        }
        snapshot["relax_dispatcher"] = self._relax_dispatcher.snapshot()
        batcher = getattr(self, "_ts_autobatcher", None)
        if batcher is not None:
            snapshot["autobatcher"] = {
                "enabled": True,
                "max_memory_scaler": batcher.max_memory_scaler,
                "memory_scales_with": batcher.memory_scales_with,
            }
        return snapshot

    def _prescreen(self, atoms) -> str | None:
        if self.supported_atomic_numbers is None:
            return _prescreen(atoms)
        return _prescreen(
            atoms, supported_atomic_numbers=self.supported_atomic_numbers
        )

    def serve_score(self, payload: dict) -> dict:
        if self.restart_requested:
            return self._failure_response(
                payload,
                code="server_restarting",
                message="MLIP process is restarting after a fatal GPU failure",
                retryable=True,
                relax=False,
            )
        t0 = time.perf_counter()
        with self._execution_lock:
            try:
                resp = self._score_impl(payload)
            except Exception as exc:
                if not _looks_like_cuda_poison(exc):
                    raise
                resp = self._failure_response(
                    payload,
                    code=CUDA_CONTEXT_POISONED,
                    message=f"CUDA context poisoned during score: {exc}",
                    retryable=True,
                    relax=False,
                )
            if _batch_looks_poisoned(resp):
                resp["retryable"] = True
                resp["error_code"] = CUDA_CONTEXT_POISONED
            if resp.get("error_code") == CUDA_CONTEXT_POISONED:
                detail = str(
                    (resp.get("errors") or {}).get("__batch__")
                    or next(iter((resp.get("errors") or {}).values()), None)
                    or "CUDA context poisoned during score"
                )
                self.request_restart(detail)
            wall_s = time.perf_counter() - t0
        self.stats.record(
            "score", len(payload.get("cifs") or []), resp,
            wall_s,
        )
        return resp

    def serve_relax(self, payload: dict) -> dict:
        return self._relax_dispatcher.submit(payload)

    def _execute_relax(self, payload: dict) -> dict:
        """Execute one physical (possibly cross-client) GPU batch."""
        # Record the batch BEFORE it touches the GPU. A CUDA device-side
        # assert is asynchronous and fatal -- it cannot be caught in Python and
        # it corrupts the process context, so the batch that triggered it is
        # otherwise unrecoverable. With this dump, whatever file survives a
        # poisoning names the <=39 structures to replay offline.
        _dump_pending_batch(payload)
        try:
            with self._execution_lock:
                if self.restart_requested:
                    _clear_pending_batch()
                    return self._failure_response(
                        payload,
                        code="server_restarting",
                        message="MLIP process is restarting after a fatal GPU failure",
                        retryable=True,
                        relax=True,
                    )
                t0 = time.perf_counter()
                resp = self._relax_impl(payload)
                wall_s = time.perf_counter() - t0
        except BaseException:
            # The batch blew up outright -- keep it, that IS the evidence.
            _retain_pending_batch("raised")
            raise
        # A `finally: clear` here would have been wrong, and was: _relax_impl
        # catches per-structure exceptions internally, so a poisoning batch
        # returns NORMALLY with the CUDA error tucked into resp["errors"] --
        # and the clear then deleted exactly the batch worth keeping. That is
        # why the 2026-08-10 07:13 poisoning left an empty pending dir.
        if _batch_looks_poisoned(resp):
            _retain_pending_batch("cuda")
            # The CUDA context is sticky-poisoned. Never let an HTTP 200 with
            # indexed CUDA errors look final to a client; its caller-owned
            # payload must survive until the guard replaces this process.
            resp["retryable"] = True
            resp["error_code"] = CUDA_CONTEXT_POISONED
        else:
            _clear_pending_batch()
        self.stats.record(
            "relax", len(payload.get("cifs") or []), resp,
            wall_s,
        )
        return resp

    def _score_impl(self, payload: dict) -> dict:
        cifs = payload["cifs"]
        energies: list[float | None] = [None] * len(cifs)
        errors: dict[str, str] = {}
        t0 = time.perf_counter()
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = self._prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms.calc = self.calc
                energies[i] = float(atoms.get_potential_energy())
            except Exception as e:  # noqa: BLE001
                if _looks_like_cuda_oom(e):
                    _release_cuda_cache(e)
                elif _looks_like_cuda_poison(e):
                    raise
                errors[str(i)] = str(e)[:300]
        return {
            "backend": self.backend,
            "energies_ev": energies,
            "errors": errors,
            "wall_s": time.perf_counter() - t0,
        }

    def _relax_impl(self, payload: dict) -> dict:
        return self._serve_relax_serial(payload)

    def _serve_relax_serial(self, payload: dict) -> dict:
        from ase.filters import FrechetCellFilter
        from ase.optimize import FIRE

        # PLaID-exact serial relax: FIRE + FrechetCellFilter, fmax=0.02,
        # steps=500 (evals/new_relaxation_test.py).
        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        # Convergence provenance (see _final_fmax_per_system): `steps` is only
        # a cap, so without these the caller cannot tell a converged relax
        # from one that ran out of budget.
        nsteps: list[int | None] = [None] * len(cifs)
        final_fmax: list[float | None] = [None] * len(cifs)
        errors: dict[str, str] = {}
        t0 = time.perf_counter()
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = self._prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms.calc = self.calc
                dyn = FIRE(FrechetCellFilter(atoms), logfile=None)
                dyn.run(fmax=fmax, steps=steps)
                energies[i] = float(atoms.get_potential_energy())
                relaxed[i] = _cif_from_atoms(atoms)
                nsteps[i] = int(dyn.nsteps)
                final_fmax[i] = _atoms_fmax(atoms)
            except Exception as e:  # noqa: BLE001
                if _looks_like_cuda_oom(e):
                    _release_cuda_cache(e)
                elif _looks_like_cuda_poison(e):
                    raise
                errors[str(i)] = str(e)[:300]
        return {
            "backend": self.backend,
            "energies_ev": energies,
            "relaxed_cifs": relaxed,
            "nsteps": nsteps,
            "final_fmax": final_fmax,
            "errors": errors,
            "batched": False,
            "wall_s": time.perf_counter() - t0,
        }

    def _run_relax_subsets(
        self,
        *,
        atoms_list: list,
        idx_map: list[int],
        cifs: list[str],
        steps: int,
        fmax: float,
        energies: list[float | None],
        relaxed: list[str | None],
        errors: dict[str, str],
        optimize_batch,
    ) -> dict:
        """Recursively isolate TorchSim failures and retain successful batches.

        ``optimize_batch`` contains the backend-specific TorchSim invocation.
        A failed multi-structure call is bisected; a failed singleton uses the
        backend's serial ASE calculator. Results are written into the caller's
        output lists using the original request indices.
        """
        split_retries = 0
        serial_fallbacks = 0
        fallback_notes: dict[str, str] = {}

        # Per-structure final max force, index-aligned with `cifs`; None where
        # unavailable. The judge derives `converged = final_fmax <= fmax`.
        final_fmax: list[float | None] = [None] * len(cifs)

        def run_subset(batch, indices) -> None:
            nonlocal split_retries, serial_fallbacks
            try:
                final = optimize_batch(batch)
                fmax_per_system = _final_fmax_per_system(final, len(indices))
                for orig_i, energy, atoms, f in zip(
                    indices, final.energy, final.to_atoms(), fmax_per_system,
                    strict=True,
                ):
                    energies[orig_i] = float(energy)
                    relaxed[orig_i] = _cif_from_atoms(atoms)
                    final_fmax[orig_i] = f
                return
            except Exception as exc:  # noqa: BLE001 - isolate bad member
                if _looks_like_cuda_oom(exc):
                    message = str(exc)[:200]
                    _release_cuda_cache(exc)
                    if len(batch) > 1:
                        split_retries += 1
                        mid = len(batch) // 2
                        run_subset(batch[:mid], indices[:mid])
                        run_subset(batch[mid:], indices[mid:])
                    else:
                        errors[str(indices[0])] = (
                            "CUDA out of memory after batch isolation: " + message
                        )
                    return
                # A device-side assert corrupts the entire CUDA context. Batch
                # bisection or serial ASE fallback in this process cannot
                # identify/recover a member; it only replays work on a dead
                # context and obscures the original failure.
                if _looks_like_cuda_poison(exc):
                    raise
                _release_cuda_cache(exc)

                if len(batch) > 1:
                    split_retries += 1
                    mid = len(batch) // 2
                    run_subset(batch[:mid], indices[:mid])
                    run_subset(batch[mid:], indices[mid:])
                    return

                orig_i = indices[0]
                serial_fallbacks += 1
                fallback_notes[str(orig_i)] = (
                    f"torch-sim singleton failed; used serial ASE: {str(exc)[:200]}"
                )
                serial = self._serve_relax_serial(
                    {"cifs": [cifs[orig_i]], "steps": steps, "fmax": fmax}
                )
                energies[orig_i] = (serial.get("energies_ev") or [None])[0]
                relaxed[orig_i] = (serial.get("relaxed_cifs") or [None])[0]
                final_fmax[orig_i] = (serial.get("final_fmax") or [None])[0]
                if energies[orig_i] is None:
                    errors[str(orig_i)] = (serial.get("errors") or {}).get(
                        "0", "serial ASE fallback failed"
                    )

        run_subset(atoms_list, idx_map)
        return {
            "batched": serial_fallbacks < len(atoms_list),
            "batch_split_retries": split_retries,
            "serial_fallbacks": serial_fallbacks,
            "fallback_notes": fallback_notes,
            "final_fmax": final_fmax,
        }


class OrbBackend(MLIPBackend):
    """ORB v3 (torch-sim batched relax).

    MP-hull note: the omat variant is raw-OMat24-referenced and sits a
    measured ~85 meV/atom off eSEN-OAM / MPtrj-referenced models on the
    qwen_7b set. For matrl's MP-hull e_above_hull use the mpa variant
    ("orb-mpa" in the registry) — MPtrj+sAlex reference.
    """

    # ORB v3 embeds the atomic number directly with 119 rows (indices 0..118).
    supported_atomic_numbers = PERIODIC_TABLE_ATOMIC_NUMBERS

    def __init__(
        self,
        backend: str = "orb",
        orb_variant: str = "orb_v3_conservative_inf_omat",
    ):
        super().__init__()
        self.backend = backend
        self.orb_variant = orb_variant

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        from orb_models.forcefield import pretrained
        from orb_models.forcefield.inference.calculator import ORBCalculator

        self.device = device
        loaded = getattr(pretrained, self.orb_variant)(
            device=device, precision="float32-high"
        )
        self.orbff, self.adapter = loaded if isinstance(loaded, tuple) else (loaded, None)
        self.calc = (
            ORBCalculator(self.orbff, atoms_adapter=self.adapter, device=device)
            if self.adapter is not None
            else ORBCalculator(self.orbff, device=device)
        )

    def _relax_impl(self, payload: dict) -> dict:
        """Batched relax via torch-sim; falls back to serial ASE on failure.

        Settings mirror PLaID e_above_hull_batched.py exactly (max_steps=500,
        fmax=0.02, frechet cell FIRE). Deliberate deviation: autobatcher=False
        instead of InFlightAutoBatcher — our request batches are <=512 small
        cells that fit one GPU batch, and the auto memory-probe costs ~60-90 s
        of paid GPU time per cold call (PLaID amortized it over 10k rows).
        """
        import torch_sim as ts

        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = self._prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]

        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}
        try:
            from torch_sim.models.orb import OrbModel

            # Same constructor cascade as the benchmark (the adapter kwarg is
            # required with orb-models 0.6 — omitting it broke batching).
            model = None
            for kwargs in (
                {"model": self.orbff, "atoms_adapter": self.adapter,
                 "device": self.device},
                {"model": self.orbff, "device": self.device},
            ):
                if "atoms_adapter" in kwargs and self.adapter is None:
                    continue
                try:
                    model = OrbModel(**kwargs)
                    break
                except TypeError:
                    continue
            if model is None:
                raise TypeError("no OrbModel constructor signature matched")
            # torch-sim >=0.6: Optimizer.fire + CellFilter.frechet. Older
            # torch-sim (PLaID-era, pre-cell_filters module): frechet_cell_fire.
            try:
                from torch_sim.optimizers.cell_filters import CellFilter

                optimizer_kwargs = dict(
                    optimizer=ts.Optimizer.fire,
                    init_kwargs={"cell_filter": CellFilter.frechet},
                )
            except (ImportError, AttributeError):
                optimizer_kwargs = dict(optimizer=ts.frechet_cell_fire)
            convergence_fn = ts.generate_force_convergence_fn(fmax)

            def optimize_batch(batch):
                return ts.optimize(
                    system=batch,
                    model=model,
                    convergence_fn=convergence_fn,
                    autobatcher=False,
                    max_steps=steps,
                    **optimizer_kwargs,
                )

            subset_stats = self._run_relax_subsets(
                atoms_list=atoms_list,
                idx_map=idx_map,
                cifs=cifs,
                steps=steps,
                fmax=fmax,
                energies=energies,
                relaxed=relaxed,
                errors=errors,
                optimize_batch=optimize_batch,
            )
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    **subset_stats,
                    "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            if _looks_like_cuda_oom(e):
                _release_cuda_cache(e)
                errors["__batch__"] = f"CUDA out of memory: {str(e)[:200]}"
                return {"backend": self.backend, "energies_ev": energies,
                        "relaxed_cifs": relaxed, "errors": errors,
                        "error_code": "resource_exhausted", "retryable": False,
                        "batched": False, "wall_s": time.perf_counter() - t0}
            if _looks_like_cuda_poison(e):
                raise
            errors["__batch__"] = f"torch-sim batch failed, fell back: {str(e)[:200]}"
            out = self._serve_relax_serial(payload)
            out["errors"].update(errors)
            return out


class Eqv3Backend(MLIPBackend):
    backend = "eqv3"

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        from huggingface_hub import hf_hub_download

        ckpt = hf_hub_download(
            "mirror-physics/equiformer_v3",
            f"checkpoint/{os.environ.get('EQV3_CKPT', 'omat24-mptrj-salex_gradient.pt')}",
            token=os.environ.get("HF_TOKEN"),
        )
        self.supported_atomic_numbers = _checkpoint_supported_atomic_numbers(ckpt)
        from fairchem.core.common.relaxation.ase_utils import OCPCalculator

        self.calc = OCPCalculator(checkpoint_path=ckpt, cpu=(device == "cpu"))

    def _relax_impl(self, payload: dict) -> dict:
        # eqv3's forked stack has no working torch-sim pairing yet: serial.
        return self._serve_relax_serial(payload)


class Fairchem1Backend(MLIPBackend):
    """fairchem-1.10 (PLaID-pinned) stack: eqv2 and esen checkpoints.

    ckpt_file is a file inside the gated fairchem/OMAT24 repo (needs
    HF_TOKEN); max_memory_scaler is PLaID's pre-estimated value, which lets
    InFlightAutoBatcher skip the slow auto memory probe.
    """

    default_relax_work_list_max = 512

    def __init__(self, backend: str, ckpt_file: str, max_memory_scaler: float):
        super().__init__()
        self.backend = backend
        self.ckpt_file = ckpt_file
        self.max_memory_scaler = max_memory_scaler

    def load(self, device: str = "cuda") -> None:
        _pin_cuda_device(device)
        self.ckpt_path = _hf_download(
            "fairchem/OMAT24", self.ckpt_file, os.environ.get("HF_TOKEN")
        )
        self.supported_atomic_numbers = _checkpoint_supported_atomic_numbers(
            self.ckpt_path
        )
        from fairchem.core.common.relaxation.ase_utils import OCPCalculator

        cpu = device == "cpu"
        self.calc = OCPCalculator(checkpoint_path=self.ckpt_path, cpu=cpu)
        self._cpu = cpu
        self._ts_model = None  # torch-sim FairChemModel, built on first /relax

    def _relax_impl(self, payload: dict) -> dict:
        """Batched relax via torch-sim; falls back to serial ASE on failure.

        Mirrors PLaID evals/e_above_hull_batched.py exactly: old torch-sim
        API (ts.frechet_cell_fire), max_steps=500, fmax=0.02, and an
        InFlightAutoBatcher seeded with PLaID's pre-estimated
        max_memory_scaler (skips the slow auto memory probe). A failed batch is
        recursively split so successful subsets stay batched and only a bad
        singleton falls back to serial ASE.
        """
        import torch_sim as ts

        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = self._prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]

        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}
        try:
            from torch_sim.models.fairchem import FairChemModel

            if self._ts_model is None:
                self._ts_model = FairChemModel(
                    model=self.ckpt_path, cpu=self._cpu, compute_stress=True
                )
            model = self._ts_model
            optimize_kwargs = dict(
                model=model,
                optimizer=ts.frechet_cell_fire,  # old torch-sim API (PLaID-era)
                convergence_fn=ts.generate_force_convergence_fn(fmax),
                max_steps=steps,
            )

            def run_batch(batch):
                return ts.optimize(
                    system=batch,
                    autobatcher=ts.InFlightAutoBatcher(
                        model=model, max_memory_scaler=self.max_memory_scaler
                    ),
                    **optimize_kwargs,
                )

            subset_stats = self._run_relax_subsets(
                atoms_list=atoms_list,
                idx_map=idx_map,
                cifs=cifs,
                steps=steps,
                fmax=fmax,
                energies=energies,
                relaxed=relaxed,
                errors=errors,
                optimize_batch=run_batch,
            )
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    **subset_stats,
                    "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            if _looks_like_cuda_oom(e):
                _release_cuda_cache(e)
                errors["__batch__"] = f"CUDA out of memory: {str(e)[:200]}"
                return {"backend": self.backend, "energies_ev": energies,
                        "relaxed_cifs": relaxed, "errors": errors,
                        "error_code": "resource_exhausted", "retryable": False,
                        "batched": False, "wall_s": time.perf_counter() - t0}
            if _looks_like_cuda_poison(e):
                raise
            errors["__batch__"] = f"torch-sim batch failed, fell back: {str(e)[:200]}"
            out = self._serve_relax_serial(payload)
            out["errors"].update(errors)
            return out



class EquflashV2Backend(MLIPBackend):
    """Samsung GGNN EquFlashV2, OAM checkpoint ("equflashv2").

    Optimized EquiformerV2-family MLFF (cuequivariance-accelerated tensor
    products; the flashTP submodule lives on Samsung-internal git and is not
    publicly clonable, so the public cuequivariance kernels are used).
    OAM training data -> MP-hull-compatible reference like eSEN-OAM.
    Stack: python 3.12, torch 2.9.1 cu126, fairchem-core 1.10 (no-deps),
    torch-sim 0.6.0 via the repo's GgnnModel wrapper (README-tested pairing).
    """

    backend = "equflashv2"
    default_relax_work_list_max = 512
    supported_atomic_numbers = EQUFLASHV2_SUPPORTED_ATOMIC_NUMBERS
    CKPT_URL = os.environ.get(
        "EQUFLASHV2_URL", "https://api.figshare.com/v2/file/download/65435007"
    )

    @staticmethod
    def _startup_log(message: str, started: float | None = None) -> float:
        """Emit flushed stage timing so cluster logs expose cold-start costs."""
        now = time.perf_counter()
        elapsed = f" ({now - started:.1f}s)" if started is not None else ""
        print(f"[equflashv2 startup] {message}{elapsed}", flush=True)
        return now

    def load(self, device: str = "cuda") -> None:
        stage = self._startup_log(f"pinning device {device}")
        _pin_cuda_device(device)
        stage = self._startup_log("device pinned", stage)
        self.device = device
        self._startup_log("resolving EquFlashV2 checkpoint")
        stage = time.perf_counter()
        self.ckpt = _figshare_download(self.CKPT_URL, "equflashv2-OAM.pt")
        self.supported_atomic_numbers = _checkpoint_supported_atomic_numbers(
            self.ckpt
        )
        self._startup_log(f"checkpoint ready at {self.ckpt}", stage)
        # TorchSim is primary for both /relax and /score. Importing FairChem's
        # ASE calculator stack dominated startup even though it is used only
        # for a rare singleton failure, so defer it until that happens.
        self._serial_calc = None
        self._ts_model = None
        self._ts_autobatcher = None

    @property
    def calc(self):
        """Lazily construct the ASE calculator for singleton fallback only."""
        if self._serial_calc is None:
            self._startup_log("lazy-importing GGNN UCalculator")
            stage = time.perf_counter()
            from GGNN.common.calculator import UCalculator

            stage = self._startup_log("GGNN UCalculator imported lazily", stage)
            self._startup_log("constructing lazy serial-fallback UCalculator")
            stage = time.perf_counter()
            self._serial_calc = UCalculator(
                checkpoint_path=self.ckpt,
                cpu=(self.device == "cpu"),
            )
            self._startup_log("lazy serial-fallback UCalculator ready", stage)
        return self._serial_calc

    def _torchsim_model(self):
        if self._ts_model is None:
            self._startup_log("importing TorchSim GGNN model wrapper")
            stage = time.perf_counter()
            import torch
            from GGNN.common.torchsim_model import GgnnModel

            stage = self._startup_log("TorchSim GGNN wrapper imported", stage)
            self._startup_log("constructing TorchSim GgnnModel")
            stage = time.perf_counter()
            self._ts_model = GgnnModel(
                model=self.ckpt,
                device=torch.device(self.device),
                dtype=torch.float32,
                compute_forces=True,
                compute_stress=True,
            )
            self._startup_log("TorchSim GgnnModel ready", stage)
        return self._ts_model

    def warmup(self) -> None:
        """Initialize TorchSim before the HTTP server becomes healthy.

        A pinned scaler skips only TorchSim's expensive capacity estimation; it
        must not skip construction of the separate ``GgnnModel`` wrapper and
        ``InFlightAutoBatcher``. Otherwise the first real reward request pays
        the model-loading cost even though memory probing itself was disabled.

        Set ``MATRL_EQUFLASHV2_PROBE_ON_STARTUP=0`` only to reproduce/debug the
        old deferred initialization behavior.
        """
        configured = os.environ.get(
            "MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", ""
        ).strip()
        if os.environ.get("MATRL_EQUFLASHV2_PROBE_ON_STARTUP", "1") == "0":
            return

        self._startup_log("importing torch-sim startup dependencies")
        stage = time.perf_counter()
        import torch_sim as ts
        from ase.build import bulk
        from torch_sim.optimizers.cell_filters import CellFilter

        stage = self._startup_log("torch-sim startup dependencies imported", stage)
        model = self._torchsim_model()
        # A conventional eight-atom periodic crystal gives the memory probe a
        # stable, representative neighbor density. load_states performs the
        # probe without spending optimization steps or recording a fake request.
        print(
            "[equflashv2] initializing TorchSim before server readiness ...",
            flush=True,
        )
        stage = time.perf_counter()
        batcher = self._autobatcher(ts, model)
        self._startup_log(
            f"InFlightAutoBatcher ready max_memory_scaler={batcher.max_memory_scaler}",
            stage,
        )
        # Exercise both conventional and primitive cells so common single- and
        # multi-system shapes are initialized. Generated graphs can still hit
        # structure-specific compilation paths; the stage timings above make
        # that residual cost distinguishable from model construction.
        warm_systems = [
            bulk("Si", "diamond", a=5.43, cubic=True),
            bulk("Si", "diamond", a=5.43),
        ]
        if not configured:
            state = ts.initialize_state(
                warm_systems[0], model.device, model.dtype
            )
            self._startup_log("starting TorchSim capacity probe")
            stage = time.perf_counter()
            batcher.load_states(state)
            self._startup_log("TorchSim capacity probe finished", stage)
            self._print_probed_scaler()
            # The probe grows torch's caching allocator to (nearly) the whole
            # card; Warp allocates outside that cache, so the first warm-up
            # relax died with "Failed to allocate 36 bytes" (r11 4B launch,
            # 2026-11-05, orb-mpa + band-gap co-resident). Hand it back.
            del state
            import gc

            gc.collect()
            import torch

            torch.cuda.empty_cache()

        # Construction alone does not execute EquFlash kernels, and a direct
        # model forward does not initialize TorchSim's optimizer/cell-filter
        # path. Those two omissions cost the first rollout 143 s and 56 s,
        # respectively. Exercise the exact production relaxation path here.
        for warm_atoms in warm_systems:
            self._startup_log(
                "starting representative two-step TorchSim relaxation "
                f"({len(warm_atoms)} atoms)"
            )
            stage = time.perf_counter()
            ts.optimize(
                system=[warm_atoms],
                model=model,
                optimizer=ts.Optimizer.fire,
                init_kwargs={"cell_filter": CellFilter.frechet},
                convergence_fn=ts.generate_force_convergence_fn(0.02),
                autobatcher=batcher,
                max_steps=2,
            )
            self._startup_log(
                "representative two-step TorchSim relaxation finished", stage
            )
        # Direct /score has a distinct batched-state execution path. Even after
        # the optimizer warmup, its first call paid another measured 20 s.
        for warm_atoms in warm_systems:
            score_state = ts.initialize_state(
                [warm_atoms], model.device, model.dtype
            )
            self._startup_log(
                "starting representative batched score forward "
                f"({len(warm_atoms)} atoms)"
            )
            stage = time.perf_counter()
            model(score_state)
            self._startup_log(
                "representative batched score forward finished", stage
            )

    def _autobatcher(self, ts, model):
        if self._ts_autobatcher is None:
            # An explicit value skips TorchSim's slow memory probe. When
            # unset, probe once on the first relax request and retain the
            # resulting scaler in this warm server process. GET /stats
            # exposes the measured value so it can be pinned on the next
            # deployment for this exact model/dtype/GPU combination.
            configured_scaler = os.environ.get(
                "MATRL_EQUFLASHV2_MAX_MEMORY_SCALER", ""
            ).strip()
            self._report_probed_scaler = not configured_scaler
            self._ts_autobatcher = ts.InFlightAutoBatcher(
                model=model,
                max_memory_scaler=(
                    float(configured_scaler) if configured_scaler else None
                ),
            )
        return self._ts_autobatcher

    def _print_probed_scaler(self) -> None:
        """Print the one-time probe result and its reusable configuration."""
        if not getattr(self, "_report_probed_scaler", False):
            return
        scaler = self._ts_autobatcher.max_memory_scaler
        if scaler is None:
            return
        print(
            "[equflashv2] TorchSim memory probe complete: "
            f"max_memory_scaler={scaler:.6g}\n"
            "[equflashv2] Reuse this value on later runs to skip probing:\n"
            "export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER="
            f"{scaler:.6g}",
            flush=True,
        )
        self._report_probed_scaler = False

    def _relax_impl(self, payload: dict) -> dict:
        """Batched relax via the repo's torch-sim GgnnModel wrapper;
        serial-ASE fallback on failure (same contract as OrbBackend)."""
        import torch_sim as ts

        cifs = payload["cifs"]
        steps = int(payload.get("steps", 500))
        fmax = float(payload.get("fmax", 0.02))
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = self._prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as e:  # noqa: BLE001
                errors[str(i)] = str(e)[:300]

        energies: list[float | None] = [None] * len(cifs)
        relaxed: list[str | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}

        try:
            from torch_sim.optimizers.cell_filters import CellFilter

            model = self._torchsim_model()
            convergence_fn = ts.generate_force_convergence_fn(fmax)

            def optimize_batch(batch):
                final = ts.optimize(
                    system=batch,
                    model=model,
                    optimizer=ts.Optimizer.fire,
                    init_kwargs={"cell_filter": CellFilter.frechet},
                    convergence_fn=convergence_fn,
                    autobatcher=self._autobatcher(ts, model),
                    max_steps=steps,
                )
                self._print_probed_scaler()
                return final

            subset_stats = self._run_relax_subsets(
                atoms_list=atoms_list,
                idx_map=idx_map,
                cifs=cifs,
                steps=steps,
                fmax=fmax,
                energies=energies,
                relaxed=relaxed,
                errors=errors,
                optimize_batch=optimize_batch,
            )
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    **subset_stats,
                    "wall_s": time.perf_counter() - t0}
        except Exception as e:  # noqa: BLE001
            if _looks_like_cuda_oom(e):
                _release_cuda_cache(e)
                errors["__batch__"] = f"CUDA out of memory: {str(e)[:200]}"
                return {"backend": self.backend, "energies_ev": energies,
                        "relaxed_cifs": relaxed, "errors": errors,
                        "error_code": "resource_exhausted", "retryable": False,
                        "batched": False, "wall_s": time.perf_counter() - t0}
            if _looks_like_cuda_poison(e):
                raise
            # Initialization/configuration failed before recursive isolation
            # could run. Return a batch-level error instead of silently turning
            # as many as 512 structures into a multi-minute serial job.
            errors["__batch__"] = f"torch-sim initialization failed: {str(e)[:200]}"
            return {"backend": self.backend, "energies_ev": energies,
                    "relaxed_cifs": relaxed, "errors": errors,
                    "batched": False, "wall_s": time.perf_counter() - t0}

    def _score_impl(self, payload: dict) -> dict:
        """Batched single-point energies through the primary TorchSim model."""
        import torch_sim as ts

        cifs = payload["cifs"]
        t0 = time.perf_counter()
        atoms_list, idx_map, errors = [], [], {}
        for i, cif in enumerate(cifs):
            try:
                atoms = _atoms_from_cif(cif)
                bad = self._prescreen(atoms)
                if bad:
                    errors[str(i)] = bad
                    continue
                atoms_list.append(atoms)
                idx_map.append(i)
            except Exception as exc:  # noqa: BLE001
                errors[str(i)] = str(exc)[:300]

        energies: list[float | None] = [None] * len(cifs)
        if not atoms_list:
            return {"backend": self.backend, "energies_ev": energies,
                    "errors": errors, "batched": False,
                    "wall_s": time.perf_counter() - t0}

        model = self._torchsim_model()
        fallback_notes: dict[str, str] = {}
        serial_fallbacks = 0

        def score_subset(batch, indices) -> None:
            nonlocal serial_fallbacks
            try:
                state = ts.initialize_state(batch, model.device, model.dtype)
                values = model(state)["energy"]
                if hasattr(values, "detach"):
                    # GGNN returns [n, 1] (and can squeeze a singleton to a
                    # scalar), while the service contract is one flat total
                    # energy per input structure.
                    values = values.detach().reshape(-1).cpu().tolist()
                elif not isinstance(values, (list, tuple)):
                    values = [values]
                for orig_i, energy in zip(indices, values, strict=True):
                    energies[orig_i] = float(energy)
                return
            except Exception as exc:  # noqa: BLE001 - isolate bad member
                if _looks_like_cuda_oom(exc):
                    message = str(exc)[:200]
                    _release_cuda_cache(exc)
                    if len(batch) > 1:
                        mid = len(batch) // 2
                        score_subset(batch[:mid], indices[:mid])
                        score_subset(batch[mid:], indices[mid:])
                    else:
                        errors[str(indices[0])] = (
                            "CUDA out of memory after batch isolation: " + message
                        )
                    return
                if _looks_like_cuda_poison(exc):
                    raise
                _release_cuda_cache(exc)
                if len(batch) > 1:
                    mid = len(batch) // 2
                    score_subset(batch[:mid], indices[:mid])
                    score_subset(batch[mid:], indices[mid:])
                    return
                orig_i = indices[0]
                serial_fallbacks += 1
                print(
                    "[equflashv2 score] TorchSim singleton failed; "
                    f"falling back to UCalculator: {str(exc)[:200]}",
                    flush=True,
                )
                fallback_notes[str(orig_i)] = (
                    f"torch-sim singleton score failed; used ASE: {str(exc)[:200]}"
                )
                try:
                    atoms = batch[0]
                    atoms.calc = self.calc
                    energies[orig_i] = float(atoms.get_potential_energy())
                except Exception as serial_exc:  # noqa: BLE001
                    errors[str(orig_i)] = str(serial_exc)[:300]

        score_subset(atoms_list, idx_map)
        return {
            "backend": self.backend,
            "energies_ev": energies,
            "errors": errors,
            "batched": serial_fallbacks < len(atoms_list),
            "serial_fallbacks": serial_fallbacks,
            "fallback_notes": fallback_notes,
            "wall_s": time.perf_counter() - t0,
        }


BACKENDS = {
    "equflashv2": lambda: EquflashV2Backend(),
    "orb": lambda: OrbBackend("orb", "orb_v3_conservative_inf_omat"),
    "orb-mpa": lambda: OrbBackend("orb-mpa", "orb_v3_conservative_inf_mpa"),
    "eqv3": lambda: Eqv3Backend(),
    "eqv2": lambda: Fairchem1Backend(
        "eqv2", "eqV2_86M_omat_mp_salex.pt",
        26002.31,  # PLaID pre-estimate (85% of measured)
    ),
    "esen": lambda: Fairchem1Backend(
        "esen", "esen_30m_oam.pt",
        25402.31,  # PLaID pre-estimate
    ),
}
