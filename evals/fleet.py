"""Find the MLIP / band-gap servers that are up, by what they SERVE.

Every server answers ``GET /health`` with ``{"backend": "<name>", ...}``, so
the fleet is discovered by asking, never by assuming a port means a model. A
judge column labelled with the wrong model is the one failure a results table
cannot reveal, so judge.py additionally verifies the backend on every
evaluator it builds.

Replicas of one backend are returned together: ``RemoteMLIPEvaluator`` takes
a comma-separated relax URL list and keeps one relax in flight per replica,
which is how a track's relaxes are spread over every replica of a judge.
"""

from __future__ import annotations

import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

HOST = "127.0.0.1"
# Canonical ports (scripts/run_mlip_servers.sh) plus the replica ranges the
# launchers use. Scanning is cheap: a closed port fails in microseconds.
DEFAULT_PORTS: tuple[int, ...] = tuple(range(8300, 8340)) + tuple(range(8400, 8432))

# scripts/band_gap_server.py reports this backend name.
BAND_GAP_BACKEND_PREFIX = "bandgap"


@dataclass(frozen=True)
class Server:
    backend: str
    host: str
    port: int
    load_s: float | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def score_url(self) -> str:
        return f"{self.base_url}/score"

    @property
    def relax_url(self) -> str:
        return f"{self.base_url}/relax"


def probe(host: str, port: int, timeout_s: float = 3.0) -> Server | None:
    try:
        with urllib.request.urlopen(  # noqa: S310 — loopback only
            f"http://{host}:{port}/health", timeout=timeout_s
        ) as resp:
            payload = json.loads(resp.read().decode())
    except Exception:  # noqa: BLE001 — closed port, not-yet-ready, anything
        return None
    backend = payload.get("backend")
    if not backend:
        return None
    if payload.get("ready") is False:
        return None
    load_s = payload.get("load_s")
    return Server(
        backend=str(backend),
        host=host,
        port=port,
        load_s=float(load_s) if isinstance(load_s, (int, float)) else None,
    )


def discover(
    ports: tuple[int, ...] = DEFAULT_PORTS, host: str = HOST
) -> dict[str, list[Server]]:
    """backend name -> replicas (sorted by port)."""
    with ThreadPoolExecutor(max_workers=32) as pool:
        found = [s for s in pool.map(lambda p: probe(host, p), ports) if s]
    fleet: dict[str, list[Server]] = {}
    for s in sorted(found, key=lambda s: s.port):
        fleet.setdefault(s.backend, []).append(s)
    return fleet


def band_gap_server(fleet: dict[str, list[Server]]) -> Server | None:
    for backend, servers in fleet.items():
        if backend.startswith(BAND_GAP_BACKEND_PREFIX) and servers:
            return servers[0]
    return None


def relax_url_list(servers: list[Server]) -> str:
    return ",".join(s.relax_url for s in servers)


def describe(fleet: dict[str, list[Server]]) -> str:
    if not fleet:
        return "  (no servers found)"
    lines = []
    for backend, servers in fleet.items():
        ports = ", ".join(str(s.port) for s in servers)
        lines.append(f"  {backend:<20} x{len(servers)}  :{ports}")
    return "\n".join(lines)


def require(
    fleet: dict[str, list[Server]], backends: list[str], *, what: str
) -> list[str]:
    """Names of `backends` that are NOT up (empty list = all present)."""
    return [b for b in backends if not fleet.get(b)]
