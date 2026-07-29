#!/usr/bin/env python
"""Time every running MLIP backend against the same structures, in parallel.

The cluster counterpart of scripts/modal_bench_mlips.py: instead of building
one container image per model, it fires an identical workload at the warm
servers launched by scripts/run_mlip_servers.sh (equflashv2 + orb-mpa + eqv3 +
esen, one GPU each) and reports what each one costs. Because every backend
owns its own GPU, the fan-out is real parallelism — wall time for the whole
sweep is the slowest backend, not the sum.

What is measured, per backend:

  load_s              model construction (read from the server's /health,
                      i.e. cold-start cost paid once per server)
  score               single-point energy: latency for a batch of N cells and
                      the derived per-structure cost — this is what matrl's
                      ``evaluate_structure`` tool pays per call
  relax               FIRE + FrechetCellFilter relaxation (steps/fmax as in
                      the reward path) — the dominant cost of the RL reward
                      and of every judge pass
  batch scaling       score/relax repeated at several batch sizes, so the
                      batched-throughput advantage (torch-sim backends) is
                      visible instead of hidden behind a single number
  gpu_seconds         server-side busy GPU seconds attributable to this
                      sweep (from /stats, differenced before/after)
  gpu_mem_peak_mb     peak allocated GPU memory over the sweep (/stats)

Client-measured wall time and the server's own ``wall_s`` are both reported:
the gap is HTTP/serialization overhead, which matters when sizing how many
rollout workers one server can feed.

Usage:
    # everything currently up on the default ports
    .venv/bin/python scripts/bench_mlip_servers.py

    # explicit panel, 32 structures, batch-scaling curve
    .venv/bin/python scripts/bench_mlip_servers.py \
        --servers equflashv2@http://127.0.0.1:8300,esen@http://127.0.0.1:8303 \
        --n 32 --batches 1,8,32

    # relaxation settings matching the RL reward instead of the PLaID default
    .venv/bin/python scripts/bench_mlip_servers.py --steps 20 --fmax 0.1

Structures default to report-results/validation_r2/*.cif (the same real
DFT-validation cells modal_bench_mlips.py uses, so numbers are comparable);
--cif-glob points at any other set. Results print as a table and are written
to report-results/mlip_bench/local-<timestamp>.json.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SERVERS = (
    "equflashv2@http://127.0.0.1:8300,"
    "orb-mpa@http://127.0.0.1:8301,"
    "eqv3@http://127.0.0.1:8302,"
    "esen@http://127.0.0.1:8303"
)
DEFAULT_CIF_GLOB = str(REPO_ROOT / "report-results" / "validation_r2" / "*.cif")


# ------------------------------------------------------------------ http ---


def _get(url: str, timeout: float = 30.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310
            return json.loads(r.read().decode())
    except Exception:  # noqa: BLE001 — a missing /stats is not fatal
        return None


def _post(url: str, payload: dict, timeout: float) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310
        return json.loads(r.read().decode())


async def _apost(url: str, payload: dict, timeout: float) -> dict:
    """POST off the event loop, so backends really run concurrently."""
    return await asyncio.to_thread(_post, url, payload, timeout)


# ------------------------------------------------------------- workload ---


def load_cifs(pattern: str, n: int) -> tuple[list[str], list[str]]:
    paths = sorted(glob.glob(pattern))[:n]
    if not paths:
        raise SystemExit(f"no CIFs matched {pattern!r}")
    return [Path(p).read_text() for p in paths], [Path(p).name for p in paths]


def parse_servers(spec: str) -> list[tuple[str, str]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "@" not in item:
            raise SystemExit(f"--servers entry {item!r} must be backend@url")
        name, url = item.split("@", 1)
        out.append((name.strip(), url.strip().rstrip("/")))
    return out


def _stat_block(name: str, snap: dict | None) -> dict:
    if not snap:
        return {}
    ep = (snap.get("endpoints") or {}).get(name) or {}
    return {
        "wall_s": ep.get("wall_s", 0.0),
        "structures": ep.get("structures", 0),
        "gpu_seconds_busy": snap.get("gpu_seconds_busy", 0.0),
        "gpu_mem_peak_mb": snap.get("gpu_mem_peak_mb"),
    }


async def bench_one(
    backend: str,
    base_url: str,
    cifs: list[str],
    batches: list[int],
    steps: int,
    fmax: float,
    timeout: float,
) -> dict:
    """Run the full protocol against one server. Never raises: a failed
    backend is reported as an error row so the rest of the sweep still
    produces a table."""
    t_start = time.perf_counter()
    result: dict = {"backend": backend, "url": base_url}
    health = await asyncio.to_thread(_get, f"{base_url}/health")
    if not health:
        result["error"] = f"unreachable: {base_url}/health"
        return result
    served = health.get("backend")
    result["served_backend"] = served
    result["load_s"] = health.get("load_s")
    result["device"] = health.get("device")
    if served and served != backend:
        # Not fatal for a benchmark, but every number below would be
        # attributed to the wrong model if it went unsaid.
        result["warning"] = f"expected {backend}, server serves {served}"

    before = await asyncio.to_thread(_get, f"{base_url}/stats")

    # Warmup: first call pays lazy imports / CUDA graph capture / autotune.
    t_warm = time.perf_counter()
    try:
        await _apost(f"{base_url}/score", {"cifs": cifs[:1]}, timeout)
    except Exception as e:  # noqa: BLE001
        result["error"] = f"warmup failed: {str(e)[:200]}"
        return result
    result["warmup_s"] = round(time.perf_counter() - t_warm, 3)

    for endpoint in ("score", "relax"):
        rows = []
        for bs in batches:
            batch = cifs[:bs]
            if not batch:
                continue
            payload: dict = {"cifs": batch}
            if endpoint == "relax":
                payload |= {"steps": steps, "fmax": fmax}
            t0 = time.perf_counter()
            try:
                resp = await _apost(f"{base_url}/{endpoint}", payload, timeout)
            except Exception as e:  # noqa: BLE001
                rows.append({"batch": bs, "error": str(e)[:200]})
                continue
            client_s = time.perf_counter() - t0
            energies = resp.get("energies_ev") or []
            n_ok = sum(1 for e in energies if e is not None)
            rows.append({
                "batch": bs,
                "client_s": round(client_s, 3),
                "server_s": round(float(resp.get("wall_s") or 0.0), 3),
                "s_per_structure": round(client_s / len(batch), 4),
                "structures_per_s": round(len(batch) / client_s, 3),
                "ok": n_ok,
                "failed": len(batch) - n_ok,
                "batched": bool(resp.get("batched")),
                "overhead_s": round(
                    client_s - float(resp.get("wall_s") or 0.0), 3
                ),
            })
        result[endpoint] = rows

    # Total time this backend's arm occupied the sweep — the quantity the
    # parallel/serial comparison in print_table is built from.
    result["arm_wall_s"] = round(time.perf_counter() - t_start, 3)

    after = await asyncio.to_thread(_get, f"{base_url}/stats")
    if before is not None and after is not None:
        # Difference the cumulative counters so a long-lived server's earlier
        # traffic doesn't get billed to this sweep.
        result["compute"] = {
            "gpu_seconds_this_sweep": round(
                (after.get("gpu_seconds_busy") or 0.0)
                - (before.get("gpu_seconds_busy") or 0.0), 2,
            ),
            "gpu_mem_peak_mb": after.get("gpu_mem_peak_mb"),
            "gpu_name": after.get("gpu_name"),
            "server_uptime_s": after.get("uptime_s"),
        }
    return result


# --------------------------------------------------------------- report ---


def _best(rows: list[dict], key: str) -> dict | None:
    ok = [r for r in rows or [] if "error" not in r]
    return max(ok, key=lambda r: r.get(key) or 0) if ok else None


def print_table(results: list[dict], sweep_wall_s: float) -> None:
    print("\n=== per-structure cost (largest batch) ===")
    hdr = (f"{'backend':<12} {'load_s':>7} {'score s/str':>12} "
           f"{'relax s/str':>12} {'relax str/s':>12} {'GPU-s':>8} "
           f"{'peak MB':>9}  notes")
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        if "error" in r:
            print(f"{r['backend']:<12} {'ERROR':>7}  {r['error'][:60]}")
            continue
        s_best = _best(r.get("score"), "batch")
        x_best = _best(r.get("relax"), "batch")
        comp = r.get("compute") or {}
        notes = []
        if r.get("warning"):
            notes.append(r["warning"])
        if x_best and x_best.get("batched"):
            notes.append("batched")
        if x_best and x_best.get("failed"):
            notes.append(f"{x_best['failed']} failed")
        print(
            f"{r['backend']:<12} "
            f"{(r.get('load_s') or 0):>7.1f} "
            f"{(s_best or {}).get('s_per_structure', float('nan')):>12.4f} "
            f"{(x_best or {}).get('s_per_structure', float('nan')):>12.4f} "
            f"{(x_best or {}).get('structures_per_s', float('nan')):>12.3f} "
            f"{comp.get('gpu_seconds_this_sweep', 0):>8.1f} "
            f"{comp.get('gpu_mem_peak_mb') or 0:>9.0f}  "
            + ", ".join(notes)
        )

    print("\n=== batch scaling (s per structure) ===")
    for r in results:
        if "error" in r:
            continue
        for endpoint in ("score", "relax"):
            cells = " ".join(
                f"b{row['batch']}={row['s_per_structure']:.4f}"
                for row in (r.get(endpoint) or [])
                if "error" not in row
            )
            print(f"{r['backend']:<12} {endpoint:<6} {cells}")

    ok = [r for r in results if "error" not in r]
    if not ok:
        return

    # Parallel accounting: each arm's wall time is what that backend would
    # cost on its own; the sweep runs them on separate GPUs at once, so the
    # floor is the slowest arm and the saving is everything else.
    arms = [(r["backend"], r.get("arm_wall_s") or 0.0) for r in ok]
    serial_s = sum(w for _, w in arms)
    slowest_name, slowest_s = max(arms, key=lambda kv: kv[1])
    print("\n=== parallel sweep accounting ===")
    for name, w in sorted(arms, key=lambda kv: -kv[1]):
        print(f"{name:<12} arm wall {w:>8.1f}s")
    print(
        f"{'serial':<12} {serial_s:>13.1f}s   (sum of arms — one GPU, "
        f"one backend at a time)"
    )
    print(
        f"{'parallel':<12} {sweep_wall_s:>13.1f}s   (measured; floor is the "
        f"slowest arm, {slowest_name} at {slowest_s:.1f}s)"
    )
    print(f"{'speedup':<12} {serial_s / sweep_wall_s:>13.2f}x")

    def _relax_cost(r: dict) -> float:
        rows = [row for row in (r.get("relax") or []) if "error" not in row]
        # Compare at the largest batch each backend completed.
        return max(rows, key=lambda row: row["batch"])["s_per_structure"] if rows else 9e9

    ranked = sorted(ok, key=_relax_cost)
    if ranked and _relax_cost(ranked[0]) < 9e9:
        best, worst = ranked[0], ranked[-1]
        print(
            f"\nrelax cost per structure: {best['backend']} fastest "
            f"({_relax_cost(best):.4f}s), {worst['backend']} slowest "
            f"({_relax_cost(worst):.4f}s) — "
            f"{_relax_cost(worst) / max(_relax_cost(best), 1e-9):.1f}x apart"
        )


async def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--servers", default=DEFAULT_SERVERS,
                   help="backend@base_url,... (default: the run_mlip_servers.sh fleet)")
    p.add_argument("--n", type=int, default=16,
                   help="structures to load (default 16)")
    p.add_argument("--batches", default="",
                   help="comma-separated batch sizes (default: 1 and n)")
    p.add_argument("--steps", type=int, default=500,
                   help="relax steps (default 500 = PLaID/eval setting; "
                        "use 20 to time the RL reward path)")
    p.add_argument("--fmax", type=float, default=0.02,
                   help="relax force convergence (default 0.02)")
    p.add_argument("--timeout", type=float, default=3600.0)
    p.add_argument("--cif-glob", default=DEFAULT_CIF_GLOB)
    p.add_argument("--out-dir",
                   default=str(REPO_ROOT / "report-results" / "mlip_bench"))
    args = p.parse_args()

    servers = parse_servers(args.servers)
    cifs, names = load_cifs(args.cif_glob, args.n)
    batches = (
        [int(b) for b in args.batches.split(",") if b.strip()]
        if args.batches else sorted({1, len(cifs)})
    )
    batches = [b for b in batches if b <= len(cifs)]
    print(f"structures: {len(cifs)} from {args.cif_glob}")
    print(f"batches: {batches}   relax: steps={args.steps} fmax={args.fmax}")
    print(f"servers: {', '.join(f'{n}@{u}' for n, u in servers)}\n")

    t0 = time.perf_counter()
    results = await asyncio.gather(*(
        bench_one(name, url, cifs, batches, args.steps, args.fmax, args.timeout)
        for name, url in servers
    ))
    sweep_wall_s = time.perf_counter() - t0

    print_table(list(results), sweep_wall_s)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = out_dir / f"local-{stamp}.json"
    out.write_text(json.dumps({
        "timestamp": stamp,
        "host": os.uname().nodename,
        "structures": names,
        "batches": batches,
        "relax": {"steps": args.steps, "fmax": args.fmax},
        "sweep_wall_s": round(sweep_wall_s, 2),
        "results": list(results),
    }, indent=2))
    print(f"\nwrote {out}")

    if any("error" in r for r in results):
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
