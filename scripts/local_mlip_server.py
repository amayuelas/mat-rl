"""Local (no-Modal) MLIP scoring/relaxation server: FastAPI + uvicorn.

Serves the same backends and the exact same request/response contract as the
Modal service (scripts/modal_mlip_server.py), but as a plain long-running
process on a host you control — e.g. a cluster node with a reserved GPU.
All backend logic comes from scripts/mlip_service_core.py.

Endpoints:
  POST /score  {"cifs": [...]}
      -> {"backend", "energies_ev": [float|null,...], "errors": {"<i>": msg},
          "wall_s": float}
  POST /relax  {"cifs": [...], "steps": 500, "fmax": 0.02}
      -> {"backend", "energies_ev", "relaxed_cifs", "errors",
          "batched": bool, "wall_s": float}
  GET  /health -> {"backend", "ready": true, "device", "load_s"}
  GET  /stats  -> cumulative timing/compute for this process: per-endpoint
                  request/structure counts, wall seconds, per-structure
                  latency percentiles, GPU-seconds busy, peak GPU memory.

Backend policy (see README "MLIP backends"): equflashv2 serves the RL
training reward; orb-mpa + eqv3 + esen serve as held-out test judges, so no
judge shares weights or training data with the reward model. Launch the whole
fleet — one backend per GPU — with scripts/run_mlip_servers.sh, and time them
against each other with scripts/bench_mlip_servers.py.

The model loads ONCE at startup and stays in GPU memory; requests are
served from the warm process (mirror of Modal's @modal.enter semantics).

Cluster (no Modal) deployment
-----------------------------
1. One-time per backend, build an isolated venv mirroring the Modal image
   pins (venvs should live on /share, not /local — see the script):

       bash scripts/setup_local_mlip_env.sh orb-mpa

2. Launch on the reserved GPU (either pinning style works):

       export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
       CUDA_VISIBLE_DEVICES=7 .mlip-envs/orb-mpa/bin/python \
           scripts/local_mlip_server.py --backend orb-mpa --port 8300
       # or: --device cuda:7 without CUDA_VISIBLE_DEVICES

3. Point matrl at it in the prime-rl launch env (matrl's RemoteMLIP
   already switches on MATRL_MLIP_SCORE_URL — no code change needed):

       export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
       export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
       export MATRL_MLIP_EXPECT_BACKEND=equflashv2   # fail fast on a mismatch

   MATRL_MLIP_EXPECT_BACKEND makes build_remote_mlip() check /health at
   startup and refuse to run if the server on that port is serving a
   different model — without it, pointing at a stale judge server silently
   trains the policy against the wrong reward.

   MP_API_KEY (for the hull cache) comes from the matrl .env as usual;
   gated backends (eqv2/esen, eqv3 ckpt repo) additionally need HF_TOKEN
   exported in the server's environment.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading

# Import the core from this file's directory regardless of cwd.
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from mlip_service_core import BACKENDS  # noqa: E402


def build_app(backend_name: str, device: str):
    from fastapi import FastAPI

    impl = BACKENDS[backend_name]()
    print(f"[local_mlip_server] loading backend={backend_name} device={device} ...")
    load_s = impl.load_timed(device=device)
    print(f"[local_mlip_server] backend={backend_name} ready in {load_s:.1f}s")

    app = FastAPI(title=f"matrl-mlip-local-{backend_name}")
    app.state.mlip_impl = impl

    @app.get("/health")
    async def health() -> dict:
        """Identity + readiness. Clients (RemoteMLIPEvaluator's
        MATRL_MLIP_EXPECT_BACKEND check) use `backend` to refuse to train or
        judge against the wrong model."""
        return {
            "backend": impl.backend,
            "ready": not impl.restart_requested,
            "restart_requested": impl.restart_requested,
            "device": device,
            "load_s": round(load_s, 2),
            "supported_atomic_numbers": (
                sorted(impl.supported_atomic_numbers)
                if impl.supported_atomic_numbers is not None
                else None
            ),
            "relax": impl.stats_snapshot()["relax_dispatcher"],
        }

    @app.get("/stats")
    async def stats() -> dict:
        """Cumulative timing/compute accounting for this warm process.

        async (and /health above) so monitoring never queues behind GPU work:
        a sync endpoint runs in FastAPI's threadpool, and when every thread is
        blocked on _GPU_LOCK a plain /stats poll times out — which is exactly
        how a stalled reward server looks identical to a dead one.
        """
        return impl.stats_snapshot()

    # One GPU per process, so GPU work must be serialized. score/relax are sync
    # endpoints, which FastAPI dispatches to a ~40-thread pool; without this
    # lock ~40 relaxes run concurrently on one device and thrash it. Measured
    # on equflashv2/A100: a solo 20-step relax is ~2.2s, but under a live eval
    # grid's rollout concurrency per-request wall hit 275-620s while the GPU
    # sat ~96% IDLE — pure contention, ~26x throughput lost. Serializing keeps
    # per-request compute at ~2.2s and throughput at ~0.45 structures/s.
    #
    # Note for anyone reading /stats: wall_s is recorded INSIDE serve_*, i.e.
    # with the lock already held, so per_structure_s now reports true compute
    # and excludes queue wait. Queue pressure shows up as structures/uptime,
    # not as latency.
    _GPU_LOCK = threading.Lock()

    # NOT DONE: capping anyio's thread limiter to 1 token. Tried, measured
    # WORSE (4 concurrent relaxes: 165s total / 0.024 struct/s, vs 96s /
    # 0.042 with the lock alone) — all four completed simultaneously rather
    # than serializing, so it did not do what it looks like it should. Left
    # here so nobody re-tries it as an obvious fix.
    @app.post("/score")
    def score(payload: dict) -> dict:
        with _GPU_LOCK:
            return impl.serve_score(payload)

    # /relax deliberately does NOT take _GPU_LOCK. serve_relax hands the request
    # to _RelaxDispatcher, whose whole purpose is to let requests accumulate
    # while the GPU is busy and drain them as ONE physical batch. Holding
    # _GPU_LOCK here blocks request N+1 from even entering submit() until N has
    # returned, so _pending never exceeds one ticket and every "batch" is a
    # batch of one — measured 2026-08-07: 48 concurrent relaxes produced 48
    # physical batches, max_requests_per_batch=1, a 1.2x speedup that was pure
    # pipelining rather than batching.
    #
    # GPU access is still serialized: _execute_relax takes impl._execution_lock,
    # and the dispatcher runs a single worker thread. The lock is simply at the
    # wrong layer — after coalescing instead of before it. /score keeps the lock
    # because it has no dispatcher.
    @app.post("/relax")
    def relax(payload: dict) -> dict:
        return impl.serve_relax(payload)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--backend", required=True, choices=sorted(BACKENDS),
        help="MLIP backend to serve (one warm model per process)",
    )
    parser.add_argument("--port", type=int, default=8300)
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="bind address (default loopback; use 0.0.0.0 to expose)",
    )
    parser.add_argument(
        "--device", default="cuda",
        help='torch device, e.g. "cuda", "cuda:7", "cpu". On a shared host '
             "CUDA_VISIBLE_DEVICES=7 with --device cuda is the most robust "
             "way to pin the reserved GPU.",
    )
    args = parser.parse_args()

    import uvicorn

    app = build_app(args.backend, args.device)

    def _replace_process(reason: str) -> None:
        """Re-exec after the poison response has had time to reach clients."""
        delay_s = max(
            0.1, float(os.environ.get("MATRL_MLIP_RESTART_DELAY_S", "1.0"))
        )

        def _reexec() -> None:
            print(
                f"[local_mlip_server] replacing poisoned process: {reason}",
                flush=True,
            )
            argv = [sys.executable, os.path.abspath(sys.argv[0]), *sys.argv[1:]]
            try:
                os.execv(sys.executable, argv)
            except BaseException as exc:
                # A poisoned process must never resume serving if replacement
                # itself fails. The external guard/scheduler can replace this
                # explicit failure exit.
                print(f"[local_mlip_server] re-exec failed: {exc}", flush=True)
                os._exit(70)

        timer = threading.Timer(delay_s, _reexec)
        timer.daemon = True
        timer.start()

    app.state.mlip_impl.set_restart_callback(_replace_process)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
