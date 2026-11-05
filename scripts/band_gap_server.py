"""Band-gap prediction server: FastAPI + uvicorn, one warm MatterSim model.

Same shape as scripts/local_mlip_server.py — a warm model in its own venv on
its own port, spoken to over HTTP — because that is what makes the band-gap
tool usable at all. MatterSim requires ``e3nn>=0.5`` and the training env's
mace-torch pins ``e3nn==0.4.4``, so the two cannot share a process; over HTTP
they never have to. The training env needs no MatterSim, no e3nn and no
matching torch: it posts CIFs and reads floats.

Endpoints:
  POST /band_gap  {"cifs": [...]}
      -> {"backend", "band_gaps_ev": [float|null,...], "errors": {"<i>": msg},
          "wall_s": float}
  GET  /health -> {"backend", "ready": true, "device", "load_s", "checkpoint"}
  GET  /stats  -> cumulative request/structure counts and wall seconds, in the
                  shape `run_mlip_servers.sh --status` prints.

Deployment (one-time venv, then launch on a reserved GPU):

    uv venv .mlip-envs/mattersim --python 3.11
    uv pip install --python .mlip-envs/mattersim/bin/python \
        "mattersim>=1.2.3" fastapi uvicorn

    export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
    CUDA_VISIBLE_DEVICES=6 .mlip-envs/mattersim/bin/python \
        scripts/band_gap_server.py --port 8306

    # in the training env — no MatterSim needed there:
    export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap

Or as part of the fleet: `bash scripts/run_mlip_servers.sh --backends bandgap`.

The checkpoint is the fine-tuned band-gap head (weights/band_gap.pt, override
with MATRL_BAND_GAP_MODEL_PATH). The MatterSim backbone it sits on is
downloaded by MatterSim itself on first load.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import threading
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load_evaluator_module():
    """Load matrl/evaluators/mattersim_properties.py without importing matrl.

    ``matrl/__init__`` pulls in verifiers and chgnet, which this venv has no
    reason to carry — the module itself needs only MatterSim and pymatgen.
    """
    path = os.path.join(_REPO_ROOT, "matrl", "evaluators", "mattersim_properties.py")
    spec = importlib.util.spec_from_file_location("_matrl_mattersim_props", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_app(device: str):
    from fastapi import FastAPI

    props = _load_evaluator_module()
    checkpoint = (
        os.environ.get("MATRL_BAND_GAP_MODEL_PATH", "").strip()
        or os.path.join(_REPO_ROOT, "weights", "band_gap.pt")
    )
    print(f"[band_gap_server] loading {checkpoint} on {device} ...", flush=True)
    t0 = time.perf_counter()
    evaluator = props.BandGapEvaluator(checkpoint, device)
    load_s = time.perf_counter() - t0
    print(f"[band_gap_server] ready in {load_s:.1f}s", flush=True)

    app = FastAPI(title="matrl-band-gap")
    # One GPU and one model per process, and the model stashes its graph
    # embedding on the instance during the forward pass — concurrent requests
    # would read each other's. FastAPI dispatches sync endpoints to a thread
    # pool, so the lock is what keeps that safe (same reasoning as
    # local_mlip_server's _GPU_LOCK).
    lock = threading.Lock()
    counters = {"requests": 0, "structures": 0, "errors": 0, "wall_s": 0.0}
    # CUDA-context poisoning (2026-09-12 post-mortem): a device-side assert
    # from an unsupported element made EVERY later prediction fail for 55 RL
    # steps while /health kept saying ready. The evaluator now refuses such
    # elements before the GPU; this is the belt to that suspenders. Once an
    # error looks like a poisoned context, /health answers 503 and the process
    # exits with code 3 so the launcher's restart wrapper reloads a clean one.
    poison = {"reason": None}
    POISON_MARKERS = (
        "device-side assert", "CUDA error", "AcceleratorError",
        "illegal memory access", "CUBLAS_STATUS", "unspecified launch failure",
    )

    def _looks_poisoned(message: str) -> bool:
        return any(m in message for m in POISON_MARKERS)

    def _trip_poison(message: str) -> None:
        if poison["reason"] is not None:
            return
        poison["reason"] = message
        print(f"[band_gap_server] CUDA context poisoned: {message} — exiting 3 for restart",
              flush=True)
        # Let in-flight responses go out, then die; the wrapper restarts us.
        threading.Timer(2.0, lambda: os._exit(3)).start()

    @app.get("/health")
    async def health():
        body = {
            "backend": "bandgap-mattersim",
            "ready": poison["reason"] is None,
            "device": device,
            "load_s": round(load_s, 2),
            "checkpoint": str(checkpoint),
        }
        if poison["reason"] is not None:
            from fastapi.responses import JSONResponse

            body["error"] = poison["reason"]
            return JSONResponse(status_code=503, content=body)
        return body

    @app.get("/stats")
    async def stats() -> dict:
        # async, like local_mlip_server's: monitoring must not queue behind
        # GPU work, or a busy server is indistinguishable from a dead one.
        n = max(1, counters["structures"])
        return {
            "backend": "bandgap-mattersim",
            "load_s": round(load_s, 2),
            "endpoints": {
                "band_gap": {
                    "requests": counters["requests"],
                    "structures": counters["structures"],
                    "failed_structures": counters["errors"],
                    "wall_s": round(counters["wall_s"], 3),
                    "per_structure_s": {
                        "mean_s": round(counters["wall_s"] / n, 4)
                    },
                }
            },
        }

    @app.post("/band_gap")
    def band_gap(payload: dict) -> dict:
        """Predict a band gap per CIF. Per-index errors, never a 500.

        A single bad structure in a batch must not fail the batch: the client
        turns a null into one refused tool call, which costs the agent nothing
        and leaves every other rollout's number intact.
        """
        from pymatgen.core import Structure

        cifs = payload.get("cifs") or []
        gaps: list[float | None] = []
        errors: dict[str, str] = {}
        t0 = time.perf_counter()
        with lock:
            for i, cif in enumerate(cifs):
                try:
                    structure = Structure.from_str(cif, fmt="cif")
                    gaps.append(float(evaluator.predict(structure)))
                except Exception as exc:  # noqa: BLE001
                    gaps.append(None)
                    msg = f"{type(exc).__name__}: {exc}"
                    errors[str(i)] = msg
                    if _looks_poisoned(msg):
                        _trip_poison(msg)
        wall_s = time.perf_counter() - t0
        counters["requests"] += 1
        counters["structures"] += len(cifs)
        counters["errors"] += len(errors)
        counters["wall_s"] += wall_s
        return {
            "backend": "bandgap-mattersim",
            "band_gaps_ev": gaps,
            "errors": errors,
            "wall_s": round(wall_s, 4),
        }

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8306)
    parser.add_argument(
        "--host", default="127.0.0.1",
        help="bind address (default loopback; use 0.0.0.0 to expose)",
    )
    parser.add_argument(
        "--device", default="cuda",
        help='torch device, e.g. "cuda", "cuda:6", "cpu". On a shared host '
             "CUDA_VISIBLE_DEVICES=6 with --device cuda is the most robust "
             "way to pin the reserved GPU.",
    )
    args = parser.parse_args()

    import uvicorn

    uvicorn.run(build_app(args.device), host=args.host, port=args.port,
                log_level="info")


if __name__ == "__main__":
    main()
