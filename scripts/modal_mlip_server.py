"""Persistent, batched MLIP scoring service on Modal (thin wrapper).

All backend logic lives in scripts/mlip_service_core.py (framework-free);
this file only wires it into Modal: per-backend images, warm GPU containers,
FastAPI endpoints, HF-cache volume, and the env-gated HF secret. For running
the same backends WITHOUT Modal (e.g. on a cluster host with a reserved
GPU), see scripts/local_mlip_server.py.

One warm GPU container per backend holds the model in memory and serves:

  POST /score  {"cifs": [...]}                    -> {"energies_ev": [...], "errors": {...}}
  POST /relax  {"cifs": [...], "steps": 50, "fmax": 0.02}
               -> {"energies_ev": [...], "relaxed_cifs": [...], "errors": {...}}

Design (first-principles, 2026-07-22):
- PERSISTENT: model loads once per container (@modal.enter), stays in GPU
  memory across requests. scaledown_window keeps the container warm between
  RL steps.
- BATCHED where it pays: /relax uses torch-sim batched FIRE when the
  backend's stack supports it (orb, eqv2, esen), else serial ASE FIRE
  (eqv3 fork). /score micro-batches all structures in one request;
  cross-request continuous batching can be added via modal.concurrent +
  a queue later.
- ISOLATED: each backend gets its own image, so eqv3's forked fairchem,
  the fairchem-1.10 legacy stack, and orb's py3.12 stack never conflict —
  this is the reason the MLIP lives behind a service boundary instead of
  inside the prime-rl venv.
- The service returns RAW total energies (eV) + relaxed structures only.
  Formation energy / e_above_hull stay in matrl (MPConvexHullCache), so the
  hull reference lives in exactly one place.

Deploy:
    MODAL_PROFILE=andxu uvx modal deploy scripts/modal_mlip_server.py
Then set MATRL_MLIP_URL to the printed endpoint for the chosen backend
(see matrl/evaluators/remote_mlip.py).

Backends: orb, orb-mpa (recommended for MP hull), eqv3, eqv2, esen, equflashv2. eqv2/esen (fairchem-1.10 stack,
PLaID pins) are code-ready but not deployable until the HF token gains
gated-repo scope for fairchem/OMAT24.

Cluster (no Modal) deployment: see the docstring of
scripts/local_mlip_server.py.
"""

from __future__ import annotations

import os
import threading

import modal

# The framework-free core lives next to this file; each image mounts it at
# /root/mlip_service_core.py so containers can `import mlip_service_core`
# (/root is the container cwd and on sys.path).
_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_CORE_LOCAL = os.path.join(_SCRIPTS_DIR, "mlip_service_core.py")
_CORE_REMOTE = "/root/mlip_service_core.py"

GPU = os.environ.get("MATRL_MLIP_GPU", "A100")

app = modal.App("matrl-mlip-server")

hf_cache = modal.Volume.from_name("matrl-hf-cache", create_if_missing=True)
HF_CACHE_MOUNT = "/root/.cache/huggingface"

# Gated-repo backends (eqv2/esen) need HF_TOKEN inside the container.
# Deploy with MATRL_ATTACH_HF_SECRET=1 after `modal secret create huggingface
# HF_TOKEN=...` (scripts/finish_esen_eqv2.sh does both).
_HF_SECRETS = (
    [modal.Secret.from_name("huggingface")]
    if os.environ.get("MATRL_ATTACH_HF_SECRET")
    else []
)

# Images mirror scripts/modal_bench_mlips.py (single source of truth for pins
# is fine to duplicate here for now; consolidate if they drift). Each image
# adds mlip_service_core.py last so containers can import it.
orb_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch-sim-atomistic[orb]==0.6.0", "pymatgen", "ase",
                 "huggingface_hub", "fastapi[standard]")
    .add_local_file(_CORE_LOCAL, _CORE_REMOTE)
)

eqv3_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.7.1", "torchvision", "torchaudio")
    .run_commands(
        "git clone --depth 1 https://github.com/atomicarchitects/equiformer_v3.git /root/equiformer_v3",
        "pip install -e /root/equiformer_v3/packages/fairchem-core",
        "pip install torch_geometric",
        "pip install torch_scatter torch_sparse torch_cluster "
        "-f https://data.pyg.org/whl/torch-2.7.0+cu126.html || true",
    )
    .pip_install("pymatgen", "ase", "huggingface_hub", "fastapi[standard]")
    .pip_install("scipy==1.14.1")
    .add_local_file(_CORE_LOCAL, _CORE_REMOTE)
)

# eqV2 + eSEN: PLaID's exact pins (fairchem v1 API + torch-sim), mirrors
# scripts/modal_bench_mlips.py fairchem1_image.
fairchem1_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.4.0", index_url="https://download.pytorch.org/whl/cu121")
    .run_commands(
        "pip install torch-scatter==2.1.2 torch-sparse==0.6.18 "
        "-f https://data.pyg.org/whl/torch-2.4.0+cu121.html"
    )
    .pip_install(
        "fairchem-core==1.10.0",
        "torch-sim-atomistic>=0.3.0",
        "pymatgen==2025.1.9",
        "numpy==1.26.4",
        "ase",
        "fastapi[standard]",
    )
    # fairchem 1.10 drags in an old huggingface_hub that masks gated-repo
    # auth errors as connection failures; upgrade it last so it wins.
    .pip_install("huggingface_hub>=0.30")
    # fairchem 1.10's OCPCalculator imports scipy.special.sph_harm, removed
    # in scipy 1.15+; pin last so it wins (same pin as eqv3_image).
    .pip_install("scipy==1.14.1")
    .add_local_file(_CORE_LOCAL, _CORE_REMOTE)
)

# Samsung GGNN EquFlashV2 ("equflashv2"): py3.12, torch 2.9.1 cu126,
# fairchem 1.10 no-deps, torch-sim 0.6 (README-tested pairing). flashTP
# submodule is Samsung-internal; public cuequivariance kernels are used.
equflashv2_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12"
    )
    # clang: Modal's add_python interpreter links C extensions via clang++.
    # CUDA-devel base provides nvcc for the flashTP kernel build (public
    # SNU-ARC release; 5.4x batched speedup vs the cuequivariance fallback).
    .apt_install("git", "clang")
    .run_commands(
        "git clone --depth 1 https://github.com/SamsungDS/GGNN.git /root/ggnn-repo",
        "pip install -r /root/ggnn-repo/requirements.txt",
        "pip install --no-deps -r /root/ggnn-repo/requirements-no-deps.txt",
        "pip install --no-deps -e /root/ggnn-repo",
        "git clone --depth 1 https://github.com/SNU-ARC/flashTP.git /root/flashTP",
        "pip install -r /root/flashTP/requirements.txt",
        "CUDA_ARCH_LIST=80 pip install /root/flashTP --no-build-isolation",
        'python -c "import flashTP_e3nn; print(\'flashTP OK\')"',
    )
    .pip_install("torch-sim-atomistic==0.6.0", "huggingface_hub",
                 "fastapi[standard]")
    .add_local_file(_CORE_LOCAL, _CORE_REMOTE)
)


class _ModalWrapper:
    """Shared endpoint plumbing; subclasses set core_backend (registry key)."""

    core_backend = ""

    def _enter(self):
        import mlip_service_core as _core  # container-side import

        self.impl = _core.BACKENDS[self.core_backend]()

        def _replace_container(reason: str) -> None:
            # Modal replaces a terminated container on the client's retry.
            # Delay briefly so the explicit poison response can be delivered;
            # a transport race is still safe because the request is retained.
            def _exit() -> None:
                print(f"[modal_mlip_server] replacing poisoned container: {reason}")
                os._exit(70)

            timer = threading.Timer(1.0, _exit)
            timer.daemon = True
            timer.start()

        self.impl.set_restart_callback(_replace_container)
        # load_timed records model-construction time into impl.stats, so cold
        # start shows up in the same accounting as request wall time.
        self.impl.load_timed(device="cuda")
        hf_cache.commit()


@app.cls(
    image=orb_image,
    gpu=GPU,
    volumes={HF_CACHE_MOUNT: hf_cache},
    scaledown_window=600,
    timeout=3600,
)
class OrbServer(_ModalWrapper):
    """omat-referenced orb v3 (PLaID-benchmark comparability)."""

    core_backend = "orb"

    @modal.enter()
    def enter(self):
        self._enter()

    @modal.fastapi_endpoint(method="POST")
    def score(self, payload: dict) -> dict:
        return self.impl.serve_score(payload)

    @modal.fastapi_endpoint(method="POST")
    def relax(self, payload: dict) -> dict:
        return self.impl.serve_relax(payload)

    @modal.fastapi_endpoint(method="GET")
    def stats(self) -> dict:
        return self.impl.stats_snapshot()


@app.cls(
    image=eqv3_image,
    gpu=GPU,
    volumes={HF_CACHE_MOUNT: hf_cache},
    scaledown_window=600,
    timeout=3600,
)
class Eqv3Server(_ModalWrapper):
    core_backend = "eqv3"

    @modal.enter()
    def enter(self):
        self._enter()

    @modal.fastapi_endpoint(method="POST")
    def score(self, payload: dict) -> dict:
        return self.impl.serve_score(payload)

    @modal.fastapi_endpoint(method="POST")
    def relax(self, payload: dict) -> dict:
        # eqv3's forked stack has no working torch-sim pairing yet: serial.
        return self.impl.serve_relax(payload)

    @modal.fastapi_endpoint(method="GET")
    def stats(self) -> dict:
        return self.impl.stats_snapshot()


@app.cls(
    image=fairchem1_image,
    gpu=GPU,
    volumes={HF_CACHE_MOUNT: hf_cache},
    scaledown_window=600,
    timeout=3600,
    secrets=_HF_SECRETS,
)
class Eqv2Server(_ModalWrapper):
    core_backend = "eqv2"

    @modal.enter()
    def enter(self):
        self._enter()

    @modal.fastapi_endpoint(method="POST")
    def score(self, payload: dict) -> dict:
        return self.impl.serve_score(payload)

    @modal.fastapi_endpoint(method="POST")
    def relax(self, payload: dict) -> dict:
        return self.impl.serve_relax(payload)

    @modal.fastapi_endpoint(method="GET")
    def stats(self) -> dict:
        return self.impl.stats_snapshot()


@app.cls(
    image=fairchem1_image,
    gpu=GPU,
    volumes={HF_CACHE_MOUNT: hf_cache},
    scaledown_window=600,
    timeout=3600,
    secrets=_HF_SECRETS,
)
class EsenServer(_ModalWrapper):
    core_backend = "esen"

    @modal.enter()
    def enter(self):
        self._enter()

    @modal.fastapi_endpoint(method="POST")
    def score(self, payload: dict) -> dict:
        return self.impl.serve_score(payload)

    @modal.fastapi_endpoint(method="POST")
    def relax(self, payload: dict) -> dict:
        return self.impl.serve_relax(payload)

    @modal.fastapi_endpoint(method="GET")
    def stats(self) -> dict:
        return self.impl.stats_snapshot()


@app.cls(
    image=orb_image,
    gpu=GPU,
    volumes={HF_CACHE_MOUNT: hf_cache},
    scaledown_window=600,
    timeout=3600,
)
class OrbMpaServer(_ModalWrapper):
    """ORB v3 conservative-inf-mpa — MPtrj+sAlex reference, the variant to
    use against the Materials Project hull (see OrbServer note)."""

    core_backend = "orb-mpa"

    @modal.enter()
    def enter(self):
        self._enter()

    @modal.fastapi_endpoint(method="POST")
    def score(self, payload: dict) -> dict:
        return self.impl.serve_score(payload)

    @modal.fastapi_endpoint(method="POST")
    def relax(self, payload: dict) -> dict:
        return self.impl.serve_relax(payload)

    @modal.fastapi_endpoint(method="GET")
    def stats(self) -> dict:
        return self.impl.stats_snapshot()


@app.cls(
    image=equflashv2_image,
    gpu=GPU,
    volumes={HF_CACHE_MOUNT: hf_cache},
    scaledown_window=600,
    timeout=3600,
)
class EquflashV2Server(_ModalWrapper):
    """Samsung GGNN EquFlashV2-OAM (figshare checkpoint, public download)."""

    core_backend = "equflashv2"

    @modal.enter()
    def enter(self):
        self._enter()

    @modal.fastapi_endpoint(method="POST")
    def score(self, payload: dict) -> dict:
        return self.impl.serve_score(payload)

    @modal.fastapi_endpoint(method="POST")
    def relax(self, payload: dict) -> dict:
        return self.impl.serve_relax(payload)

    @modal.fastapi_endpoint(method="GET")
    def stats(self) -> dict:
        return self.impl.stats_snapshot()
