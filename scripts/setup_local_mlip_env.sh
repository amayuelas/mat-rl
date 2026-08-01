#!/usr/bin/env bash
# Build a per-backend uv venv for the local (no-Modal) MLIP server.
#
# Usage:
#   bash scripts/setup_local_mlip_env.sh <backend> [backend ...]
#     backend: orb | orb-mpa | eqv3 | eqv2 | esen | equflashv2
#
#   # the matrl fleet: training reward + the three held-out test judges
#   bash scripts/setup_local_mlip_env.sh equflashv2 orb-mpa eqv3 esen
#
# Pins EXACTLY mirror the corresponding modal.Image in
# scripts/modal_mlip_server.py (which itself mirrors modal_bench_mlips.py):
#   orb / orb-mpa : py3.12, torch-sim-atomistic[orb]==0.6.0
#   eqv3          : py3.11, torch 2.7.1 + equiformer_v3 fork (editable) + PyG
#   eqv2 / esen   : py3.11, torch 2.4.0+cu121, fairchem-core==1.10.0 (PLaID pins)
#   equflashv2    : py3.12, Samsung GGNN repo pins (torch 2.9.1+cu126)
#
# Cluster notes (see CLAUDE.md: never write big things to /local):
#   - Venvs + the git clone go under MLIP_ENV_ROOT (default: <repo>/.mlip-envs,
#     which on the cluster lives on /share since the repo does). If your repo
#     is on /local, set MLIP_ENV_ROOT to somewhere under
#     /share/edc/home/aamayuelasfernandez/.
#   - Before launching the server, export
#       HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
#     so model checkpoints cache on /share; MP_API_KEY (hull cache) comes
#     from the matrl .env as usual; eqv2/esen/eqv3 also need HF_TOKEN for
#     gated HF repos.
#   - Requires `uv` on PATH (https://docs.astral.sh/uv/).

set -euo pipefail

[ $# -ge 1 ] || {
  echo "usage: $0 <backend> [backend ...]" >&2
  echo "  backend: orb | orb-mpa | eqv3 | eqv2 | esen | equflashv2" >&2
  exit 1
}
for b in "$@"; do
  case "$b" in
    orb|orb-mpa|eqv3|eqv2|esen|equflashv2) ;;
    *) echo "unknown backend: $b" >&2; exit 1 ;;
  esac
done

# Several backends requested: build each in its own invocation so one
# failure doesn't leave the rest half-built (and the pins never mix).
if [ $# -gt 1 ]; then
  for b in "$@"; do
    echo "############ $b ############"
    bash "$0" "$b"
  done
  exit 0
fi

BACKEND="$1"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_ROOT="${MLIP_ENV_ROOT:-$REPO_ROOT/.mlip-envs}"
ENV_DIR="$ENV_ROOT/$BACKEND"
mkdir -p "$ENV_ROOT"

case "$BACKEND" in
  orb|orb-mpa|equflashv2) PYVER=3.12 ;;
  *)                      PYVER=3.11 ;;
esac

echo "==> creating venv $ENV_DIR (python $PYVER)"
uv venv --python "$PYVER" "$ENV_DIR"
PY="$ENV_DIR/bin/python"

case "$BACKEND" in
  orb|orb-mpa)
    # Mirrors orb_image: torch-sim 0.6.0 pulls in torch + orb-models.
    uv pip install --python "$PY" \
      "torch-sim-atomistic[orb]==0.6.0" pymatgen ase huggingface_hub \
      fastapi uvicorn
    ;;

  eqv3)
    # Mirrors eqv3_image: torch 2.7.1 stack + equiformer_v3 forked
    # fairchem-core (editable) + PyG wheels (best-effort, as on Modal).
    uv pip install --python "$PY" torch==2.7.1 torchvision torchaudio
    EQV3_SRC="$ENV_ROOT/equiformer_v3"
    if [ ! -d "$EQV3_SRC" ]; then
      git clone --depth 1 \
        https://github.com/atomicarchitects/equiformer_v3.git "$EQV3_SRC"
    fi
    uv pip install --python "$PY" -e "$EQV3_SRC/packages/fairchem-core"
    uv pip install --python "$PY" torch_geometric
    uv pip install --python "$PY" torch_scatter torch_sparse torch_cluster \
      -f https://data.pyg.org/whl/torch-2.7.0+cu126.html || true
    uv pip install --python "$PY" pymatgen ase huggingface_hub fastapi uvicorn
    uv pip install --python "$PY" scipy==1.14.1
    ;;

  eqv2|esen)
    # Mirrors fairchem1_image: PLaID's exact pins (fairchem v1 + torch-sim).
    uv pip install --python "$PY" torch==2.4.0 \
      --index-url https://download.pytorch.org/whl/cu121
    uv pip install --python "$PY" torch-scatter==2.1.2 torch-sparse==0.6.18 \
      -f https://data.pyg.org/whl/torch-2.4.0+cu121.html
    uv pip install --python "$PY" \
      fairchem-core==1.10.0 "torch-sim-atomistic>=0.3.0" \
      pymatgen==2025.1.9 numpy==1.26.4 ase fastapi uvicorn
    # fairchem 1.10 drags in an old huggingface_hub that masks gated-repo
    # auth errors as connection failures; upgrade it last so it wins.
    uv pip install --python "$PY" "huggingface_hub>=0.30"
    # fairchem 1.10's OCPCalculator imports scipy.special.sph_harm, removed
    # in scipy 1.15+; pin last so it wins (same pin as the eqv3 env).
    uv pip install --python "$PY" scipy==1.14.1
    ;;
  equflashv2)
    # Mirrors equflashv2_image: Samsung GGNN repo pins (torch 2.9.1 cu126,
    # cuequivariance wheels, fairchem-core 1.10 no-deps). flashTP submodule
    # is Samsung-internal; the public cuequivariance kernels are used.
    #
    # EL8 NOTE (glibc < 2.32): the prebuilt pt29cu126 torch_scatter /
    # torch_sparse wheels from data.pyg.org need GLIBC_2.32 and cannot load
    # on this cluster (glibc 2.28). fix_pyg_glibc below detects that and
    # rebuilds both from source using a conda-provided CUDA 12.6 compiler +
    # conda-forge GCC 12 (the system GCC 8.5 is too old for torch headers,
    # and /opt/rh/gcc-toolset-* are hollow stubs on this host).
    GGNN_SRC="$ENV_ROOT/ggnn-repo"
    if [ ! -d "$GGNN_SRC" ]; then
      git clone --depth 1 https://github.com/SamsungDS/GGNN.git "$GGNN_SRC"
    fi
    # GGNN's requirements.txt adds the pytorch cu126 extra index, which hosts
    # stale copies of common packages (requests, pymatgen); uv's default
    # first-index-wins strategy then fails resolution. unsafe-best-match
    # considers all indexes — acceptable here, both indexes are trusted.
    uv pip install --python "$PY" --index-strategy unsafe-best-match \
      -r "$GGNN_SRC/requirements.txt"
    uv pip install --python "$PY" --no-deps -r "$GGNN_SRC/requirements-no-deps.txt"
    uv pip install --python "$PY" --no-deps -e "$GGNN_SRC"
    uv pip install --python "$PY" torch-sim-atomistic==0.6.0 huggingface_hub \
      fastapi uvicorn

    # --- EL8 glibc fix: source-build torch_scatter/torch_sparse if the
    # prebuilt wheels cannot load (validated end-to-end on this cluster).
    if ! "$PY" -c "import torch_scatter" >/dev/null 2>&1; then
      echo "==> torch_scatter wheel unusable (old glibc?) — rebuilding from source"
      command -v conda >/dev/null || CONDA="/local/home/aamayuelasfernandez/anaconda3/bin/conda"
      CONDA="${CONDA:-conda}"
      export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-/share/edc/home/aamayuelasfernandez/conda-pkgs}"
      CUDA_TC="${MATRL_CUDA126_HOME:-/share/edc/home/aamayuelasfernandez/cuda126-build}"
      GCC_TC="${MATRL_GCC12_HOME:-/share/edc/home/aamayuelasfernandez/gcc12-build}"
      if [ ! -x "$CUDA_TC/bin/nvcc" ]; then
        "$CONDA" create -y -p "$CUDA_TC" --override-channels \
          -c nvidia/label/cuda-12.6.3 -c defaults \
          "cuda-nvcc=12.6.*" "cuda-cudart-dev=12.6.*" "cuda-cccl=12.6.*"
        "$CONDA" install -y -p "$CUDA_TC" --override-channels \
          -c nvidia/label/cuda-12.6.3 \
          libcusparse-dev libcublas-dev libcusolver-dev libcurand-dev
      fi
      # Canonical toolkit layout: conda keeps headers under targets/.
      [ -e "$CUDA_TC/include/cuda.h" ] || {
        [ -d "$CUDA_TC/include" ] && mv "$CUDA_TC/include" "$CUDA_TC/include.orig"
        ln -sfn targets/x86_64-linux/include "$CUDA_TC/include"
      }
      [ -e "$CUDA_TC/lib64" ] || ln -sfn targets/x86_64-linux/lib "$CUDA_TC/lib64"
      if [ ! -x "$GCC_TC/shim/g++" ]; then
        "$CONDA" create -y -p "$GCC_TC" --override-channels -c conda-forge "gxx_linux-64=12"
        mkdir -p "$GCC_TC/shim"
        ln -sf "$GCC_TC/bin/x86_64-conda-linux-gnu-gcc" "$GCC_TC/shim/gcc"
        ln -sf "$GCC_TC/bin/x86_64-conda-linux-gnu-gcc" "$GCC_TC/shim/cc"
        ln -sf "$GCC_TC/bin/x86_64-conda-linux-gnu-g++" "$GCC_TC/shim/g++"
        ln -sf "$GCC_TC/bin/x86_64-conda-linux-gnu-g++" "$GCC_TC/shim/c++"
      fi
      env PATH="$GCC_TC/shim:$CUDA_TC/bin:$PATH" \
          CC="$GCC_TC/shim/gcc" CXX="$GCC_TC/shim/g++" \
          CUDA_HOME="$CUDA_TC" \
          TORCH_CUDA_ARCH_LIST="${MATRL_TORCH_CUDA_ARCH_LIST:-8.0}" \
          MAX_JOBS=32 FORCE_CUDA=1 \
        bash -c "
          uv pip uninstall --python '$PY' torch-scatter torch-sparse || true
          uv pip install --python '$PY' --no-build-isolation --no-binary :all: torch-scatter==2.1.2
          uv pip install --python '$PY' --no-build-isolation --no-binary :all: torch-sparse==0.6.18
        "
      "$PY" -c "import torch_scatter, torch_sparse; print('source-built PyG extensions OK')"
    fi
    # flashTP fast kernels (public SNU-ARC release, ICML'25): 1.7-5x faster
    # than the cuequivariance fallback. Needs nvcc (CUDA toolkit 12+) on the
    # build host; kernels default to sm_80 (A100). Skip gracefully if absent.
    if command -v nvcc >/dev/null; then
      FTP_SRC="$ENV_ROOT/flashTP"
      [ -d "$FTP_SRC" ] || git clone --depth 1 \
        https://github.com/SNU-ARC/flashTP.git "$FTP_SRC"
      uv pip install --python "$PY" -r "$FTP_SRC/requirements.txt"
      CUDA_ARCH_LIST="${MATRL_FLASH_CUDA_ARCH_LIST:-80}" \
        uv pip install --python "$PY" "$FTP_SRC" --no-build-isolation \
        || echo "WARNING: flashTP build failed; equflashv2 will use the slower cuequivariance fallback"
    else
      echo "WARNING: nvcc not found; equflashv2 will use the slower cuequivariance fallback"
    fi
    ;;
esac

cat <<EOF

==> done: $ENV_DIR

Launch (reserved GPU example — pin via CUDA_VISIBLE_DEVICES or --device):

  export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
  CUDA_VISIBLE_DEVICES=7 $ENV_DIR/bin/python \\
      $REPO_ROOT/scripts/local_mlip_server.py --backend $BACKEND --port 8300

Then in the prime-rl launch env:

  export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
  export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
EOF
