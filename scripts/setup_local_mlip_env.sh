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
    # flashTP fast kernels (public SNU-ARC release, ICML'25): 1.7-5x faster
    # than the cuequivariance fallback. Needs nvcc (CUDA toolkit 12+) on the
    # build host; kernels default to sm_80 (A100). Skip gracefully if absent.
    if command -v nvcc >/dev/null; then
      FTP_SRC="$ENV_ROOT/flashTP"
      [ -d "$FTP_SRC" ] || git clone --depth 1 \
        https://github.com/SNU-ARC/flashTP.git "$FTP_SRC"
      uv pip install --python "$PY" -r "$FTP_SRC/requirements.txt"
      CUDA_ARCH_LIST=80 "$PY" -m pip install "$FTP_SRC" --no-build-isolation \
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
