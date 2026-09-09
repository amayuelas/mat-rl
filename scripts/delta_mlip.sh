#!/usr/bin/env bash
# Delta-specific entry point for the local MLIP services.
#
# Dependency pins remain in setup_local_mlip_env.sh, alongside the Modal image
# definitions they mirror. This wrapper only supplies Delta storage, tooling,
# and H200 (sm_90) build settings, keeping the legacy cluster configuration
# and Delta environments separate.
#
# Usage:
#   bash scripts/delta_mlip.sh setup [backend ...]  # default: all four
#   bash scripts/delta_mlip.sh start-training       # equflashv2 on GPU 0
#   bash scripts/delta_mlip.sh start-pool           # N equflashv2 replicas
#   bash scripts/delta_mlip.sh start [run_mlip_servers.sh options]
#   bash scripts/delta_mlip.sh status
#   bash scripts/delta_mlip.sh stop
#
# start-pool is the RL-training entry point: the reward relax is served one
# structure at a time, so throughput comes from running many replicas (see the
# --replicas note in run_mlip_servers.sh). Size it with:
#   MATRL_DELTA_MLIP_GPUS=5,6,7 MATRL_DELTA_MLIP_REPLICAS=12
# Both `status` and `stop` need the same two variables to address the pool.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export MLIP_ENV_ROOT="${MLIP_ENV_ROOT:-$REPO_ROOT/.mlip-envs-delta}"
export MLIP_RUN_DIR="${MLIP_RUN_DIR:-$REPO_ROOT/runs/mlip-servers-delta}"
export MATRL_CLUSTER_CACHE_ROOT="${MATRL_CLUSTER_CACHE_ROOT:-$REPO_ROOT/.cluster-cache/delta}"
export HF_HOME="${HF_HOME:-$MATRL_CLUSTER_CACHE_ROOT/huggingface}"
export CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-$MATRL_CLUSTER_CACHE_ROOT/conda-pkgs}"
export MATRL_CUDA126_HOME="${MATRL_CUDA126_HOME:-$MATRL_CLUSTER_CACHE_ROOT/cuda126-build}"
export MATRL_GCC12_HOME="${MATRL_GCC12_HOME:-$MATRL_CLUSTER_CACHE_ROOT/gcc12-build}"
export MATRL_TORCH_CUDA_ARCH_LIST="${MATRL_TORCH_CUDA_ARCH_LIST:-9.0}"
export MATRL_FLASH_CUDA_ARCH_LIST="${MATRL_FLASH_CUDA_ARCH_LIST:-90}"
# Calibrated on a Delta NVIDIA H200 (143771 MiB) with EquFlashV2-OAM.
# This conservative value is below the measured 226254.35 scaler and skips
# TorchSim's expensive startup memory probe while retaining some VRAM headroom.
export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER="${MATRL_EQUFLASHV2_MAX_MEMORY_SCALER:-220000}"

mkdir -p "$MLIP_ENV_ROOT" "$MLIP_RUN_DIR" "$HF_HOME" "$CONDA_PKGS_DIRS"

ensure_uv() {
  if command -v uv >/dev/null 2>&1; then
    return
  fi
  local bootstrap="$MLIP_ENV_ROOT/.uv-bootstrap"
  if [ ! -x "$bootstrap/bin/uv" ]; then
    echo "==> bootstrapping uv into $bootstrap"
    python -m venv "$bootstrap"
    "$bootstrap/bin/python" -m pip install uv
  fi
  export PATH="$bootstrap/bin:$PATH"
}

action="${1:-}"
[ -n "$action" ] || { sed -n '2,14p' "$0"; exit 1; }
shift

case "$action" in
  setup)
    ensure_uv
    if [ $# -eq 0 ]; then
      set -- equflashv2 orb-mpa eqv3 esen
    fi
    exec bash "$REPO_ROOT/scripts/setup_local_mlip_env.sh" "$@"
    ;;
  start-training)
    exec bash "$REPO_ROOT/scripts/run_mlip_servers.sh" \
      --train-only --gpus "${MATRL_DELTA_TRAIN_GPU:-0}" "$@"
    ;;
  start-pool)
    exec bash "$REPO_ROOT/scripts/run_mlip_servers.sh" \
      --train-only \
      --gpus "${MATRL_DELTA_MLIP_GPUS:-0}" \
      --replicas "${MATRL_DELTA_MLIP_REPLICAS:-1}" "$@"
    ;;
  start)
    exec bash "$REPO_ROOT/scripts/run_mlip_servers.sh" "$@"
    ;;
  status)
    # Still defaults to the whole fleet; add --train-only for a pool.
    exec bash "$REPO_ROOT/scripts/run_mlip_servers.sh" --status \
      --replicas "${MATRL_DELTA_MLIP_REPLICAS:-1}" "$@"
    ;;
  stop)
    exec bash "$REPO_ROOT/scripts/run_mlip_servers.sh" --stop \
      --replicas "${MATRL_DELTA_MLIP_REPLICAS:-1}" "$@"
    ;;
  *)
    echo "unknown action: $action (expected setup, start-training, start, status, or stop)" >&2
    exit 1
    ;;
esac
