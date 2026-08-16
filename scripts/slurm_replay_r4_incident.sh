#!/usr/bin/env bash
#SBATCH --job-name=matrl-r4-replay
#SBATCH --account=bhoc-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00
#SBATCH --output=runs/slurm-r4-incident-%j.log

set -euo pipefail

HARNESS_REPO="${SLURM_SUBMIT_DIR:?submit from the robust queue worktree}"
SOURCE_REPO="${MATRL_SOURCE_REPO:?set MATRL_SOURCE_REPO to the revision under test}"
SOURCE_LABEL="${MATRL_SOURCE_LABEL:-unknown}"
EXPECT_POISON="${MATRL_EXPECT_POISON:-0}"
INCIDENT_ARCHIVE=/u/axu3/.codex/attachments/c2138a6c-d524-4869-804f-38e8af103673/r4-rl-campaign-logs-20260811.zip

module purge
module load miniforge3-python
module load cuda/12.8

export MLIP_ENV_ROOT="$HARNESS_REPO/.mlip-envs-delta"
export MATRL_CLUSTER_CACHE_ROOT="$HARNESS_REPO/.cluster-cache/delta"
export HF_HOME="$MATRL_CLUSTER_CACHE_ROOT/huggingface"
export CONDA_PKGS_DIRS="$MATRL_CLUSTER_CACHE_ROOT/conda-pkgs"
export MATRL_CUDA126_HOME="$MATRL_CLUSTER_CACHE_ROOT/cuda126-build"
export MATRL_GCC12_HOME="$MATRL_CLUSTER_CACHE_ROOT/gcc12-build"
export XDG_CACHE_HOME="$MATRL_CLUSTER_CACHE_ROOT/xdg"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export WARP_CACHE_PATH="$XDG_CACHE_HOME/warp"
export MATRL_TORCH_CUDA_ARCH_LIST=9.0
export MATRL_FLASH_CUDA_ARCH_LIST=90
export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=220000
export MATRL_EQUFLASHV2_PROBE_ON_STARTUP=1
export MATRL_MLIP_SERVER_RELAX_MAX_BATCH=512
export MATRL_MLIP_SERVER_RELAX_QUEUE_CAPACITY=512

# Match the archived judge: one structure per client request and 32 requests
# continuously in flight. Eight independent evaluators x four flushers each
# reproduce the rolling arrival stream while the server owns one GPU executor.
export MATRL_MLIP_RELAX_MAX_BATCH=1
export MATRL_MLIP_RELAX_INFLIGHT=4
export MATRL_MLIP_TIMEOUT_S=1800
export MATRL_MLIP_RELAX_RETRIES="${MATRL_TEST_RETRIES:-7}"
export MATRL_MLIP_RELAX_RETRY_BACKOFF_S=10
export MATRL_MLIP_RELAX_RETRY_MAX_BACKOFF_S=60

PY="$MLIP_ENV_ROOT/equflashv2/bin/python"
PLAID_DATA="$MATRL_CLUSTER_CACHE_ROOT/plaid-data/train.csv"
TEST_PER_WORKER="${MATRL_TEST_PER_WORKER:-100}"
TEST_EXPECTED_INVALID="${MATRL_TEST_EXPECTED_INVALID:-5}"
TEST_INJECT_UNSUPPORTED_Z="${MATRL_TEST_INJECT_UNSUPPORTED_Z:-}"
test -x "$PY"
test -s "$PLAID_DATA"
test -r "$INCIDENT_ARCHIVE"

JOB_DIR="$HARNESS_REPO/runs/r4-incident-replay/${SOURCE_LABEL}-${SLURM_JOB_ID}"
export MLIP_RUN_DIR="$JOB_DIR/server"
export MATRL_MLIP_PENDING_DIR="$JOB_DIR/pending"
mkdir -p "$JOB_DIR" "$MLIP_RUN_DIR" "$MATRL_MLIP_PENDING_DIR"

cleanup() {
  set +e
  curl -sf --max-time 20 http://127.0.0.1:8300/stats > "$JOB_DIR/final-stats.json"
  tail -300 "$MLIP_RUN_DIR/equflashv2.log" > "$JOB_DIR/server-tail.log"
  cd "$SOURCE_REPO"
  bash scripts/run_mlip_servers.sh --train-only --stop
}
trap cleanup EXIT

echo "SOURCE_LABEL=$SOURCE_LABEL"
echo "SOURCE_COMMIT=$(git -C "$SOURCE_REPO" rev-parse HEAD)"
echo "HARNESS_COMMIT=$(git -C "$HARNESS_REPO" rev-parse HEAD)"
echo "INCIDENT_PROTOCOL=rolling-800,inflight-32,client-batch-1,steps-200,fmax-0.02"
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv

cd "$SOURCE_REPO"
bash scripts/run_mlip_servers.sh --train-only --gpus 0
curl -sf http://127.0.0.1:8300/health | tee "$JOB_DIR/start-health.json"

EXTRA_DRIVER_ARGS=()
if [ -n "$TEST_INJECT_UNSUPPORTED_Z" ]; then
  EXTRA_DRIVER_ARGS+=(--inject-unsupported-z "$TEST_INJECT_UNSUPPORTED_Z")
fi

set +e
PYTHONPATH="$SOURCE_REPO" "$PY" "$HARNESS_REPO/scripts/stress_mlip_queue.py" \
  --csv "$PLAID_DATA" \
  --workers 8 \
  --per-worker "$TEST_PER_WORKER" \
  --steps 200 \
  --fmax 0.02 \
  --relax-max-batch 1 \
  --round-robin \
  --worker-stagger 0 \
  --expected-invalid "$TEST_EXPECTED_INVALID" \
  --incident-zip "$INCIDENT_ARCHIVE" \
  --prime-incident-batch \
  --incident-gather-delay 0.5 \
  "${EXTRA_DRIVER_ARGS[@]}" \
  --comparison-mode \
  --output "$JOB_DIR/summary.json"
DRIVER_STATUS=$?
set -e

curl -sf --max-time 20 http://127.0.0.1:8300/stats | tee "$JOB_DIR/final-stats.json" || true
POISON_SIGNATURE=0
if rg -n -i 'device-side assert|index out of bounds|scattergatherkernel|cuda error' \
    "$MLIP_RUN_DIR/equflashv2.log" | tee "$JOB_DIR/poison-signatures.log"; then
  POISON_SIGNATURE=1
fi
RETAINED_POISON=0
if find "$MATRL_MLIP_PENDING_DIR" -type f -name 'poisoned_*.json' -print -quit \
    | grep -q .; then
  RETAINED_POISON=1
fi

echo "DRIVER_STATUS=$DRIVER_STATUS"
echo "POISON_SIGNATURE=$POISON_SIGNATURE"
echo "RETAINED_POISON=$RETAINED_POISON"

if [ "$EXPECT_POISON" = 1 ]; then
  if [ "$DRIVER_STATUS" -eq 0 ] || { [ "$POISON_SIGNATURE" -eq 0 ] && [ "$RETAINED_POISON" -eq 0 ]; }; then
    echo "historical positive control did not reproduce CUDA poisoning" >&2
    exit 1
  fi
  echo "R4_INCIDENT_POSITIVE_CONTROL_REPRODUCED=1"
else
  if [ "$DRIVER_STATUS" -ne 0 ] || [ "$POISON_SIGNATURE" -ne 0 ] || [ "$RETAINED_POISON" -ne 0 ]; then
    echo "incident replay failed or poisoned the current server" >&2
    exit 1
  fi
  echo "R4_INCIDENT_REPLAY_PASSED=1"
fi
