#!/usr/bin/env bash
#SBATCH --job-name=matrl-mlip-queue
#SBATCH --account=bhoc-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00
#SBATCH --output=runs/slurm-mlip-queue-stress-%j.log

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:?submit from the robust-mlip worktree root}"
cd "$REPO"
mkdir -p runs

module purge
module load miniforge3-python
module load cuda/12.8

export MLIP_ENV_ROOT="$REPO/.mlip-envs-delta"
export MATRL_CLUSTER_CACHE_ROOT="$REPO/.cluster-cache/delta"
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
export MATRL_MLIP_RELAX_MAX_BATCH=256
export MATRL_MLIP_RELAX_INFLIGHT=4
export MATRL_MLIP_TIMEOUT_S=1800
export MATRL_MLIP_RELAX_RETRIES=7
export MATRL_MLIP_RELAX_RETRY_BACKOFF_S=10
export MATRL_MLIP_RELAX_RETRY_MAX_BACKOFF_S=60
export MAX_JOBS="${SLURM_CPUS_PER_TASK:-32}"

echo "TEST_COMMIT=$(git rev-parse HEAD)"
echo "TEST_HOST=$(hostname -f)"
python --version
nvcc --version | tail -4
nvidia-smi --query-gpu=index,name,uuid,memory.total,memory.free,driver_version --format=csv

if [ ! -x "$MLIP_ENV_ROOT/equflashv2/bin/python" ]; then
  echo "== building isolated equflashv2 environment =="
  bash scripts/delta_mlip.sh setup equflashv2
fi
UV="$MLIP_ENV_ROOT/.uv-bootstrap/bin/uv"
PY="$MLIP_ENV_ROOT/equflashv2/bin/python"
# Keep MatRL's broad dev stack out of the backend venv: mace-torch pins an
# older e3nn and the project allows NumPy 2, while GGNN requires exact
# e3nn==0.5.6 / numpy==1.26.4. Tests therefore get their own environment.
TEST_ENV="$REPO/.queue-test-venv"
if [ ! -x "$TEST_ENV/bin/python" ]; then
  "$UV" venv --python 3.12 "$TEST_ENV"
fi
"$UV" pip install --python "$TEST_ENV/bin/python" -e '.[dev]'
"$PY" -c 'import e3nn, numpy; assert e3nn.__version__ == "0.5.6"; assert numpy.__version__ == "1.26.4"'

echo "== targeted branch regression suite =="
"$TEST_ENV/bin/python" -m pytest \
  tests/test_remote_mlip.py \
  tests/test_mlip_service_stats.py \
  tests/test_rubric.py \
  -q
"$TEST_ENV/bin/python" -m py_compile scripts/stress_mlip_queue.py scripts/mlip_service_core.py

JOB_DIR="$REPO/runs/mlip-queue-stress/job-${SLURM_JOB_ID}"
export MLIP_RUN_DIR="$JOB_DIR/server"
export MATRL_MLIP_PENDING_DIR="$JOB_DIR/pending"
mkdir -p "$JOB_DIR" "$MLIP_RUN_DIR" "$MATRL_MLIP_PENDING_DIR"

PLAID_COMMIT=9ac91f07a263594bbaef1574efbf483a98152f0c
PLAID_DATA="$MATRL_CLUSTER_CACHE_ROOT/plaid-data/train.csv"
mkdir -p "$(dirname "$PLAID_DATA")"
if [ ! -s "$PLAID_DATA" ]; then
  curl -fL --retry 3 \
    "https://raw.githubusercontent.com/andaero/PLaID/$PLAID_COMMIT/data/basic/train.csv" \
    -o "$PLAID_DATA"
fi
STRESS_STEPS="${STRESS_STEPS:-20}"
STRESS_FMAX="${STRESS_FMAX:-0.1}"
echo "STRESS_STEPS=$STRESS_STEPS"
echo "STRESS_FMAX=$STRESS_FMAX"

cleanup() {
  set +e
  curl -sf --max-time 20 http://127.0.0.1:8300/stats > "$JOB_DIR/final-stats.json"
  tail -200 "$MLIP_RUN_DIR/equflashv2.log" > "$JOB_DIR/server-tail.log"
  bash scripts/delta_mlip.sh stop
}
trap cleanup EXIT

bash scripts/delta_mlip.sh start-training
curl -sf http://127.0.0.1:8300/health | tee "$JOB_DIR/start-health.json"

"$PY" scripts/stress_mlip_queue.py \
  --csv "$PLAID_DATA" \
  --workers 4 \
  --per-worker 256 \
  --steps "$STRESS_STEPS" \
  --fmax "$STRESS_FMAX" \
  --followers-delay 1.0 \
  --output "$JOB_DIR/summary.json"

curl -sf http://127.0.0.1:8300/stats | tee "$JOB_DIR/final-stats.json"
if rg -n -i 'device-side assert|index out of bounds|cublas|cuda error' \
    "$MLIP_RUN_DIR/equflashv2.log"; then
  echo "CUDA poison signature found in server log" >&2
  exit 1
fi
if find "$MATRL_MLIP_PENDING_DIR" -type f -name 'poisoned_*.json' -print -quit \
    | grep -q .; then
  echo "a poisoned batch was retained" >&2
  exit 1
fi

echo "QUEUE_STRESS_COMPLETE=1"
