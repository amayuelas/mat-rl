#!/usr/bin/env bash
#SBATCH --job-name=matrl-rollout-mlip
#SBATCH --account=bhoc-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --gpus-per-node=2
#SBATCH --time=01:00:00
#SBATCH --output=runs/slurm-rollout-mlip-%j.log

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:?submit this job from the mat-rl repository root}"
PRIME="${PRIME_RL_ROOT:-$(dirname "$REPO")/prime-rl-upgrade}"
HF_CACHE="$REPO/.cluster-cache/delta/huggingface"
MODEL="${MATRL_SMOKE_MODEL:-Qwen/Qwen3.5-4B}"
OUT="$REPO/runs/smoke-mlip-rollouts/job-${SLURM_JOB_ID}"
VLLM_PORT=8311

# FlashInfer compiles a small sampling extension during vLLM startup and
# resolves the ninja executable through PATH.
export PATH="$PRIME/.venv/bin:$PATH"

mkdir -p "$OUT" "$REPO/.cluster-cache/delta/runtime-home"
cd "$REPO"

export HF_HOME="$HF_CACHE"
export HOME="$REPO/.cluster-cache/delta/runtime-home"
export XDG_CACHE_HOME="$HOME/.cache"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" \
  "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"

: "${MP_API_KEY:?export a Materials Project API key before sbatch}"
export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
export MATRL_RELAX_STEPS=20
export MATRL_EVALUATE_RELAX=1
export MATRL_MLIP_RELAX_MAX_BATCH=512
export MATRL_MLIP_SERVER_RELAX_MAX_BATCH=512
# H200 calibration from the 1,000-structure PLaID sweep.
export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=220000
# MACE is an informational property path here; keep both H200s dedicated to
# vLLM and EquFlashV2 during this concurrency test.
export MACE_DEVICE=cpu

echo "== GPUs =="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

export MLIP_RUN_DIR="$OUT/mlip-server"
export MATRL_DELTA_TRAIN_GPU=1
bash scripts/delta_mlip.sh start-training

CUDA_VISIBLE_DEVICES=0 "$PRIME/.venv/bin/vllm" serve "$MODEL" \
  --served-model-name eval-model \
  --port "$VLLM_PORT" \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.7 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  >"$OUT/vllm.log" 2>&1 &
VLLM_PID=$!

cleanup() {
  kill "$VLLM_PID" 2>/dev/null || true
  bash scripts/delta_mlip.sh stop --train-only 2>/dev/null || true
}
trap cleanup EXIT

echo "== waiting for vLLM =="
for _ in $(seq 1 180); do
  if curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" | grep -q eval-model; then
    break
  fi
  kill -0 "$VLLM_PID" 2>/dev/null || {
    echo "vLLM died during startup"
    tail -100 "$OUT/vllm.log"
    exit 1
  }
  sleep 5
done
curl -sf "http://127.0.0.1:${VLLM_PORT}/v1/models" | grep -q eval-model

echo "== pre-rollout MLIP stats =="
curl -sf http://127.0.0.1:8300/stats | tee "$OUT/mlip-stats-before.json"

export DUMMY_KEY=local
SAMPLING='{"extra_body":{"chat_template_kwargs":{"enable_thinking":false}}}'
ENV_ARGS='{"eval_split":"val","max_eval_rows":4,"max_turns":10,"max_evaluations":8,"system_prompt_suffix":"You must propose candidates, call evaluate_structure on promising candidates, and submit the best evaluated candidate."}'

echo "== 32 concurrent real multi-turn rollouts =="
"$PRIME/.venv/bin/vf-eval" matrl-multiturn \
  -m eval-model \
  -b "http://127.0.0.1:${VLLM_PORT}/v1" \
  -k DUMMY_KEY \
  -n 4 -r 8 \
  --max-tokens 4096 \
  --save-results --disable-tui \
  --sampling-args "$SAMPLING" \
  -a "$ENV_ARGS" \
  --output-dir "$OUT/eval" \
  2>&1 | tee "$OUT/vf-eval.log"

echo "== post-rollout MLIP stats =="
curl -sf http://127.0.0.1:8300/stats | tee "$OUT/mlip-stats-after.json"
echo
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv
find "$OUT/eval" -name results.jsonl -print
