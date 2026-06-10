#!/bin/bash
# Run the 4-way eval grid (single/multi-turn x ID/OOD) against a locally
# vLLM-served model. Usage: run_local_model_evals.sh <model-id-or-path> <outdir-name>
set -euo pipefail
MODEL="$1"
OUT="$2"
PORT=8311
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu
export DUMMY_KEY=local

mkdir -p "$ROOT/runs/$OUT"
CUDA_VISIBLE_DEVICES=0 "$UPGRADE/.venv/bin/vllm" serve "$MODEL" \
  --served-model-name eval-model --port $PORT --max-model-len 32768 \
  --gpu-memory-utilization 0.5 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  > "$ROOT/runs/$OUT/vllm.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 120); do
  curl -s "localhost:$PORT/v1/models" | grep -q eval-model && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "vllm server died"; exit 1; }
  sleep 5
done
curl -s "localhost:$PORT/v1/models" | grep -q eval-model || { echo "server never came up"; exit 1; }
echo "server up"

cd "$ROOT" && source .venv/bin/activate
WBM='{"wbm_parquet": "data/wbm/wbm-initial-structures.parquet"}'
COMMON=(-m eval-model -b "http://localhost:$PORT/v1" -k DUMMY_KEY -n 20 -r 4 --max-tokens 4096 --save-results --disable-tui)
# Optional vf-eval sampling args, e.g. disabling Qwen3.5 thinking so the
# token budget measures the task, not reasoning-length management:
#   SAMPLING_ARGS='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
if [ -n "${SAMPLING_ARGS:-}" ]; then
  COMMON+=(--sampling-args "$SAMPLING_ARGS")
fi

vf-eval matrl            "${COMMON[@]}" --output-dir "runs/$OUT/st_id"             > "runs/$OUT/st_id.log" 2>&1
vf-eval matrl            "${COMMON[@]}" --output-dir "runs/$OUT/st_ood" -a "$WBM"  > "runs/$OUT/st_ood.log" 2>&1
vf-eval matrl-multiturn  "${COMMON[@]}" --output-dir "runs/$OUT/mt_id"             > "runs/$OUT/mt_id.log" 2>&1
vf-eval matrl-multiturn  "${COMMON[@]}" --output-dir "runs/$OUT/mt_ood" -a "$WBM"  > "runs/$OUT/mt_ood.log" 2>&1

kill $SERVER_PID 2>/dev/null || true
echo "EVALS_DONE $OUT"
