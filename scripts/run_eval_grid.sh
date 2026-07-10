#!/bin/bash
# Generalized 4-way eval grid (single/multi-turn x ID/OOD), n/r configurable.
# Supersedes run_local_model_evals.sh for the 800-structure eval (n=100 r=8).
#
# Local (vLLM-served) model:
#   run_eval_grid.sh <model-path> <outdir> local <gpu_id> <port>
# OpenAI API model (e.g. gpt-5.4):
#   run_eval_grid.sh <model-id>   <outdir> api
# Gemini API model (e.g. gemini-2.5-pro), via Google's OpenAI-compatible
# endpoint; needs GEMINI_API_KEY in the environment or .env:
#   run_eval_grid.sh <model-id>   <outdir> gemini
#
# Env overrides: N (default 100), R (default 8).
set -euo pipefail
MODEL="$1"; OUT="$2"; MODE="${3:-local}"; GPU="${4:-0}"; PORT="${5:-8311}"
N="${N:-100}"; R="${R:-8}"
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu

mkdir -p "$ROOT/runs/$OUT"
cd "$ROOT" && source .venv/bin/activate
WBM='{"wbm_parquet": "data/wbm/wbm-initial-structures.parquet"}'
# Unconditional (free-discovery / mSUN) track: n identical bare prompts,
# diversity comes from sampling. See plans/matrl_eval_conditioning_plan.md §6.
UNC="{\"unconditional_eval_n\": $N}"

if [ "$MODE" = "local" ]; then
  export DUMMY_KEY=local
  CUDA_VISIBLE_DEVICES=$GPU "$UPGRADE/.venv/bin/vllm" serve "$MODEL" \
    --served-model-name eval-model --port $PORT --max-model-len 32768 \
    --gpu-memory-utilization 0.5 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    > "$ROOT/runs/$OUT/vllm.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  for i in $(seq 1 180); do
    curl -s "localhost:$PORT/v1/models" | grep -q eval-model && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "vllm server died"; exit 1; }
    sleep 5
  done
  curl -s "localhost:$PORT/v1/models" | grep -q eval-model || { echo "server never came up"; exit 1; }
  echo "server up"
  MODEL_ID=eval-model; BASE="http://localhost:$PORT/v1"; KEY=DUMMY_KEY
  # v6 models are evaluated no-think (matches the published v6 protocol).
  SAMPLING='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
elif [ "$MODE" = "gemini" ]; then
  MODEL_ID="$MODEL"; BASE="https://generativelanguage.googleapis.com/v1beta/openai"; KEY=GEMINI_API_KEY
  SAMPLING=''   # OpenAI-compat endpoint; no vLLM chat-template kwargs
else
  MODEL_ID="$MODEL"; BASE="https://api.openai.com/v1"; KEY=OPENAI_API_KEY
  SAMPLING=''   # gpt-5.4 has no enable_thinking chat-template kwarg
fi

COMMON=(-m "$MODEL_ID" -b "$BASE" -k "$KEY" -n "$N" -r "$R" --max-tokens 4096 --save-results --disable-tui)
if [ -n "$SAMPLING" ]; then COMMON+=(--sampling-args "$SAMPLING"); fi

echo "GRID_START $OUT mode=$MODE n=$N r=$R"
vf-eval matrl           "${COMMON[@]}" --output-dir "runs/$OUT/st_id"            > "runs/$OUT/st_id.log" 2>&1  && echo "DONE st_id"
vf-eval matrl           "${COMMON[@]}" --output-dir "runs/$OUT/st_ood" -a "$WBM" > "runs/$OUT/st_ood.log" 2>&1 && echo "DONE st_ood"
vf-eval matrl-multiturn "${COMMON[@]}" --output-dir "runs/$OUT/mt_id"            > "runs/$OUT/mt_id.log" 2>&1  && echo "DONE mt_id"
vf-eval matrl-multiturn "${COMMON[@]}" --output-dir "runs/$OUT/mt_ood" -a "$WBM" > "runs/$OUT/mt_ood.log" 2>&1 && echo "DONE mt_ood"
vf-eval matrl           "${COMMON[@]}" --output-dir "runs/$OUT/st_uncond" -a "$UNC" > "runs/$OUT/st_uncond.log" 2>&1 && echo "DONE st_uncond"
vf-eval matrl-multiturn "${COMMON[@]}" --output-dir "runs/$OUT/mt_uncond" -a "$UNC" > "runs/$OUT/mt_uncond.log" 2>&1 && echo "DONE mt_uncond"

[ "${SERVER_PID:-}" ] && kill $SERVER_PID 2>/dev/null || true
echo "EVALS_DONE $OUT"
