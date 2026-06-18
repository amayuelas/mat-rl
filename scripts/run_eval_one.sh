#!/bin/bash
# Run a SINGLE eval condition for a vLLM-served model on one GPU, then tear down.
# Lets us put one (model x condition) per GPU for max parallelism.
# Usage: run_eval_one.sh <model-path-or-id> <outdir> <cond> <gpu> <port>
#   cond in {st_id, st_ood, mt_id, mt_ood}.  Env overrides: N (100), R (8).
set -euo pipefail
MODEL="$1"; OUT="$2"; COND="$3"; GPU="$4"; PORT="$5"
N="${N:-100}"; R="${R:-8}"
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu DUMMY_KEY=local
mkdir -p "$ROOT/runs/$OUT"
cd "$ROOT" && source .venv/bin/activate
WBM='{"wbm_parquet": "data/wbm/wbm-initial-structures.parquet"}'

CUDA_VISIBLE_DEVICES=$GPU "$UPGRADE/.venv/bin/vllm" serve "$MODEL" \
  --served-model-name eval-model --port $PORT --max-model-len 32768 \
  --gpu-memory-utilization 0.5 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  > "$ROOT/runs/$OUT/vllm_$COND.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -s "localhost:$PORT/v1/models" | grep -q eval-model && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "VLLM_DIED $OUT/$COND"; exit 1; }
  sleep 5
done
curl -s "localhost:$PORT/v1/models" | grep -q eval-model || { echo "NEVER_UP $OUT/$COND"; exit 1; }
echo "server up $OUT/$COND (gpu $GPU)"

# Qwen rows are evaluated with thinking disabled (matches base/sft/v6 protocol).
SAMPLING='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
COMMON=(-m eval-model -b "http://localhost:$PORT/v1" -k DUMMY_KEY -n "$N" -r "$R" \
        --max-tokens 4096 --save-results --disable-tui --sampling-args "$SAMPLING")
ENV=matrl;  case "$COND" in mt_*) ENV=matrl-multiturn;; esac
EXTRA=();   case "$COND" in *_ood) EXTRA=(-a "$WBM");; esac
vf-eval "$ENV" "${COMMON[@]}" "${EXTRA[@]}" --output-dir "runs/$OUT/$COND" > "runs/$OUT/$COND.log" 2>&1

kill $SERVER_PID 2>/dev/null || true
echo "DONE $OUT/$COND"
