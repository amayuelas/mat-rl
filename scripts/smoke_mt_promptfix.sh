#!/bin/bash
# Smoke eval: MT-id only, sft270 (local vLLM) + gpt-5.4 (API), small n.
# Confirms submit-rate movement under the new system prompt + turns reminder.
# Usage: smoke_mt_promptfix.sh   (env: N default 15, R default 2)
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu
N="${N:-15}"; R="${R:-2}"; PORT="${PORT:-8347}"; GPU="${GPU:-0}"
OUT="$ROOT/runs/smoke-promptfix"
mkdir -p "$OUT"
cd "$ROOT" && source .venv/bin/activate

# ---- gpt-5.4 (API) in the background; no GPU needed ----
(
  export OPENAI_API_KEY DUMMY_KEY=local
  vf-eval matrl-multiturn -m gpt-5.4 -b https://api.openai.com/v1 -k OPENAI_API_KEY \
    -n "$N" -r "$R" --max-tokens 4096 --save-results --disable-tui \
    --output-dir "$OUT/gpt54_mt_id" > "$OUT/gpt54_mt_id.log" 2>&1
  echo "DONE gpt54"
) &
GPT_BG=$!

# ---- sft270 (local vLLM on one GPU) ----
export DUMMY_KEY=local
CUDA_VISIBLE_DEVICES=$GPU "$UPGRADE/.venv/bin/vllm" serve runs/sft/qwen35_v2/weights/step_270 \
  --served-model-name eval-model --port $PORT --max-model-len 32768 \
  --gpu-memory-utilization 0.5 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  > "$OUT/vllm.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for i in $(seq 1 180); do
  curl -s "localhost:$PORT/v1/models" | grep -q eval-model && break
  kill -0 $SERVER_PID 2>/dev/null || { echo "vllm died"; break; }
  sleep 5
done
if curl -s "localhost:$PORT/v1/models" | grep -q eval-model; then
  echo "server up (sft270)"
  SAMPLING='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
  vf-eval matrl-multiturn -m eval-model -b "http://localhost:$PORT/v1" -k DUMMY_KEY \
    -n "$N" -r "$R" --max-tokens 4096 --save-results --disable-tui \
    --sampling-args "$SAMPLING" \
    --output-dir "$OUT/sft270_mt_id" > "$OUT/sft270_mt_id.log" 2>&1
  echo "DONE sft270"
fi
kill $SERVER_PID 2>/dev/null || true

wait $GPT_BG
echo "ALL_DONE"
