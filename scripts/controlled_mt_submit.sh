#!/bin/bash
# Controlled MT-id comparison (new prompt, reminder ON vs OFF), both models.
# Isolates the turns-remaining reminder; new-prompt+reminder-OFF vs the existing
# old-prompt 800-run isolates the prompt rewrite. n=50 r=2 = 100 traj/cell.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu
N="${N:-50}"; R="${R:-2}"; PORT="${PORT:-8351}"; GPU="${GPU:-0}"
OUT="$ROOT/runs/ctrl-mt-submit"; mkdir -p "$OUT"
cd "$ROOT" && source .venv/bin/activate
REM_ON='{"turns_remaining_reminder": true}'
REM_OFF='{"turns_remaining_reminder": false}'

run_cell () {  # $1=model_id $2=base $3=key $4=label $5=env_args $6=extra_sampling
  local M="$1" B="$2" K="$3" L="$4" A="$5" S="$6"
  local args=(-m "$M" -b "$B" -k "$K" -n "$N" -r "$R" --max-tokens 4096 \
              --save-results --disable-tui -a "$A" --output-dir "$OUT/$L")
  [ -n "$S" ] && args+=(--sampling-args "$S")
  vf-eval matrl-multiturn "${args[@]}" > "$OUT/$L.log" 2>&1 && echo "DONE $L"
}

# ---- gpt-5.4 (API), both reminder states, in background ----
(
  export OPENAI_API_KEY
  run_cell gpt-5.4 https://api.openai.com/v1 OPENAI_API_KEY gpt54_rem_on  "$REM_ON"  ""
  run_cell gpt-5.4 https://api.openai.com/v1 OPENAI_API_KEY gpt54_rem_off "$REM_OFF" ""
) &
GPT_BG=$!

# ---- sft270 (local vLLM), serve once, run both reminder states ----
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
SAMP='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
if curl -s "localhost:$PORT/v1/models" | grep -q eval-model; then
  echo "server up (sft270)"
  run_cell eval-model "http://localhost:$PORT/v1" DUMMY_KEY sft270_rem_on  "$REM_ON"  "$SAMP"
  run_cell eval-model "http://localhost:$PORT/v1" DUMMY_KEY sft270_rem_off "$REM_OFF" "$SAMP"
fi
kill $SERVER_PID 2>/dev/null || true
wait $GPT_BG
echo "ALL_DONE"
