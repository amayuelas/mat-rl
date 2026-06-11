#!/bin/bash
# Eval RL checkpoints on their home in-domain condition (st->matrl, mt->matrl-multiturn)
# to plot eval-vs-steps curves and locate the convergence point.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
PORT=8312
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu DUMMY_KEY=local
SARGS='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'

run_one() {  # $1 model_path  $2 env_id  $3 out_name
  local MODEL="$1" ENV="$2" OUT="$3"
  [ -f "$ROOT/runs/ckpt-sweep/$OUT/done" ] && { echo "skip $OUT (done)"; return 0; }
  mkdir -p "$ROOT/runs/ckpt-sweep/$OUT"
  pkill -f "[v]llm serve.*$PORT" 2>/dev/null || true; sleep 5
  CUDA_VISIBLE_DEVICES=0 "$UPGRADE/.venv/bin/vllm" serve "$MODEL" \
    --served-model-name eval-model --port $PORT --max-model-len 32768 \
    --gpu-memory-utilization 0.5 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    > "$ROOT/runs/ckpt-sweep/$OUT/vllm.log" 2>&1 &
  local PID=$!
  local up=0
  for i in $(seq 1 120); do
    curl -s "localhost:$PORT/v1/models" | grep -q eval-model && { up=1; break; }
    kill -0 $PID 2>/dev/null || break
    sleep 5
  done
  [ "$up" -eq 1 ] || { echo "SERVER FAILED for $OUT"; kill $PID 2>/dev/null || true; return 1; }
  (cd "$ROOT" && source .venv/bin/activate && CUDA_VISIBLE_DEVICES=0 vf-eval "$ENV" \
    -m eval-model -b "http://localhost:$PORT/v1" -k DUMMY_KEY -n 20 -r 4 \
    --max-tokens 4096 --sampling-args "$SARGS" --save-results \
    --output-dir "runs/ckpt-sweep/$OUT" --disable-tui \
    > "runs/ckpt-sweep/$OUT/eval.log" 2>&1) && touch "$ROOT/runs/ckpt-sweep/$OUT/done"
  kill $PID 2>/dev/null || true; sleep 3
}

for s in 25 50 75 100 125 150 175 200; do
  run_one "$ROOT/runs/rl/qwen35_st_v4/weights/step_$s" matrl "st_step$s" || echo "st_step$s FAILED"
done
for s in 25 50 75 100; do
  run_one "$ROOT/runs/rl/qwen35_mt_v4/weights/step_$s" matrl-multiturn "mt_step$s" || echo "mt_step$s FAILED"
done
for s in 25 50 75 100; do
  cum=$((100 + s))
  run_one "$ROOT/runs/rl/qwen35_mt_v4_ext/weights/step_$s" matrl-multiturn "mt_step$cum" || echo "mt_step$cum FAILED"
done
echo SWEEP_DONE
