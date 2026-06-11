#!/bin/bash
# Eval RL checkpoints on their home in-domain condition (st->matrl,
# mt->matrl-multiturn) to plot eval-vs-steps convergence curves.
#
# Parallel across GPUs: no args = dispatcher (spawns one worker per GPU and
# balances jobs); with args = worker (GPU=<i> PORT=<p> job specs "name:path:env").
# Resumable: completed checkpoints leave a `done` marker and are skipped.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export DUMMY_KEY=local
SARGS='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'

run_one() {  # $1 out_name  $2 model_path  $3 env_id
  local OUT="$1" MODEL="$2" ENV="$3"
  [ -f "$ROOT/runs/ckpt-sweep/$OUT/done" ] && { echo "skip $OUT (done)"; return 0; }
  mkdir -p "$ROOT/runs/ckpt-sweep/$OUT"
  CUDA_VISIBLE_DEVICES=$GPU setsid "$UPGRADE/.venv/bin/vllm" serve "$MODEL" \
    --served-model-name eval-model --port $PORT --max-model-len 32768 \
    --gpu-memory-utilization 0.5 --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    > "$ROOT/runs/ckpt-sweep/$OUT/vllm.log" 2>&1 &
  local PID=$!
  # vllm spawns EngineCore children that survive killing the API server and
  # keep ~20GB allocated; run it in its own process group and kill the group.
  local up=0
  for i in $(seq 1 120); do
    curl -s "localhost:$PORT/v1/models" | grep -q eval-model && { up=1; break; }
    kill -0 $PID 2>/dev/null || break
    sleep 5
  done
  if [ "$up" -ne 1 ]; then echo "SERVER FAILED for $OUT"; kill -9 -- -$PID 2>/dev/null; return 1; fi
  # Scoring rides the same GPU: vLLM at 0.5 util (~20GB) leaves room for
  # CHGNet/MACE (~6GB) on a 40GB card.
  (cd "$ROOT" && source .venv/bin/activate && \
    CUDA_VISIBLE_DEVICES=$GPU CHGNET_DEVICE=cuda:0 MACE_DEVICE=cuda:0 vf-eval "$ENV" \
    -m eval-model -b "http://localhost:$PORT/v1" -k DUMMY_KEY -n 20 -r 4 \
    --max-tokens 4096 --sampling-args "$SARGS" --save-results \
    --output-dir "runs/ckpt-sweep/$OUT" --disable-tui \
    > "runs/ckpt-sweep/$OUT/eval.log" 2>&1) && touch "$ROOT/runs/ckpt-sweep/$OUT/done"
  kill -9 -- -$PID 2>/dev/null; sleep 5
}

if [ $# -gt 0 ]; then
  # Worker: GPU and PORT from env, jobs from args.
  for spec in "$@"; do
    IFS=: read -r name path env <<< "$spec"
    run_one "$name" "$path" "$env" || echo "$name FAILED"
  done
  exit 0
fi

# Dispatcher: balance jobs over 8 GPUs (one slow mt + at most one fast st each).
ST=$ROOT/runs/rl/qwen35_st_v4/weights
MT1=$ROOT/runs/rl/qwen35_mt_v4/weights
MT2=$ROOT/runs/rl/qwen35_mt_v4_ext/weights
declare -a W
W[0]="mt_step25:$MT1/step_25:matrl-multiturn st_step25:$ST/step_25:matrl"
W[1]="mt_step50:$MT1/step_50:matrl-multiturn st_step50:$ST/step_50:matrl"
W[2]="mt_step75:$MT1/step_75:matrl-multiturn st_step75:$ST/step_75:matrl"
W[3]="mt_step100:$MT1/step_100:matrl-multiturn st_step100:$ST/step_100:matrl"
W[4]="mt_step125:$MT2/step_25:matrl-multiturn st_step125:$ST/step_125:matrl"
W[5]="mt_step150:$MT2/step_50:matrl-multiturn st_step150:$ST/step_150:matrl"
W[6]="mt_step175:$MT2/step_75:matrl-multiturn st_step175:$ST/step_175:matrl"
W[7]="mt_step200:$MT2/step_100:matrl-multiturn st_step200:$ST/step_200:matrl"

PIDS=()
for g in 0 1 2 3 4 5 6 7; do
  GPU=$g PORT=$((8320 + g)) bash "$ROOT/scripts/checkpoint_sweep.sh" ${W[$g]} \
    > "$ROOT/runs/ckpt-sweep/worker_$g.log" 2>&1 &
  PIDS+=($!)
done
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
grep -h "FAILED\|skip" "$ROOT"/runs/ckpt-sweep/worker_*.log || true
echo SWEEP_DONE rc=$rc
exit $rc
