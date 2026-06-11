#!/bin/bash
# Sweep the mt_v5 checkpoints (v5 step N = cumulative 150+N) on matrl-multiturn
# ID, one worker per GPU via checkpoint_sweep.sh worker mode.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
W=$ROOT/runs/rl/qwen35_mt_v5/weights
SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)
for d in "$W"/step_*/; do
  cp -n "$SNAP/preprocessor_config.json" "$SNAP/video_preprocessor_config.json" "$d" 2>/dev/null || true
done
mkdir -p "$ROOT/runs/ckpt-sweep"
PIDS=()
g=0
for s in 25 50 75 100; do
  cum=$((150 + s))
  GPU=$g PORT=$((8330 + g)) bash "$ROOT/scripts/checkpoint_sweep.sh" \
    "mtv5_step$cum:$W/step_$s:matrl-multiturn" \
    > "$ROOT/runs/ckpt-sweep/worker_v5_$g.log" 2>&1 &
  PIDS+=($!)
  g=$((g + 1))
done
rc=0
for p in "${PIDS[@]}"; do wait "$p" || rc=1; done
grep -h "FAILED\|skip" "$ROOT"/runs/ckpt-sweep/worker_v5_*.log || true
echo V5_SWEEP_DONE rc=$rc
exit $rc
