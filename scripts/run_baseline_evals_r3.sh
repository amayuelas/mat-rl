#!/usr/bin/env bash
# Round-3 stage 2: baseline evals — teacher (gemini-3.1-pro) and base
# (Qwen3.5-4B) — under the SAME r3 conditions the trained models will face
# (10-turn/8-eval MT env, equflashv2 in-rollout scoring, application track).
#
#   nohup bash scripts/run_baseline_evals_r3.sh &   # logs: runs/baseline_evals_r3.log
#
# Teacher waits for data collection to finish (shares the Gemini API quota);
# base waits for GPU 7 to have room for a vLLM server (the MLIP server's
# 0.6GB stays resident). Both grids serialize on runs/.eval_gpu7_lock with
# the post-SFT eval grids.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
LOG=$REPO/runs/baseline_evals_r3.log
cd "$REPO"
say() { echo "[baseline-evals] $(date '+%F %T') $*" >> "$LOG"; }

ALL_TRACKS="st_id st_ood mt_id mt_ood st_uncond mt_uncond st_app mt_app"

teacher() {
  say "teacher: waiting for data collection to release the Gemini quota"
  while ! grep -q "^COLLECTION_EXIT=" runs/collect_r3.log 2>/dev/null; do sleep 120; done
  say "teacher: starting gemini-3.1-pro-preview grid (8 tracks, n=100 r=8)"
  env N=100 R=8 MAXTOK=16384 TRACKS="$ALL_TRACKS" \
    bash scripts/run_eval_grid.sh gemini-3.1-pro-preview eval-r3-teacher-800 gemini \
    >> "$LOG" 2>&1
  say "teacher grid exited $? -> runs/eval-r3-teacher-800"
}

base() {
  say "base: waiting for room on GPU 7 (vLLM needs ~20GB)"
  while true; do
    USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==7 {print $2}')
    [ "${USED:-99999}" -lt 15000 ] && break
    sleep 120
  done
  # Track-level parallelism: if GPU 6 is also free, run the MT tracks on a
  # second vLLM server there (roughly halves the grid's wall time). GPU 6 is
  # inside the SFT chains' pool (0-6), but the base grid finishes hours
  # before MT SFT's data exists, so the temporary claim never blocks them.
  GPU6=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==6 {print $2}')
  if [ "${GPU6:-99999}" -lt 2000 ]; then
    say "base: parallel grids — ST tracks on GPU 7, MT tracks on GPU 6"
    flock "$REPO/runs/.eval_gpu7_lock" env N=100 R=8 TRACKS="st_id st_ood st_uncond st_app" \
      bash scripts/run_eval_grid.sh Qwen/Qwen3.5-4B eval-r3-base-800 local 7 8313 \
      >> "$LOG" 2>&1 &
    ST_PID=$!
    env N=100 R=8 TRACKS="mt_id mt_ood mt_uncond mt_app" \
      bash scripts/run_eval_grid.sh Qwen/Qwen3.5-4B eval-r3-base-800 local 6 8314 \
      >> "$LOG" 2>&1 &
    MT_PID=$!
    wait $ST_PID; ST_CODE=$?
    wait $MT_PID; MT_CODE=$?
    say "base grids exited st=$ST_CODE mt=$MT_CODE -> runs/eval-r3-base-800"
  else
    say "base: single-GPU grid (8 tracks, serial) on GPU 7"
    flock "$REPO/runs/.eval_gpu7_lock" env N=100 R=8 TRACKS="$ALL_TRACKS" \
      bash scripts/run_eval_grid.sh Qwen/Qwen3.5-4B eval-r3-base-800 local 7 8313 \
      >> "$LOG" 2>&1
    say "base grid exited $? -> runs/eval-r3-base-800"
  fi
}

teacher & T=$!
base & B=$!
wait $T $B
say "baseline evals complete"
