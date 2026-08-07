#!/usr/bin/env bash
# Round-3 stage 2: baseline evals — teacher (gemini-3.1-pro) and base
# (Qwen3.5-4B) — under the SAME r3 conditions the trained models will face
# (10-turn/8-eval MT env, equflashv2 in-rollout scoring, application track).
#
#   nohup bash scripts/run_baseline_evals_r3.sh &   # logs: runs/baseline_evals_r3.log
#
# Teacher waits for data collection to finish (shares the Gemini API quota);
# base runs its vLLM server on GPU 4 (+5 if free), NOT on GPU 7: under real
# concurrent load equflashv2's footprint grows to ~20GB (the "0.6GB stays
# resident" figure was measured idle), so co-locating an eval vLLM server on
# GPU 7 causes CUDA OOMs in the *reward server* — which corrupts whatever
# training data collection is running concurrently, not just the eval grid.
# Both grids serialize on runs/.eval_gpu_lock with the post-SFT eval grids.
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

wait_gpu4() {
  while true; do
    USED=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==4 {print $2}')
    [ "${USED:-99999}" -lt 15000 ] && break
    sleep 120
  done
}

gpus_for_base() {
  # ONE vLLM server, tensor-parallel across whatever's free (GPU 4 alone, or
  # 4+5 if 5 is also free) — never two separate vLLM processes: that doubles
  # memory footprint for a 4B model with no throughput gain and fights the
  # SFT chains for the 0-6 pool. TP instead pools memory into more KV cache,
  # i.e. more concurrent rollouts against the single server, which is the
  # actual bottleneck for these generation-bound multi-turn tracks.
  # GPU 4/5, NOT 7: GPU 7 is equflashv2-only (see header note re: OOMs).
  GPU5=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$1==5 {print $2}')
  # GPU 5 is inside the SFT chains' pool (0-6), but the base grid finishes
  # hours before MT SFT's data exists, so a temporary claim never blocks it;
  # ST SFT already reserves its own 4 GPUs and this only opportunistically
  # takes a 5th when idle.
  [ "${GPU5:-99999}" -lt 2000 ] && echo "4,5" || echo "4"
}

base_st() {
  say "base_st: waiting for room on GPU 4 (vLLM needs ~20GB)"
  wait_gpu4
  GPUS=$(gpus_for_base)
  say "base_st: single vLLM server, tensor-parallel-size=$(echo $GPUS | tr ',' '\n' | grep -c .), GPUs $GPUS"
  flock "$REPO/runs/.eval_gpu_lock" env N=100 R=8 TRACKS="st_id st_ood st_uncond st_app" GPU_MEM_UTIL=0.85 \
    bash scripts/run_eval_grid.sh Qwen/Qwen3.5-4B eval-r3-base-800 local "$GPUS" 8313 \
    >> "$LOG" 2>&1
  say "base_st grid exited $? -> runs/eval-r3-base-800"
}

base_mt() {
  # MT tracks drive 10-turn/8-eval episodes through equflashv2. Running them
  # while MT data collection's own 32-way concurrent rollouts saturate that
  # same single-process, unbatched reward server makes its /health and
  # /score endpoints stall 10s+, which crash-loops the eval worker
  # (RuntimeError: could not determine the served MLIP backend — observed
  # in production, not hypothetical). Wait for collection to release it,
  # same pattern as teacher() waiting for the Gemini quota.
  say "base_mt: waiting for data collection to finish (equflashv2 contention)"
  # LAST occurrence, not first: a killed-and-retried collection run appends
  # a second COLLECTION_EXIT= line, and only the retry's outcome means the
  # contention is actually over.
  while [ -z "$(grep '^COLLECTION_EXIT=' runs/collect_r3.log 2>/dev/null | tail -1)" ]; do sleep 120; done
  say "base_mt: waiting for room on GPU 4 (vLLM needs ~20GB)"
  wait_gpu4
  GPUS=$(gpus_for_base)
  say "base_mt: single vLLM server, tensor-parallel-size=$(echo $GPUS | tr ',' '\n' | grep -c .), GPUs $GPUS"
  flock "$REPO/runs/.eval_gpu_lock" env N=100 R=8 TRACKS="mt_id mt_ood mt_uncond mt_app" GPU_MEM_UTIL=0.85 \
    bash scripts/run_eval_grid.sh Qwen/Qwen3.5-4B eval-r3-base-800 local "$GPUS" 8313 \
    >> "$LOG" 2>&1
  say "base_mt grid exited $? -> runs/eval-r3-base-800"
}

teacher & T=$!
base_st & BS=$!
base_mt & BM=$!
wait $T $BS $BM
say "baseline evals complete"
