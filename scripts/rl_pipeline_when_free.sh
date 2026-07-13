#!/bin/bash
# Full honest-RL pipeline (2026-07 v3 lineages): wait for ALL 8 GPUs free
# (shared host; root jobs squat GPUs — project decision: RL must not run
# degraded), then ST RL -> ST eval+scoring -> MT RL -> MT eval+scoring.
#
# Plateau-stop friendly: killing an RL process (NOT this script) at reward
# plateau is expected — each stage proceeds to eval if the run left any
# weights, and aborts only when no weights exist at all.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Rubric scoring gets its own GPU during RL: 4 train + 3 infer = 7 GPUs,
# cuda:7 free for CHGNet/MACE (vLLM cohabitation previously segfaulted).
export MACE_DEVICE=cuda:7
export CHGNET_DEVICE=cuda:7
LOGDIR="$ROOT/runs/rl"
mkdir -p "$LOGDIR"

gpus_busy() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk '$1 > 1024 {n++} END {print n+0}'
}

wait_free() {
  echo "$(date '+%F %T') waiting for all 8 GPUs to be free (<1GiB used each)..."
  while true; do
    if [ "$(gpus_busy)" -eq 0 ]; then
      sleep 60  # squatters' allocations are intermittent — confirm really gone
      [ "$(gpus_busy)" -eq 0 ] && break
    fi
    sleep 600
  done
  echo "$(date '+%F %T') GPUs free"
}

last_weights() {  # $1 = run dir
  ls -d "$1"/weights/step_* 2>/dev/null | sort -t_ -k2 -n | tail -1
}

run_rl() {  # $1 = lineage (st|mt)
  local cfg="$ROOT/configs/rl/qwen35_$1_honest.toml"
  local rundir="$ROOT/runs/rl/qwen35_$1_honest"
  echo "$(date '+%F %T') launching $1 RL ($cfg)"
  cd "$UPGRADE"
  "$UV" run --no-sync rl @ "$cfg" > "$LOGDIR/qwen35_$1_honest.log" 2>&1
  local rc=$?
  local w; w=$(last_weights "$rundir")
  if [ -z "$w" ]; then
    echo "${1^^}_RL_FAILED rc=$rc no weights (see $LOGDIR/qwen35_$1_honest.log)"
    return 1
  fi
  [ $rc -ne 0 ] && echo "$1 RL exited rc=$rc with weights present (plateau kill?) — proceeding"
  echo "${1^^}_RL_DONE last_weights=$w"
}

run_eval() {  # $1 = lineage (st|mt)
  local rundir="$ROOT/runs/rl/qwen35_$1_honest"
  local w; w=$(last_weights "$rundir")
  [ -z "$w" ] && { echo "${1^^}_EVAL_SKIPPED no weights"; return 1; }
  # vLLM needs processor configs prime-rl doesn't write.
  local snap; snap=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)
  cp "$snap"preprocessor_config.json "$snap"video_preprocessor_config.json "$w"/ 2>/dev/null || true
  local tracks specs out
  if [ "$1" = "st" ]; then
    tracks="st_id st_ood st_uncond"; out="eval-rlst-800"
    specs="st:runs/$out/st_id st:runs/$out/st_ood st:runs/$out/st_uncond"
  else
    tracks="mt_id mt_ood mt_uncond"; out="eval-rlmt-800"
    specs="mt:runs/$out/mt_id mt:runs/$out/mt_ood mt:runs/$out/mt_uncond"
  fi
  echo "$(date '+%F %T') launching $1 eval on $w"
  cd "$ROOT"
  TRACKS="$tracks" bash scripts/run_eval_grid.sh "$w" "$out" local 0 8311 \
    || { echo "${1^^}_EVAL_FAILED (grid)"; return 1; }
  mkdir -p "report-results/rl$1_800"
  source .venv/bin/activate
  CHGNET_DEVICE=cuda:0 MACE_DEVICE=cuda:0 python scripts/sun_from_eval.py $specs \
    > "report-results/rl$1_800/sun_raw.txt" 2>&1 || { echo "${1^^}_SCORE_RAW_FAILED"; return 1; }
  CHGNET_DEVICE=cuda:0 MACE_DEVICE=cuda:0 python scripts/sun_from_eval.py --relax --mace $specs \
    > "report-results/rl$1_800/sun_mace_relax.txt" 2>&1 || { echo "${1^^}_SCORE_MACE_FAILED"; return 1; }
  echo "${1^^}_EVAL_DONE"
}

wait_free
run_rl st || exit 1
run_eval st || echo "st eval failed — continuing to mt"
wait_free
run_rl mt || exit 1
run_eval mt || echo "mt eval failed"
echo "RL_PIPELINE_DONE"
