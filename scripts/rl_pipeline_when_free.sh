#!/bin/bash
# Full honest-RL pipeline (round-3 lineages): wait for ALL 8 GPUs free
# (shared host; root jobs squat GPUs — project decision: RL must not run
# degraded), then ST RL -> ST eval+scoring -> MT RL -> MT eval+scoring.
#
# Round-3: rollout-time scoring must use the equflashv2 remote server (same
# engine as data collection / SFT-eval / baseline-eval), not local CHGNet —
# so this sources scripts/r3_reward_env.sh instead of pinning CHGNet/MACE to
# cuda:7 the way the pre-r3 version did. GPU 7 is left free for that server
# (it needs a bit over 0GiB but well under the 1GiB "busy" threshold below).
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
source "$ROOT/scripts/r3_reward_env.sh"
LOGDIR="$ROOT/runs/rl"
mkdir -p "$LOGDIR"

curl -sf --max-time 10 "${MATRL_MLIP_SCORE_URL%/score}/health" | grep -q '"backend":"equflashv2"' || {
  echo "equflashv2 server not serving at $MATRL_MLIP_SCORE_URL" >&2
  echo "start it: bash scripts/run_mlip_servers.sh --train-only [--gpus N]" >&2
  exit 1
}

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
  # sort -V, NOT -t_ -k2 -n: underscores in the run-dir path break field
  # splitting and degrade to lexical order (step_80 > step_500).
  ls -d "$1"/weights/step_* 2>/dev/null | sort -V | tail -1
}

sft_weights() {  # $1 = lineage — the r3 cold-start weights RL should start from
  last_weights "$ROOT/runs/sft/qwen35_$1_r3"
}

set_model_weights() {  # $1 = cfg path, $2 = weights dir
  "$ROOT/.venv/bin/python" - "$1" "$2" <<'PY'
import re, sys
cfg, w = sys.argv[1], sys.argv[2]
s = open(cfg).read()
s2, n = re.subn(r'(\[model\]\n(?:#[^\n]*\n)*name = ")[^"]*(")', lambda m: m.group(1) + w + m.group(2), s, count=1)
if n == 0:
    sys.exit(f"set_model_weights: no [model].name match in {cfg}")
open(cfg, "w").write(s2)
print(f"{cfg}: model.name -> {w}")
PY
}

wait_sft() {  # $1 = lineage — block until run_sft_r3_when_ready.sh finishes it
  echo "$(date '+%F %T') waiting for $1 SFT to finish (runs/sft_r3_chain.log)..."
  local line
  while true; do
    line=$(grep "\[sft-chain:$1\].*SFT exited" "$ROOT/runs/sft_r3_chain.log" 2>/dev/null | tail -1)
    [ -n "$line" ] && break
    sleep 120
  done
  local code; code=$(echo "$line" | grep -oE "SFT exited [0-9]+" | awk '{print $3}')
  [ "$code" = "0" ] || { echo "${1^^}_RL_ABORT sft exited $code ($line)"; return 1; }
  [ -n "$(sft_weights "$1")" ] || { echo "${1^^}_RL_ABORT sft exited 0 but no weights found"; return 1; }
  echo "$(date '+%F %T') $1 SFT done: $(sft_weights "$1")"
}

wait_rl() {  # $1 = lineage — attach to an already-running RL instead of launching
  echo "$(date '+%F %T') waiting for running $1 RL to finish..."
  while pgrep -f "qwen35_$1_honest_r3.toml" >/dev/null; do sleep 120; done
  local w; w=$(last_weights "$ROOT/runs/rl/qwen35_$1_honest_r3")
  [ -z "$w" ] && { echo "${1^^}_RL_FAILED no weights after wait"; return 1; }
  echo "${1^^}_RL_DONE last_weights=$w"
}

run_rl() {  # $1 = lineage (st|mt)
  local cfg="$ROOT/configs/rl/qwen35_$1_honest_r3.toml"
  local rundir="$ROOT/runs/rl/qwen35_$1_honest_r3"
  local sw; sw=$(sft_weights "$1")
  [ -z "$sw" ] && { echo "${1^^}_RL_ABORT no SFT r3 weights to start from"; return 1; }
  set_model_weights "$cfg" "$sw" || return 1
  echo "$(date '+%F %T') launching $1 RL ($cfg, from $sw)"
  cd "$UPGRADE"
  "$UV" run --no-sync rl @ "$cfg" > "$LOGDIR/qwen35_${1}_honest_r3.log" 2>&1
  local rc=$?
  local w; w=$(last_weights "$rundir")
  if [ -z "$w" ]; then
    echo "${1^^}_RL_FAILED rc=$rc no weights (see $LOGDIR/qwen35_${1}_honest_r3.log)"
    return 1
  fi
  [ $rc -ne 0 ] && echo "$1 RL exited rc=$rc with weights present (plateau kill?) — proceeding"
  echo "${1^^}_RL_DONE last_weights=$w"
}

run_eval() {  # $1 = lineage (st|mt)
  local rundir="$ROOT/runs/rl/qwen35_$1_honest_r3"
  local w; w=$(last_weights "$rundir")
  [ -z "$w" ] && { echo "${1^^}_EVAL_SKIPPED no weights"; return 1; }
  # vLLM needs processor configs prime-rl doesn't write.
  local snap; snap=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ | head -1)
  cp "$snap"preprocessor_config.json "$snap"video_preprocessor_config.json "$w"/ 2>/dev/null || true
  local tracks specs out
  if [ "$1" = "st" ]; then
    tracks="st_id st_ood st_uncond st_app"; out="eval-r3-rlst-800"
    specs="st:runs/$out/st_id st:runs/$out/st_ood st:runs/$out/st_uncond"
  else
    tracks="mt_id mt_ood mt_uncond mt_app"; out="eval-r3-rlmt-800"
    specs="mt:runs/$out/mt_id mt:runs/$out/mt_ood mt:runs/$out/mt_uncond"
  fi
  echo "$(date '+%F %T') launching $1 eval on $w"
  cd "$ROOT"
  TRACKS="$tracks" bash scripts/run_eval_grid.sh "$w" "$out" local 0 8311 \
    || { echo "${1^^}_EVAL_FAILED (grid)"; return 1; }
  mkdir -p "report-results/rl${1}_r3_800"
  source .venv/bin/activate
  CHGNET_DEVICE=cuda:0 MACE_DEVICE=cuda:0 python scripts/sun_from_eval.py $specs \
    > "report-results/rl${1}_r3_800/sun_raw.txt" 2>&1 || { echo "${1^^}_SCORE_RAW_FAILED"; return 1; }
  CHGNET_DEVICE=cuda:0 MACE_DEVICE=cuda:0 python scripts/sun_from_eval.py --relax --mace $specs \
    > "report-results/rl${1}_r3_800/sun_mace_relax.txt" 2>&1 || { echo "${1^^}_SCORE_MACE_FAILED"; return 1; }
  echo "${1^^}_EVAL_DONE"
}

# STAGES: space-separated pipeline plan. Default = full run from scratch.
# `wait_st`/`wait_mt` attach to an already-running RL instead of launching.
STAGES="${STAGES:-st st_eval mt mt_eval}"
for stage in $STAGES; do
  case "$stage" in
    st)      wait_sft st || exit 1; wait_free; run_rl st || exit 1 ;;
    mt)      wait_sft mt || exit 1; wait_free; run_rl mt || exit 1 ;;
    wait_st) wait_rl st            || exit 1 ;;
    wait_mt) wait_rl mt            || exit 1 ;;
    st_eval) run_eval st || echo "st eval failed — continuing" ;;
    mt_eval) run_eval mt || echo "mt eval failed — continuing" ;;
    *) echo "unknown stage: $stage"; exit 1 ;;
  esac
done
echo "RL_PIPELINE_DONE"
