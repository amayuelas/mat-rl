#!/usr/bin/env bash
# Round-11 chain: Argon SFT evals -> 4B RL -> 4B RL evals -> 9B RL -> 9B RL evals.
#
#   setsid nohup bash scripts/chain_argon_r11.sh > runs/chain_argon_r11.out 2>&1 < /dev/null &
#   bash scripts/chain_argon_r11.sh --plan                 # print what would run
#   bash scripts/chain_argon_r11.sh --stop                 # stop the chain and whatever stage is live
#   STAGES="rl-4b eval-4b" bash scripts/chain_argon_r11.sh # run a subset (default: all five)
#
# Everything runs on this host's 8 GPUs, sequentially — each stage needs all of
# them. Rough budget: SFT evals ~6-8 h, 4B RL ~40 h, 3-checkpoint eval ~8 h,
# 9B RL ~60 h, 3-checkpoint eval ~8 h (~5 days end to end).
#
# WHY THE SFT EVALS COME FIRST: they anchor the RL delta and are the direct test
# of the teacher swap (Argon teacher: 27% of submissions at e_hull<=0 vs Gemini
# 3.1's 12%). The 9B v2 round deferred its SFT eval and lost that anchor for a
# week. WHY THE 4B's RL EVAL RUNS BEFORE THE 9B RL: it costs ~8 h and buys the
# first held-out read on the round-11 reward (and its reward-vs-held-out gap)
# before committing ~3 days of GPU to the 9B.
#
# FAILURE POLICY: an RL stage that leaves no weights STOPS the chain (a smoke
# OOM on the 4B very likely affects the 9B too — fix, then re-run with STAGES=).
# A failed eval stage is logged and the chain continues (evals can be redone).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/chain_argon_r11.log
STAGES="${STAGES:-sft-eval rl-4b eval-4b rl-9b eval-9b}"
SFT4=$REPO/runs/sft/qwen35_mt_argon/weights/step_492
SFT9=$REPO/runs/sft/qwen35_9b_mt_argon/weights/step_492
RL4=$REPO/runs/rl/qwen35_mt_argon_prop_r11
RL9=$REPO/runs/rl/qwen35_9b_mt_argon_prop_r11
CFG9=$REPO/configs/rl/qwen35_9b_mt_argon_prop_r11.toml
STEPS9=$REPO/runs/argon_r11_9b_steps     # decision gate before rl-9b: contains 200 or 300
EVAL_STEPS="100 200 300"
say(){ echo "[chain-argon-r11] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  for p in $(ps -eo pid=,args= | awk -v me=$$ '$2=="bash" && $3=="scripts/chain_argon_r11.sh" && $1!=me {print $1}'); do kill "$p" 2>/dev/null; done
  bash scripts/run_rl_argon_r11.sh 4b --stop >/dev/null 2>&1 || true
  bash scripts/run_rl_argon_r11.sh 9b --stop >/dev/null 2>&1 || true
  bash scripts/eval_models.sh --stop >/dev/null 2>&1 || true
  say "stopped"; exit 0
fi

sft_done(){ grep -q "SFT_SCALE_argon-$1_DONE" "runs/sft_scale_argon-$1.log" 2>/dev/null && [ -f "$2/config.json" ]; }
wait_sft(){  # $1 arm, $2 weights dir
  local waited=0
  until sft_done "$1" "$2"; do
    [ $((waited % 1800)) -eq 0 ] && say "waiting for Argon $1 SFT (runs/sft_scale_argon-$1.log; $((waited/60)) min)"
    grep -qE "SFT_SCALE_argon-$1_FAILED|SMOKE FAILED" "runs/sft_scale_argon-$1.log" 2>/dev/null && { say "FATAL Argon $1 SFT failed"; return 1; }
    sleep 60; waited=$((waited+60))
  done
  say "Argon $1 SFT done: $2"
}
wait_gpus_free(){  # all 8 under 2 GiB, with a 2-min grace so a finishing job fully releases
  local waited=0 busy
  while :; do
    busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}')
    if [ -z "$busy" ]; then sleep 120
      busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}')
      [ -z "$busy" ] && { say "all 8 GPUs free"; return 0; }
    fi
    [ $((waited % 1800)) -eq 0 ] && say "waiting for GPUs [$busy] ($((waited/60)) min)"
    sleep 60; waited=$((waited+60))
    [ "$waited" -lt $((72*3600)) ] || { say "FATAL GPUs not free after 72 h"; return 1; }
  done
}
ckpt_args(){  # $1 prefix name, $2 run dir -> name=path pairs for the checkpoints that exist
  local s out=""
  for s in $EVAL_STEPS; do [ -f "$2/weights/step_$s/config.json" ] && out="$out $1-$s=$2/weights/step_$s"; done
  echo "$out"
}

if [ "${1:-}" = "--plan" ]; then
  say "PLAN stages: $STAGES"
  say "  sft-eval : eval_models.sh sft-mt-argon-4b=$SFT4 sft-mt-argon-9b=$SFT9   (4B SFT done: $(sft_done 4b $SFT4 && echo yes || echo no); 9B: $(sft_done 9b $SFT9 && echo yes || echo no))"
  say "  rl-4b    : run_rl_argon_r11.sh 4b  -> $RL4   (300 steps; weights kept at 50/100/.../300)"
  say "  eval-4b  : eval_models.sh rl-mt-argon-4b-{100,200,300}"
  say "  rl-9b    : GATE on $STEPS9 (200|300; now: $([ -s "$STEPS9" ] && tr -dc 0-9 < "$STEPS9" || echo unset)) -> run_rl_argon_r11.sh 9b -> $RL9"
  say "  eval-9b  : eval_models.sh rl-mt-argon-9b-{100,200,300}"
  say "  busy GPUs now: [$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}')]"
  exit 0
fi

say "chain starting: $STAGES"
for stage in $STAGES; do
  case "$stage" in
  sft-eval)
    wait_sft 4b "$SFT4" || exit 1
    wait_sft 9b "$SFT9" || exit 1
    wait_gpus_free || exit 1
    say "stage sft-eval: evaluating both Argon SFT checkpoints"
    bash scripts/eval_models.sh "sft-mt-argon-4b=$SFT4" "sft-mt-argon-9b=$SFT9" \
      && say "sft-eval done" || say "sft-eval FAILED/partial (runs/eval_models.log) — continuing"
    ;;
  rl-4b|rl-9b)
    arm=${stage#rl-}
    [ "$arm" = 4b ] && { wait_sft 4b "$SFT4" || exit 1; } || { wait_sft 9b "$SFT9" || exit 1; }
    if [ "$arm" = 9b ]; then
      # DECISION GATE (user, 2026-11-04): the 9B's step budget is decided from the
      # 4B's 200-vs-300 held-out eval. Write the choice to $STEPS9 (200 or 300):
      #     echo 200 > runs/argon_r11_9b_steps
      # The chain waits here until that file exists, then rewrites max_steps in
      # the 9B config (asserted single substitution) and launches.
      waited=0
      until [ -s "$STEPS9" ]; do
        [ $((waited % 1800)) -eq 0 ] && say "rl-9b GATE: waiting for $STEPS9 (echo 200|300 > it) — compare rl-mt-argon-4b-200 vs -300 in results/RESULTS.md first ($((waited/60)) min)"
        sleep 60; waited=$((waited+60))
      done
      steps9=$(tr -dc 0-9 < "$STEPS9")
      case "$steps9" in 200|300) ;; *) say "FATAL $STEPS9 must contain 200 or 300 (got '$steps9')"; exit 1 ;; esac
      .venv/bin/python - "$CFG9" "$steps9" <<'PY' || { say "FATAL could not set max_steps in $CFG9"; exit 1; }
import re, sys
p, n = sys.argv[1], sys.argv[2]
s = open(p).read()
s, k = re.subn(r'(?m)^max_steps = \d+$', f'max_steps = {n}', s, count=1)
assert k == 1, k
open(p, 'w').write(s)
PY
      say "rl-9b GATE: max_steps = $steps9 written to $CFG9"
    fi
    wait_gpus_free || exit 1
    say "stage $stage: launching RL ($arm)"
    bash scripts/run_rl_argon_r11.sh "$arm"
    if grep -q "RL_ARGON_R11_${arm}_DONE" "runs/rl_argon_r11_${arm}.log" 2>/dev/null; then
      say "$stage done: $(grep "RL_ARGON_R11_${arm}_DONE" "runs/rl_argon_r11_${arm}.log" | tail -1)"
    else
      say "FATAL $stage left no weights — chain stopped (see runs/rl_argon_r11_${arm}.log, _smoke.log, _train.log)"; exit 1
    fi
    bash scripts/run_rl_argon_r11.sh "$arm" --stop >/dev/null 2>&1 || true   # reward fleet + memguard down before the eval fleet
    ;;
  eval-4b|eval-9b)
    arm=${stage#eval-}
    rundir=$([ "$arm" = 4b ] && echo "$RL4" || echo "$RL9")
    args=$(ckpt_args "rl-mt-argon-$arm" "$rundir")
    [ -n "$args" ] || { say "$stage: no checkpoints at steps $EVAL_STEPS under $rundir — skipping"; continue; }
    wait_gpus_free || exit 1
    say "stage $stage: evaluating$args"
    # shellcheck disable=SC2086
    bash scripts/eval_models.sh $args && say "$stage done" || say "$stage FAILED/partial (runs/eval_models.log) — continuing"
    ;;
  *) say "unknown stage '$stage'"; exit 1 ;;
  esac
done
say "CHAIN_ARGON_R11_DONE"
