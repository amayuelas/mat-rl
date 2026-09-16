#!/usr/bin/env bash
# Turn-limit ablation driver: evaluate the final RL model at each turn budget
# T, then build the table and the figure. No training.
#
#   setsid nohup bash ablations/turn_limit/chain.sh >> runs/abl_turns_chain.log 2>&1 < /dev/null &
#   bash ablations/turn_limit/chain.sh --plan      # print what it would do, launch nothing
#   bash ablations/turn_limit/chain.sh --status    # per-T state
#   bash ablations/turn_limit/chain.sh --stop      # stop the chain, live lanes, and our servers
#
#   ARMS="2 5 10 20"     turn budgets, in run order (T=1: no tool ever executes; add it only as a diagnostic)
#   ABL_MODEL / ABL_TRACKS / ABL_HINT / ABL_GPUS / ABL_REPLICAS   forwarded to eval_T.sh
#
# Each T is one eval run (results/abl-turns-T<T>); finished ones are skipped,
# so the chain can be restarted. Between runs it waits until the eval GPUs
# (ABL_GPUS + the reward GPU) run nothing but our own MLIP servers, which are
# kept up across the runs and stopped at the end.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
ARMS="${ARMS:-2 5 10 20}"
EVAL_GPUS="${ABL_GPUS:-0,1,2,3}"
REWARD_GPU="${ABL_REWARD_GPU:-7}"
POLL_S=30
ME=$(id -un)
LOG=$REPO/runs/abl_turns_chain.log
say(){ echo "[abl-chain] $(date '+%F %T') $*" | tee -a "$LOG"; }

eval_done(){  # <T>
  local d="results/abl-turns-T$1${ABL_NAME_SUFFIX:-}/raw" t arr
  [ -d "$d" ] || return 1
  IFS=',' read -r -a arr <<< "${ABL_TRACKS:-ood}"
  for t in "${arr[@]}"; do [ -f "$d/mt_$t.json" ] || return 1; done
  return 0
}
eval_alive(){ ps -eo args= | awk '$1=="bash" && $2=="ablations/turn_limit/eval_T.sh"' | grep -q .; }

# GPUs (from the given comma list) not usable right now: any other compute
# process, or >= 2 GiB used with none of our MLIP servers visible on it.
busy_gpus(){  # <comma list of gpu indices>
  local want=",$1," apps
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader 2>/dev/null)
  nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader,nounits | while IFS=', ' read -r idx uuid mem; do
    case "$want" in *",$idx,"*) ;; *) continue;; esac
    ours=0; other=0
    while IFS=', ' read -r auuid apid; do
      [ -n "$auuid" ] && [ "$auuid" = "$uuid" ] || continue
      if [ "$(ps -o user= -p "$apid" 2>/dev/null | tr -d ' ')" = "$ME" ] && ps -o args= -p "$apid" 2>/dev/null | grep -qE 'local_mlip_server|band_gap_server'; then
        ours=1
      else
        other=1
      fi
    done <<< "$apps"
    if [ "$other" = 1 ] || { [ "$ours" = 0 ] && [ "$mem" -ge 2000 ]; }; then printf "%s " "$idx"; fi
  done
}
wait_gpus(){  # <comma list> <what>
  local waited=0 noted=-1 busy h
  while :; do
    busy=$(busy_gpus "$1"); [ -z "$busy" ] && break
    h=$((waited / 3600)); [ "$h" != "$noted" ] && { say "GPUs [$busy] busy — waiting to start $2 (${h} h so far)"; noted=$h; }
    sleep "$POLL_S"; waited=$((waited + POLL_S))
  done
  [ "$waited" -gt 0 ] && say "GPUs free after ${waited}s"
  return 0
}

if [ "${1:-}" = "--stop" ]; then
  for p in $(ps -eo pid=,args= | awk -v me=$$ '$2=="bash" && $3=="ablations/turn_limit/chain.sh" && $1!=me {print $1}'); do kill "$p" 2>/dev/null; done
  for p in $(ps -eo pid=,args= | awk '$2=="bash" && $3=="ablations/turn_limit/eval_T.sh" {print $1}'); do kill "$p" 2>/dev/null; done
  for n in $(ls runs/eval 2>/dev/null | grep '^abl-turns-T.*--lane-'); do .venv/bin/python evals/run.py stop "$n" >/dev/null 2>&1; done
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1
  say "stopped"; exit 0
fi

if [ "${1:-}" = "--status" ] || [ "${1:-}" = "--plan" ]; then
  echo "model: ${ABL_MODEL:-runs/rl/qwen35_mt_prop_r9/weights/step_200}  tracks: ${ABL_TRACKS:-ood}  hint: ${ABL_HINT:-0}  eval GPUs: $EVAL_GPUS (+$REWARD_GPU reward)"
  for T in $ARMS; do echo "  T=$T: $(eval_done "$T" && echo done || echo todo)"; done
  echo "busy GPUs now (of 0-7): [$(busy_gpus 0,1,2,3,4,5,6,7)]"
  eval_alive && echo "an eval_T is running"
  [ "${1:-}" = "--plan" ] && echo "PLAN ONLY — nothing launched"
  exit 0
fi

eval_alive && { say "FATAL an eval_T.sh is already running — stop it first"; exit 1; }
say "START T in [$ARMS]"
for T in $ARMS; do
  eval_done "$T" && { say "T=$T: done"; continue; }
  wait_gpus "$EVAL_GPUS,$REWARD_GPU" "eval T=$T"
  say "T=$T: evaluating"
  ABL_KEEP_SERVERS=1 bash ablations/turn_limit/eval_T.sh "$T" >> "$LOG" 2>&1 \
    && say "T=$T: done" || say "T=$T: FAILED (see runs/eval/abl_turns.log) — continuing"
done
bash scripts/run_reward_replicas.sh --stop >> "$LOG" 2>&1
.venv/bin/python ablations/turn_limit/aggregate.py >> "$LOG" 2>&1 && .venv/bin/python ablations/turn_limit/plot.py >> "$LOG" 2>&1 \
  && say "table + figure -> report-results/ablations/turn_limit/" || say "aggregate/plot FAILED"
say "CHAIN DONE"
bash ablations/turn_limit/chain.sh --status | tee -a "$LOG"
