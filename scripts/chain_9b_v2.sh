#!/usr/bin/env bash
# 9B v2 retrain chain (2026-09-11): SFT at lr 2e-5, then property RL v2 from it.
#
#   setsid nohup bash scripts/chain_9b_v2.sh >> runs/9b_v2_chain.log 2>&1 < /dev/null &
#
# 1. SFT   scripts/run_sft_scale.sh 9b-lr2e5  -> runs/sft/qwen35_9b_mt_lr2e5 (~1 h, 8 GPUs)
# 2. check the final checkpoint is complete and servable, report the loss
#    against the lr-1e-5 run (0.79) and the 4B (0.43)
# 3. wait for the SFT to release the GPUs
# 4. RL    scripts/run_rl_9b_prop.sh with configs/rl/qwen35_9b_mt_prop_v2.toml
#          (4-step smoke first: verifies seq_len 40960 fits; then 200 steps)
# A truncation watcher runs alongside RL and only WARNS (runs/9b_v2_trunc_watch.log)
# when truncation is >10% for 10 consecutive steps; stopping stays a human call.
# The SFT eval is deliberately deferred until after RL.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
SFT_RUN=runs/sft/qwen35_9b_mt_lr2e5
SFT_W=$SFT_RUN/weights/step_420
RL_CFG=configs/rl/qwen35_9b_mt_prop_v2.toml
RL_RUN=runs/rl/qwen35_9b_mt_prop_v2
say(){ echo "[9b-v2] $(date '+%F %T') $*"; }

# ---- 1. SFT ----------------------------------------------------------------
say "SFT 9b-lr2e5 starting"
bash scripts/run_sft_scale.sh 9b-lr2e5
[ -d "$SFT_W" ] || { say "FATAL SFT left no $SFT_W — see runs/sft_scale_9b-lr2e5.log"; exit 1; }
[ -f "$SFT_W/preprocessor_config.json" ] || { say "FATAL $SFT_W lacks vLLM processor configs"; exit 1; }
[ -f "$SFT_W/STABLE" ] || say "WARN $SFT_W has no STABLE marker"
loss=$(sed 's/\x1b\[[0-9;]*m//g' "$SFT_RUN/logs/trainer.log" | grep -oE "Loss [0-9.]+" | tail -n 20 \
       | awk '{s+=$2} END {if (NR) printf "%.3f", s/NR}')
say "SFT done: $SFT_W, last-20-step mean loss ${loss:-?} (lr-1e-5 run 0.794, 4B 0.431)"

# ---- 2. GPUs free ----------------------------------------------------------
for _ in $(seq 90); do
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 >= 2000 {print $1}' | tr '\n' ' ')
  [ -z "$busy" ] && break
  sleep 10
done
[ -z "$busy" ] || { say "FATAL GPUs [$busy] still busy 15 min after SFT"; exit 1; }
say "all GPUs free"

# ---- 3. truncation watcher (warn only) ------------------------------------
setsid bash -c '
  cd '"$REPO"'
  W=runs/9b_v2_trunc_watch.log
  O='"$RL_RUN"'/logs/orchestrator.log
  while [ ! -f "$O" ]; do sleep 60; done
  echo "[trunc-watch] $(date "+%F %T") watching $O" >> $W
  last=-1
  while true; do
    sed "s/\x1b\[[0-9;]*m//g" "$O" | grep -oE "Step [0-9]+ .*Truncation [0-9.]+%" \
      | sed -E "s/Step ([0-9]+) .*Truncation ([0-9.]+)%/\1 \2/" > runs/.9b_v2_trunc.tmp 2>/dev/null
    cur=$(tail -n 1 runs/.9b_v2_trunc.tmp | cut -d" " -f1)
    if [ -n "$cur" ] && [ "$cur" != "$last" ]; then
      last=$cur
      streak=$(tail -n 10 runs/.9b_v2_trunc.tmp | awk "\$2 > 10 {n++} END {print n+0}")
      rows=$(wc -l < runs/.9b_v2_trunc.tmp)
      t=$(tail -n 1 runs/.9b_v2_trunc.tmp | cut -d" " -f2)
      if [ "$rows" -ge 10 ] && [ "$streak" -ge 10 ]; then
        echo "[trunc-watch] $(date "+%F %T") WARN step $cur: truncation >10% for 10 consecutive steps (last $t%) — STOP RULE" >> $W
      else
        echo "[trunc-watch] $(date "+%F %T") step $cur truncation $t%" >> $W
      fi
    fi
    rm -f runs/.9b_v2_trunc.tmp
    grep -q "Orchestrator finished" "$O" 2>/dev/null && { echo "[trunc-watch] orchestrator finished" >> $W; exit 0; }
    sleep 120
  done' >/dev/null 2>&1 < /dev/null &
say "truncation watcher started (runs/9b_v2_trunc_watch.log)"

# ---- 4. RL v2 --------------------------------------------------------------
say "RL v2 starting: $RL_CFG (smoke 4 steps, then 200)"
RL_CFG=$RL_CFG RL_TAG=9b_prop_v2 bash scripts/run_rl_9b_prop.sh
rc=$?
say "RL launcher exited rc=$rc — see runs/rl_9b_prop_v2.log"
say "CHAIN_9B_V2_DONE"
