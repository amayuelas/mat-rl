#!/usr/bin/env bash
# Plain-RL ablation eval (user, 2026-11-09): once the plain arm (scripts/run_rl_argon_r11_plain.sh)
# (configs/rl/qwen35_mt_argon_prop_r11_plain.toml) finishes, evaluate its final
# checkpoint (step 300) on mt id + ood + uncond — same protocol as
# scripts/eval_argon_r11_4b_final.sh for the r11 4B arm.
#
#   setsid nohup bash scripts/eval_argon_r11_4b_plain_final.sh >/dev/null 2>&1 < /dev/null &
#   log: runs/eval_argon_r11_4b_plain_final.log
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/eval_argon_r11_4b_plain_final.log
RLLOG=$REPO/runs/rl_argon_r11_4b-plain.log
W=$REPO/runs/rl/qwen35_mt_argon_prop_r11_plain/weights/step_300
NAME=rl-mt-argon-4b-plain-300
say(){ echo "[eval-4b-plain-final] $(date '+%F %T') $*" | tee -a "$LOG"; }

say "waiting for RL_ARGON_R11_4b-plain_DONE|FAILED in $RLLOG"
waited=0
until grep -qE "RL_ARGON_R11_4b-plain_(DONE|FAILED)|SMOKE FAILED" "$RLLOG" 2>/dev/null; do
  [ $((waited % 3600)) -eq 0 ] && say "still training ($((waited/60)) min)"
  sleep 60; waited=$((waited+60))
done
say "$(grep -E "RL_ARGON_R11_4b-plain_(DONE|FAILED)|SMOKE FAILED" "$RLLOG" | tail -1)"
bash scripts/run_rl_argon_r11_plain.sh --stop >/dev/null 2>&1 || true   # reward fleet + memguard down

[ -f "$W/config.json" ] || { say "FATAL no final weights at $W — not evaluating"; exit 1; }

waited=0
while :; do
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}')
  [ -z "$busy" ] && { sleep 120; busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}'); }
  [ -z "$busy" ] && break
  [ $((waited % 1800)) -eq 0 ] && say "waiting for GPUs [$busy]"
  sleep 60; waited=$((waited+60))
done

say "evaluating $NAME on id,ood,uncond"
if bash scripts/eval_models.sh --tracks id,ood,uncond "$NAME=$W"; then
  say "EVAL_ARGON_R11_4B_PLAIN_FINAL_DONE"
else
  say "EVAL_ARGON_R11_4B_PLAIN_FINAL_FAILED (see runs/eval_models.log)"; exit 1
fi
