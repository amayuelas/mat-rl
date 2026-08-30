#!/usr/bin/env bash
# r9 scheduler: wait for the native-summary collection to finish, build the
# SFT corpus, then hand off to the SFT -> RL chain.
#
#   setsid bash scripts/run_r9_after_collect.sh &     # log: runs/r9_schedule.log
#
# Stages:
#   1. wait for "COLLECT_MT_DONE -> runs/distill-mt-gemini31-r9" in
#      runs/collect_mt_sft.log (a FATAL after the collection launch aborts)
#   2. bash scripts/run_sft_r9.sh --prepare   (convert + subset + length
#      filter at the config's seq_len + max_steps rewrite)
#   3. bash scripts/run_r9_chain.sh           (SFT, then RL from its weights;
#      the chain stops the reward replicas and waits up to 24h for 8 GPUs)
#
# The chain's own preflight is the gate for stage 3 — corpus size, RL config,
# property tables, reward protocol. Nothing here duplicates it.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
COLLECT_LOG=$REPO/runs/collect_mt_sft.log
OUT_TAG="runs/distill-mt-gemini31-r9"
LOG=$REPO/runs/r9_schedule.log
cd "$REPO"
say(){ echo "[r9-schedule] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

say "waiting for collection -> $OUT_TAG"
# Only consider log lines written AFTER this scheduler started, so stale
# COLLECT_MT_DONE / FATAL lines from earlier batches cannot satisfy the wait.
START_LINES=$(wc -l < "$COLLECT_LOG")
while :; do
  new=$(tail -n +"$((START_LINES + 1))" "$COLLECT_LOG" 2>/dev/null)
  echo "$new" | grep -q "COLLECT_MT_DONE -> $OUT_TAG" && break
  echo "$new" | grep -qE "\[collect-mt\].*FATAL" && fail "collection reported FATAL — see $COLLECT_LOG"
  pgrep -f "[v]f-eval matrl-multiturn" >/dev/null || pgrep -f "[c]ollect_mt_sft.sh" >/dev/null \
    || { sleep 120; echo "$new" | grep -q "COLLECT_MT_DONE -> $OUT_TAG" && break
         tail -n +"$((START_LINES + 1))" "$COLLECT_LOG" | grep -q "COLLECT_MT_DONE -> $OUT_TAG" && break
         fail "collection process gone without COLLECT_MT_DONE"; }
  sleep 120
done
n=$(cat "$REPO/$OUT_TAG"/evals/*/*/results.jsonl 2>/dev/null | wc -l)
say "collection done: $n rollouts"

# The proxy is only needed for collection.
pkill -f "[g]emini_native_proxy" 2>/dev/null && say "gemini proxy stopped"

say "stage: prepare corpus"
bash scripts/run_sft_r9.sh --prepare >> "$LOG" 2>&1 || fail "--prepare failed (see $LOG)"
rows=$(wc -l < "$REPO/datasets/matrl_sft_mt_r9/train.jsonl")
say "corpus ready: $rows rows"
[ "$rows" -ge 500 ] || fail "corpus too small ($rows rows) — inspect gated yields before training"

say "stage: SFT -> RL chain (runs/r9_chain.log)"
bash scripts/run_r9_chain.sh
say "chain exited $? — R9_SCHEDULE_DONE"
