#!/usr/bin/env bash
# Run the two model-scale SFT arms back to back: 9B first, then 27B.
#
#   setsid bash scripts/chain_sft_scale.sh > runs/sft_scale_chain.log 2>&1 &
#
# Sequential by necessity, not preference: both arms take all 8 GPUs, and
# running them 4+4 would also stack ~280 GiB of pinned FSDP shards on a
# 376 GiB host.
#
# Assumes the 9B is already in flight (its own gate launched it). This script
# waits for the 9B to land, then does the 27B end to end: prepare -> smoke ->
# gate -> full run. Every stage is fail-closed; the 27B never starts training
# on a corpus that failed to build or a smoke that OOMed.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
CHAIN=$REPO/runs/sft_scale_chain.log
say(){ echo "[chain] $(date '+%F %T') $*" | tee -a "$CHAIN"; }

# ------------------------------------------------------------ 1. wait 9B ---
# The 9B is done when its runner writes the DONE marker. Also bail out if the
# runner died without ever producing weights.
say "waiting for the 9B arm to finish"
while true; do
  if grep -qa "SFT_SCALE_9b_DONE" "$REPO/runs/sft_scale_9b.log" 2>/dev/null; then
    say "9B arm finished"
    break
  fi
  if grep -qa "FAIL:" "$REPO/runs/sft_scale_9b_gate.log" 2>/dev/null; then
    say "ABORT: the 9B gate failed — not starting the 27B. See runs/sft_scale_9b_gate.log"
    exit 1
  fi
  sleep 120
done

W9=$(ls -d "$REPO"/runs/sft/qwen35_9b_mt/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "9B final weights: ${W9:-NONE}"
[ -n "$W9" ] || { say "ABORT: 9B produced no weights"; exit 1; }

# ------------------------------------------------------- 2. prepare 27B ----
# The corpus filter may still be running from the setup session; wait it out
# rather than racing it, then (re)run --prepare so max_steps matches the rows
# that actually landed.
while pgrep -f "filter_corpus_by_render_length.py.*Qwen3.8-27B" > /dev/null 2>&1; do
  say "27B corpus filter still running, waiting"
  sleep 60
done
say "preparing the 27B arm"
bash "$REPO/scripts/run_sft_scale.sh" 27b --prepare || { say "ABORT: 27B prepare failed"; exit 1; }
rows=$(wc -l < "$REPO/datasets/matrl_sft_mt_r9_27b/train.jsonl")
[ "$rows" -gt 0 ] || { say "ABORT: 27B corpus is empty"; exit 1; }
say "27B corpus: $rows rows"

# ---------------------------------------------------------- 3. smoke 27B ---
# 27.36B params at seq_len 16384 is new memory territory. The 9B smoked at
# 49.4%, and the dominant term (fp32 logits, seq_len x 248320) is identical
# between the arms, so this is expected to fit — but it is cheap to prove.
say "smoke-testing the 27B (3 steps)"
bash "$REPO/scripts/run_sft_scale.sh" 27b --smoke || say "27B smoke returned nonzero (gate will adjudicate)"

# ----------------------------------------------------- 4. gate + full run --
say "handing off to the 27B gate"
bash "$REPO/scripts/gate_sft_scale.sh" 27b
code=$?
say "27B gate/run exited $code"
say "CHAIN_DONE"
exit $code
