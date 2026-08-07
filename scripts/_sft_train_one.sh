#!/usr/bin/env bash
# Train ONE SFT lineage. Called by run_sft_r4.sh; not meant to be run directly.
#
#   _sft_train_one.sh <st|mt> <gpu-list>
#
# Separate file rather than an inlined `bash -c` function: inlining under double
# quotes expands $1/$L in the PARENT shell, which silently produced a config
# path of qwen35__r4_cold_start.toml and failed instantly.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/sft_r4.log
L="${1:?lineage}"
G="${2:?gpus}"
CFG="$REPO/configs/sft/qwen35_${L}_r4_cold_start.toml"
cd "$REPO"
say(){ echo "[sft-r4:$L] $(date '+%F %T') $*" >> "$LOG"; }

[ -f "$CFG" ] || { say "FATAL missing config $CFG"; exit 1; }
say "starting on GPUs $G — $(grep -m1 'max_steps' "$CFG") $(grep -m1 'seq_len' "$CFG")"

( cd "$PRIME" && CUDA_VISIBLE_DEVICES="$G" \
    HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    "$UV" run --no-sync sft @ "$CFG" > "$REPO/runs/sft_r4_${L}.log" 2>&1 )
code=$?
say "training exited $code"
[ $code -eq 0 ] || exit $code

# NOTE: `sort -t_ -k2` is WRONG here — the path contains several underscores
# (qwen35_mt_r4, step_459), so field 2 is "mt" and every entry ties, making
# `tail -1` arbitrary. It silently picked step_60 over the final step_459 on
# 2026-08-05. Extract the numeric suffix and sort on that instead.
W=$(ls -d "$REPO"/runs/sft/qwen35_${L}_r4/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "final weights: ${W:-NONE}"

# vLLM needs processor configs prime-rl's SFT trainer does not write: Qwen3.5 is
# a VL-capable model class, so vLLM demands an image processor config even for
# text-only serving. Without these the eval grid's vLLM server dies on load.
# See memory: matrl-vlm-checkpoint-quirks.
SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
if [ -n "$SNAP" ] && [ -n "$W" ]; then
  cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$W/" 2>/dev/null \
    && say "copied vLLM processor configs into $W" \
    || say "WARNING could not copy processor configs — vLLM serving may fail"
fi
say "LINEAGE_DONE"
