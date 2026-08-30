#!/usr/bin/env bash
# Round-8 SFT: MT lineage, reasoning-in-native-channel corpus.
#
#   bash scripts/run_sft_r9.sh --prepare    # convert + subset + count + fix max_steps
#   setsid bash scripts/run_sft_r9.sh &     # train  (log: runs/sft_r9.log)
#   bash scripts/run_sft_r9.sh --stop
#
# NEW vs r5: the collection prompt requires per-turn <reasoning>, and
# convert_rollouts_to_sft.py relocates it into reasoning_content — the
# qwen3.5 renderer (enabled in the config, preserve_thinking_between_tool_calls
# = true) emits it as native per-turn <think> blocks. See
# configs/sft/qwen35_mt_r9_cold_start.toml header.
#
# SOURCES: r8 batches only (r8 seed 0, r8b seed 1, r8-pilot seed 7).
# The r5/r4 corpora are deliberately EXCLUDED, unlike r5 which folded r4 in:
#   * their traces carry ZERO reasoning (the field this corpus exists to
#     teach), diluting the signal with 5000 bare tool-call episodes;
#   * their property prompts are the old ±tol "near X" tasks, replaced by
#     the PLaID++ bins/ladder — the task text no longer matches training.
# PROTOCOL NOTE: r8 batch 1 predates the env_response reasoning nudge
# (matrl/envs/stability_multi_turn.py), so its TOOL messages lack the
# "[Begin your next message with a <reasoning> block...]" line that r8b, the
# pilot, and the RL-time env all have. Accepted mismatch: one line of tool
# text, same tools, same tasks. Reasoning coverage is ~37% in both batches.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/sft_r9.log
CFG=$REPO/configs/sft/qwen35_mt_r9_cold_start.toml
CORPUS=$REPO/datasets/sft_mt_r9_train.jsonl
SUBSET=$REPO/datasets/sft_mt_r9_subset.jsonl
DATASET_DIR=$REPO/datasets/matrl_sft_mt_r9
PGID=$REPO/runs/.sft_r9_pgid
cd "$REPO"
say(){ echo "[sft-r9] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; echo stopped; }
  exit 0
fi

if [ "${1:-}" = "--prepare" ]; then
  say "converting r8 batches -> $CORPUS"
  SRC=()
  for d in ${R9_SOURCES:-distill-mt-gemini31-r9}; do   # native-summary batches only; add r9b etc. as collected
    for f in "$REPO"/runs/"$d"/evals/*/*/results.jsonl; do
      [ -f "$f" ] && SRC+=("$f")
    done
  done
  [ "${#SRC[@]}" -gt 0 ] || { say "FATAL no results.jsonl found"; exit 1; }
  say "sources: ${#SRC[@]} result files"
  .venv/bin/python scripts/convert_rollouts_to_sft.py "${SRC[@]}" \
    --output "$CORPUS" --append-submit --property-tools | tee -a "$LOG"
  say "full corpus: $(wc -l < "$CORPUS") rows"

  # Coverage-balanced subset — same rationale as r5 (see
  # scripts/build_sft_subset.py header): keep scarce property traces, cap
  # abundant composition modes, select for episode-shape diversity.
  .venv/bin/python scripts/build_sft_subset.py "$CORPUS" \
    --output "$SUBSET" --seed 0 | tee -a "$LOG"

  # Drop traces longer than seq_len rather than letting the trainer truncate:
  # truncation cuts the END of an episode, removing the submit turn.
  # NOTE: reasoning_content adds tokens vs r5 — watch the drop count this
  # prints; if it climbs past a few %, revisit seq_len in the config.
  SEQ=$(grep -m1 '^seq_len' "$CFG" | tr -dc 0-9)
  mkdir -p "$DATASET_DIR"
  HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    .venv/bin/python scripts/filter_corpus_by_length.py "$SUBSET" \
      --output "$DATASET_DIR/train.jsonl" --seq-len "${SEQ:-12288}" | tee -a "$LOG"
  rows=$(wc -l < "$DATASET_DIR/train.jsonl")
  steps=$(( ( (rows + 7) / 8 ) * 3 ))
  sed -i "s/^max_steps = .*/max_steps = $steps/" "$CFG"
  sed -i "s/^interval = .*/interval = $(( steps / 3 ))   # ~one checkpoint per epoch/" "$CFG"
  say "local dataset dir ready: $DATASET_DIR ($rows rows, max_steps $steps)"
  say "next: bash scripts/run_reward_replicas.sh --stop && setsid bash scripts/run_sft_r9.sh &"
  exit 0
fi

# --- training ---
TRAIN_FILE="$DATASET_DIR/train.jsonl"
[ -s "$TRAIN_FILE" ] || { say "FATAL missing $TRAIN_FILE — run --prepare first"; exit 1; }
[ -d "runs/sft/qwen35_mt_r9" ] && { say "FATAL runs/sft/qwen35_mt_r9 exists — move it first"; exit 1; }
rows=$(wc -l < "$TRAIN_FILE")
want=$(( ( (rows + 7) / 8 ) * 3 ))
have=$(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9)
[ "$want" = "$have" ] || { say "FATAL max_steps=$have but corpus of $rows rows needs $want — rerun --prepare"; exit 1; }
# GPU set: default 0-3 (4-7 belong to another tenant). Must match
# [deployment].num_gpus in the config.
GPUS="${SFT_GPUS:-0,1,2,3}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
cfg_gpus=$(grep -m1 '^num_gpus' "$CFG" | tr -dc 0-9)
[ "$cfg_gpus" = "$NGPU" ] || { say "FATAL config num_gpus=$cfg_gpus but SFT_GPUS=$GPUS has $NGPU"; exit 1; }
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" | awk -F', ' '$2 >= 2000 {print $1}' | tr '\n' ' ')
[ -z "$busy" ] || { say "FATAL GPUs [$busy] busy — stop the MLIP servers first:"; say "  bash scripts/run_reward_replicas.sh --stop"; exit 1; }
say "preflight OK: $rows rows, $have steps, GPUs $GPUS free"

launch_train(){
  setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=$GPUS \
    HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $UV run --no-sync sft @ $CFG > $REPO/runs/sft_r9_mt.log 2>&1" &
  echo $! > "$PGID"
  say "training launched (pgid $(cat $PGID), GPUs $GPUS)"
  wait "$(cat $PGID)" 2>/dev/null
  say "training exited $?"
}
launch_train
# seq_len 16384 on 4 GPUs is untested memory territory (12288 on 8 peaked at
# 93%). If the run dies of OOM before writing any weights, retry ONCE with
# the activation-offload pipeline shallowed (2 -> 1 in-flight activations).
if [ -z "$(ls -d "$REPO"/runs/sft/qwen35_mt_r9/weights/step_* 2>/dev/null)" ] \
   && grep -q "CUDA out of memory" "$REPO/runs/sft_r9_mt.log"; then
  say "OOM before first checkpoint — retrying once with max_inflight_activations = 1"
  sed -i 's/^max_inflight_activations = .*/max_inflight_activations = 1/' "$CFG"
  mv "$REPO/runs/sft/qwen35_mt_r9" "$REPO/runs/sft/qwen35_mt_r9.oom-$(date +%s)"
  cp "$REPO/runs/sft_r9_mt.log" "$REPO/runs/sft_r9_mt.oom.log"
  launch_train
fi

W=$(ls -d "$REPO"/runs/sft/qwen35_mt_r9/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "final weights: ${W:-NONE}"
# vLLM needs processor configs prime-rl's SFT trainer does not write (Qwen3.5
# is a VL-capable class; vLLM demands an image processor config even for
# text-only serving). Copy into EVERY checkpoint — intermediates get served
# for epoch comparison. See memory: matrl-vlm-checkpoint-quirks.
SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
if [ -n "$SNAP" ]; then
  for CKPT in "$REPO"/runs/sft/qwen35_mt_r9/weights/step_*; do
    [ -d "$CKPT" ] || continue
    cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$CKPT/" 2>/dev/null \
      && say "copied vLLM processor configs into $CKPT" \
      || say "WARNING could not copy processor configs into $CKPT — vLLM serving may fail"
  done
fi
say "SFT_R9_DONE"
