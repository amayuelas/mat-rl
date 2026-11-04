#!/usr/bin/env bash
# Model-scale SFT arms of the r9 recipe: Qwen3.5-9B and Qwen3.8-27B.
#
#   bash scripts/run_sft_scale.sh 9b  --prepare   # filter corpus, fix max_steps
#   bash scripts/run_sft_scale.sh 9b  --smoke     # 3 steps, throwaway output_dir
#   setsid bash scripts/run_sft_scale.sh 9b &     # full run
#   bash scripts/run_sft_scale.sh 9b  --stop
#
# Same corpus / renderer semantics / 3-epoch schedule as run_sft_r9.sh (4B).
# The two differences that matter are baked into the configs, not here:
#   * the 27B has its own tokenizer, so it needs its OWN filtered corpus;
#   * the 27B is not in MODEL_RENDERER_MAP and must use renderer "default"
#     (see configs/sft/qwen38_27b_mt_cold_start.toml — do not "fix" it to
#     qwen3.5, that silently drops the reasoning-effort system preamble).
#
# Both arms want all 8 GPUs, so run them SEQUENTIALLY. Running them 4+4 in
# parallel would also stack ~280 GiB of pinned FSDP shards on a 376 GiB host.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
HF=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
cd "$REPO"

ARM="${1:?usage: run_sft_scale.sh <9b|27b> [--prepare|--smoke|--stop]}"
case "$ARM" in
  9b)
    MODEL="Qwen/Qwen3.5-9B"
    CFG="$REPO/configs/sft/qwen35_9b_mt_cold_start.toml"
    DATASET_DIR="$REPO/datasets/matrl_sft_mt_r9_9b"
    RUN="qwen35_9b_mt"
    RENDERER="qwen3.5"
    PRESERVE="--preserve-thinking"
    ;;
  9b-lr2e5)
    # Retrain of the 9B arm at the 4B's lr 2e-5 (2026-09-11): same corpus and
    # schedule; the lr-1e-5 run ended at ~2x the 4B's SFT loss. See the config.
    MODEL="Qwen/Qwen3.5-9B"
    CFG="$REPO/configs/sft/qwen35_9b_mt_cold_start_lr2e5.toml"
    DATASET_DIR="$REPO/datasets/matrl_sft_mt_r9_9b"
    RUN="qwen35_9b_mt_lr2e5"
    RENDERER="qwen3.5"
    PRESERVE="--preserve-thinking"
    ;;
  27b)
    MODEL="Qwen/Qwen3.8-27B"
    CFG="$REPO/configs/sft/qwen38_27b_mt_cold_start.toml"
    DATASET_DIR="$REPO/datasets/matrl_sft_mt_r9_27b"
    RUN="qwen38_27b_mt"
    # DefaultRenderer REJECTS preserve_thinking_between_tool_calls, and does
    # not need it: the Qwen3.8 template preserves thinking by default.
    RENDERER="default"
    PRESERVE=""
    ;;
  argon-4b|argon-9b)
    # Gemini 4 Argon corpus (2026-11-04): r9 recipes with only the corpus swapped.
    # Both arms share one render-filtered corpus (identical tokenizers); the
    # source is the coverage-balanced subset, filtered here at true render length.
    if [ "$ARM" = argon-4b ]; then
      MODEL="Qwen/Qwen3.5-4B"; CFG="$REPO/configs/sft/qwen35_mt_argon_cold_start.toml"; RUN="qwen35_mt_argon"
    else
      MODEL="Qwen/Qwen3.5-9B"; CFG="$REPO/configs/sft/qwen35_9b_mt_argon_cold_start.toml"; RUN="qwen35_9b_mt_argon"
    fi
    DATASET_DIR="$REPO/datasets/matrl_sft_mt_argon_render"
    SRC_CORPUS="$REPO/datasets/sft_mt_argon_subset_clean.jsonl"   # minus 16 traces with malformed tool names
    RENDERER="qwen3.5"
    PRESERVE="--preserve-thinking"
    ;;
  *) echo "unknown arm '$ARM' (want 9b, 9b-lr2e5, 27b, argon-4b, argon-9b)"; exit 1 ;;
esac

LOG=$REPO/runs/sft_scale_${ARM}.log
TRAINLOG=$REPO/runs/sft_scale_${ARM}_train.log
PGID=$REPO/runs/.sft_scale_${ARM}_pgid
SRC_CORPUS=${SRC_CORPUS:-$REPO/datasets/matrl_sft_mt_r9/train.jsonl}
say(){ echo "[sft-$ARM] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${2:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; echo stopped; }
  exit 0
fi

# ---------------------------------------------------------------- prepare ---
if [ "${2:-}" = "--prepare" ]; then
  [ -s "$SRC_CORPUS" ] || { say "FATAL missing source corpus $SRC_CORPUS"; exit 1; }
  SEQ=$(grep -m1 '^seq_len' "$CFG" | tr -dc 0-9)
  say "filtering $SRC_CORPUS through the $RENDERER renderer at seq_len ${SEQ}"
  # Measured through the real renderer, not estimated from raw text: the old
  # filter never counted reasoning_content, which is most of this corpus.
  ( cd "$PRIME" && HF_HOME=$HF "$UV" run --no-sync python \
      "$REPO/scripts/filter_corpus_by_render_length.py" "$SRC_CORPUS" \
      --output "$DATASET_DIR/train.jsonl" --seq-len "$SEQ" \
      --model "$MODEL" --renderer "$RENDERER" $PRESERVE ) 2>&1 \
    | grep -viE '^\[transformers\]|fast path' | tee -a "$LOG"
  [ -s "$DATASET_DIR/train.jsonl" ] || { say "FATAL filter produced no rows"; exit 1; }
  rows=$(wc -l < "$DATASET_DIR/train.jsonl")
  bs=$(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9)
  steps=$(( ( (rows + bs - 1) / bs ) * 3 ))
  sed -i "s/^max_steps = .*/max_steps = $steps/" "$CFG"
  sed -i "s/^interval = .*/interval = $(( steps / 3 ))   # ~one checkpoint per epoch/" "$CFG"
  say "corpus ready: $rows rows, batch $bs, max_steps $steps"
  exit 0
fi

# ------------------------------------------------------------- preflight ---
TRAIN_FILE="$DATASET_DIR/train.jsonl"
[ -s "$TRAIN_FILE" ] || { say "FATAL missing $TRAIN_FILE — run --prepare first"; exit 1; }
rows=$(wc -l < "$TRAIN_FILE")
bs=$(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9)
want=$(( ( (rows + bs - 1) / bs ) * 3 ))
have=$(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9)
[ "$want" = "$have" ] || { say "FATAL max_steps=$have but $rows rows needs $want — rerun --prepare"; exit 1; }

GPUS="${SFT_GPUS:-0,1,2,3,4,5,6,7}"
NGPU=$(echo "$GPUS" | tr ',' '\n' | wc -l)
cfg_gpus=$(grep -m1 '^num_gpus' "$CFG" | tr -dc 0-9)
[ "$cfg_gpus" = "$NGPU" ] || { say "FATAL config num_gpus=$cfg_gpus but SFT_GPUS=$GPUS has $NGPU"; exit 1; }
# GPUs can be held by ANOTHER TENANT on this box (it happened on 2026-09-03:
# a ray RL job took all 8 mid-sequence). Failing outright would strand the run,
# so wait it out by default. WAIT_GPUS_MIN=0 restores the old fail-fast.
wait_min="${WAIT_GPUS_MIN:-720}"
waited=0
while true; do
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits -i "$GPUS" \
          | awk -F', ' '$2 >= 2000 {print $1}' | tr '\n' ' ')
  [ -z "$busy" ] && break
  if [ "$waited" -ge "$wait_min" ]; then
    say "FATAL GPUs [$busy] still busy after ${wait_min}min — giving up"
    exit 1
  fi
  [ $((waited % 15)) -eq 0 ] && say "GPUs [$busy] busy (another tenant?) — waiting, ${waited}/${wait_min}min elapsed"
  sleep 60
  waited=$((waited + 1))
done
[ "$waited" -gt 0 ] && say "GPUs free after ${waited}min"
say "preflight OK: $MODEL, $rows rows, $have steps, GPUs $GPUS"

launch(){  # $1 = config, $2 = train log
  setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=$GPUS \
    HF_HOME=$HF \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    $UV run --no-sync sft @ $1 > $2 2>&1" &
  echo $! > "$PGID"
  say "launched (pgid $(cat $PGID), GPUs $GPUS) -> $2"
  wait "$(cat $PGID)" 2>/dev/null
  say "exited $?"
}

# ----------------------------------------------------------------- smoke ---
# seq_len 16384 at this model scale is untested memory territory; r9 peaked at
# 84.5% with a 4B. Three steps is enough to see steady-state Peak Mem. and a
# falling loss, and writes to a throwaway dir so the real run still refuses to
# start on a dirty output_dir.
if [ "${2:-}" = "--smoke" ]; then
  SMOKE_CFG=$REPO/configs/sft/.${ARM}_smoke.generated.toml
  SMOKE_OUT=$REPO/runs/sft/.smoke_${RUN}
  rm -rf "$SMOKE_OUT"
  sed -e 's/^max_steps = .*/max_steps = 3/' \
      -e "s#^output_dir = .*#output_dir = \"$SMOKE_OUT\"#" "$CFG" > "$SMOKE_CFG"
  # Drop [ckpt] interval so a 3-step smoke does not write a checkpoint.
  sed -i '/^interval = /d' "$SMOKE_CFG"
  say "SMOKE: 3 steps -> $SMOKE_OUT"
  launch "$SMOKE_CFG" "$REPO/runs/sft_scale_${ARM}_smoke.log"
  say "--- smoke result ---"
  grep -E "Step [0-9]+ \||CUDA out of memory|Error|Traceback" \
    "$REPO/runs/sft_scale_${ARM}_smoke.log" | tail -12 | tee -a "$LOG"
  exit 0
fi

# ------------------------------------------------------------------ train ---
[ -d "runs/sft/$RUN" ] && { say "FATAL runs/sft/$RUN exists — move it first"; exit 1; }
launch "$CFG" "$TRAINLOG"

# One OOM retry, degrading to a more memory-frugal layout. Which knob is
# available depends on the arm, so pick the first that actually applies —
# r9's blind `sed max_inflight_activations` would be a silent no-op on the 9B,
# whose config has no [model.ac_offloading] block at all, and the "retry"
# would just re-run the identical config and fail the same way.
if [ -z "$(ls -d "$REPO"/runs/sft/$RUN/weights/step_* 2>/dev/null)" ] \
   && grep -q "CUDA out of memory" "$TRAINLOG"; then
  if grep -q '^max_inflight_activations = [2-9]' "$CFG"; then
    say "OOM before first checkpoint — retrying with max_inflight_activations = 1"
    sed -i 's/^max_inflight_activations = .*/max_inflight_activations = 1/' "$CFG"
  elif grep -q '^fsdp_cpu_offload = false' "$CFG"; then
    say "OOM before first checkpoint — retrying with fsdp_cpu_offload = true (slow but known to fit)"
    sed -i 's/^fsdp_cpu_offload = false/fsdp_cpu_offload = true/' "$CFG"
  elif grep -q '^optim_cpu_offload = true' "$CFG"; then
    say "OOM before first checkpoint — retrying with full fsdp_cpu_offload instead of optim-only"
    sed -i 's/^optim_cpu_offload = true/fsdp_cpu_offload = true/' "$CFG"
  else
    say "OOM before first checkpoint and no memory knob left to turn — giving up"
    exit 1
  fi
  mv "$REPO/runs/sft/$RUN" "$REPO/runs/sft/$RUN.oom-$(date +%s)" 2>/dev/null
  cp "$TRAINLOG" "$REPO/runs/sft_scale_${ARM}_train.oom.log"
  launch "$CFG" "$TRAINLOG"
fi

# NOTE: extract the numeric suffix before sorting. `sort -t_ -k2` is wrong on
# these paths (several underscores) and silently picked step_60 over step_459
# on 2026-08-05.
W=$(ls -d "$REPO"/runs/sft/$RUN/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "final weights: ${W:-NONE}"

# vLLM demands processor configs that prime-rl's SFT trainer does not write —
# Qwen3.5/3.8 are VL-capable classes, so serving fails without an image
# processor config even for text-only eval. Copy into EVERY checkpoint, since
# intermediates get served for epoch comparison.
SNAP=$(ls -d "$HF"/hub/models--"$(echo "$MODEL" | tr '/' '-')"/snapshots/*/ 2>/dev/null | head -1)
[ -n "$SNAP" ] || SNAP=$(ls -d "$HF"/hub/models--Qwen--"${MODEL#Qwen/}"/snapshots/*/ 2>/dev/null | head -1)
if [ -n "$SNAP" ]; then
  for CKPT in "$REPO"/runs/sft/$RUN/weights/step_*; do
    [ -d "$CKPT" ] || continue
    cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$CKPT/" 2>/dev/null \
      && say "copied vLLM processor configs into $CKPT" \
      || say "WARNING could not copy processor configs into $CKPT — vLLM serving may fail"
  done
else
  say "WARNING no HF snapshot dir found for $MODEL — processor configs not copied"
fi
say "SFT_SCALE_${ARM}_DONE"
