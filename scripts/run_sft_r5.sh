#!/usr/bin/env bash
# Round-5 SFT: MT lineage only (property-conditioned corpus).
#
#   bash scripts/run_sft_r5.sh --prepare    # convert + count + fix max_steps
#   setsid bash scripts/run_sft_r5.sh &     # train  (log: runs/sft_r5.log)
#   bash scripts/run_sft_r5.sh --stop
#
# ST is not retrained here: the property work is multi-turn only (the tools
# exist only in matrl-multiturn), so the ST lineage is unchanged from r4.
#
# --prepare converts EVERY collected batch into one corpus:
#   r5 batch 1 (seed 0) + batch 2 (seed 1) + both pilots + both probes, all
#   collected through the same env/prompt, plus the r4 corpus as the
#   composition backbone (rewritten onto the 8-tool system prompt).
# It then rewrites max_steps in the config to ceil(rows/batch)*3, because a
# stale max_steps silently trains the wrong number of epochs.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/sft_r5.log
CFG=$REPO/configs/sft/qwen35_mt_r5_cold_start.toml
CORPUS=$REPO/datasets/sft_mt_r5_train.jsonl
PGID=$REPO/runs/.sft_r5_pgid
cd "$REPO"
say(){ echo "[sft-r5] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; echo stopped; }
  exit 0
fi

if [ "${1:-}" = "--prepare" ]; then
  say "converting all collected batches -> $CORPUS"
  SRC=()
  for d in distill-mt-gemini31-r5 distill-mt-gemini31-r5b \
           distill-mt-gemini31-r5-pilot2 conc-probe conc-probe-fixed \
           distill-mt-gemini31-r4; do
    for f in "$REPO"/runs/"$d"/evals/*/*/results.jsonl; do
      [ -f "$f" ] && SRC+=("$f")
    done
  done
  [ "${#SRC[@]}" -gt 0 ] || { say "FATAL no results.jsonl found"; exit 1; }
  say "sources: ${#SRC[@]} result files"
  # NOTE: pilot 1 (distill-mt-gemini31-r5-pilot) is deliberately EXCLUDED — it
  # predates the property prompt fix, so its traces show the agent ignoring the
  # property tools, which is the opposite of what this corpus teaches.
  .venv/bin/python scripts/convert_rollouts_to_sft.py "${SRC[@]}" \
    --output "$CORPUS" --append-submit --property-tools | tee -a "$LOG"
  rows=$(wc -l < "$CORPUS")
  steps=$(( ( (rows + 7) / 8 ) * 3 ))
  say "corpus $rows rows -> max_steps $steps (3 epochs at batch 8)"
  sed -i "s/^max_steps = .*/max_steps = $steps/" "$CFG"
  sed -i "s/^interval = .*/interval = $(( steps / 3 ))   # ~one checkpoint per epoch; final weights used for eval/" "$CFG"
  # prime-rl calls load_dataset(name, ...), which accepts a local directory
  # and infers the jsonl builder — so the corpus trains straight from disk.
  mkdir -p "$REPO/datasets/matrl_sft_mt_r5"
  # Drop traces longer than seq_len rather than letting the trainer truncate
  # them: truncation cuts the END of a multi-turn episode, removing the submit
  # turn, so the model would train on episodes that never conclude.
  SEQ=$(grep -m1 '^seq_len' "$CFG" | tr -dc 0-9)
  HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    .venv/bin/python scripts/filter_corpus_by_length.py "$CORPUS" \
      --output "$REPO/datasets/matrl_sft_mt_r5/train.jsonl" --seq-len "${SEQ:-12288}" | tee -a "$LOG"
  rows=$(wc -l < "$REPO/datasets/matrl_sft_mt_r5/train.jsonl")
  steps=$(( ( (rows + 7) / 8 ) * 3 ))
  sed -i "s/^max_steps = .*/max_steps = $steps/" "$CFG"
  sed -i "s/^interval = .*/interval = $(( steps / 3 ))   # ~one checkpoint per epoch/" "$CFG"
  say "local dataset dir ready: datasets/matrl_sft_mt_r5 ($rows rows, max_steps $steps)"
  say "next: bash scripts/run_reward_replicas.sh --stop && setsid bash scripts/run_sft_r5.sh &"
  exit 0
fi

# --- training ---
# The trainer loads the filtered dataset dir, not $CORPUS — validate that one,
# or a length filter that drops rows leaves max_steps describing a corpus the
# trainer never sees.
TRAIN_FILE="$REPO/datasets/matrl_sft_mt_r5/train.jsonl"
[ -s "$TRAIN_FILE" ] || { say "FATAL missing $TRAIN_FILE — run --prepare first"; exit 1; }
[ -d "runs/sft/qwen35_mt_r5" ] && { say "FATAL runs/sft/qwen35_mt_r5 exists — move it first"; exit 1; }
rows=$(wc -l < "$TRAIN_FILE")
want=$(( ( (rows + 7) / 8 ) * 3 ))
have=$(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9)
[ "$want" = "$have" ] || { say "FATAL max_steps=$have but corpus of $rows rows needs $want — rerun --prepare"; exit 1; }
free=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2000 {print $1}' | wc -l)
[ "$free" -ge 8 ] || { say "FATAL only $free GPUs free (need 8) — stop the MLIP servers first:"; say "  bash scripts/run_reward_replicas.sh --stop"; exit 1; }
say "preflight OK: $rows rows, $have steps, $free GPUs free"

setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  $UV run --no-sync sft @ $CFG > $REPO/runs/sft_r5_mt.log 2>&1" &
echo $! > "$PGID"
say "training launched (pgid $(cat $PGID))"
wait "$(cat $PGID)" 2>/dev/null
say "training exited $?"

W=$(ls -d "$REPO"/runs/sft/qwen35_mt_r5/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "final weights: ${W:-NONE}"
# vLLM needs processor configs prime-rl's SFT trainer does not write (Qwen3.5
# is a VL-capable class and vLLM demands an image processor config even for
# text-only serving). See memory: matrl-vlm-checkpoint-quirks.
SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
# EVERY checkpoint, not just the final one. Intermediate checkpoints exist to
# be served — comparing epochs for entropy collapse before RL is exactly that
# use — and without these configs vLLM fails to load them with an error that
# points at the model class, not at a missing file.
if [ -n "$SNAP" ]; then
  for CKPT in "$REPO"/runs/sft/qwen35_mt_r5/weights/step_*; do
    [ -d "$CKPT" ] || continue
    cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$CKPT/" 2>/dev/null \
      && say "copied vLLM processor configs into $CKPT" \
      || say "WARNING could not copy processor configs into $CKPT — vLLM serving may fail"
  done
fi
say "SFT_R5_DONE"
