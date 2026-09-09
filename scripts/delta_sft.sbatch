#!/usr/bin/env bash
# SFT training on NCSA Delta — one full 8-GPU node.
#
#   bash   scripts/delta_sft.sbatch --prepare [config]   # login node: filter corpus, print step math
#   sbatch scripts/delta_sft.sbatch [config]             # smoke (3 steps) + full run in ONE allocation
#   sbatch --partition=gpuH200x8 --cpus-per-task=96 scripts/delta_sft.sbatch
#
# [config] names a file in configs/sft/delta/ (default: qwen38_27b_mt).
#
# Why smoke + full run share an allocation: the queue wait on the 8-GPU
# partitions is measured in hours-to-days (sbatch --test-only, 2026-09-03:
# gpuA100x8 ~16 h, gpuH200x8 ~2 days), so paying it twice is the expensive
# part. The smoke runs 3 steps into a throwaway dir with checkpointing off,
# and the full run only starts if it completed cleanly under MAX_PCT memory.
# MATRL_SFT_SKIP_SMOKE=1 skips it (e.g. when resuming).
#
# PARTITION / GPUs. gpuA100x8 is 8x A100 40 GB with 2 TB host RAM — the same
# card as the old cluster, so the config's memory layout carries over, and
# the host has room for the HF weight gather the old box could not do.
# gpuH200x8 (8x 141 GB, 2 TB) runs the same config with big headroom but
# costs 2x per hour and queues longer. gpuA100x4 / gpuA40x4 nodes cannot
# hold a 27B full fine-tune (4 cards x 40/48 GB), so this script insists on 8.
#
# COST (billing is MAX over TRES, weights from scontrol show partition):
# gpuA100x8 ~12 SU/h, gpuH200x8 ~24 SU/h per full node. The preflight below
# refuses to start if the wall-clock ceiling would overdraw the balance.

#SBATCH --job-name=matrl-sft
#SBATCH --account=bhoc-delta-gpu
#SBATCH --partition=gpuA100x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --gpus-per-node=8
#SBATCH --time=12:00:00
#SBATCH --output=runs/slurm-sft-%j.log

set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PRIME="${PRIME_RL_ROOT:-$(dirname "$REPO")/prime-rl-upgrade}"
PY="$PRIME/.venv/bin/python"
JOB="${SLURM_JOB_ID:-manual}"
cd "$REPO"

MODE=run
if [ "${1:-}" = "--prepare" ]; then MODE=prepare; shift; fi
NAME="${1:-qwen38_27b_mt}"
CFG="$REPO/configs/sft/delta/${NAME%.toml}.toml"
[ -f "$CFG" ] || { echo "no such config: $CFG" >&2; exit 1; }

# Read the few config values the launcher needs. The corpus paths and the
# model name are defined ONCE, in the config, and read back here.
cfg_get() { grep -m1 "^$1 *=" "$CFG" | sed -E 's/^[^=]*= *//; s/ *#.*$//; s/^"//; s/"$//'; }
MODEL="$(awk '/^\[model\]/{f=1} f && /^name *=/{print; exit}' "$CFG" | sed -E 's/^[^=]*= *"//; s/".*$//')"
RENDERER="$(awk '/^\[renderer\]/{f=1} f && /^name *=/{print; exit}' "$CFG" | sed -E 's/^[^=]*= *"//; s/".*$//')"
DATASET_DIR="$(awk '/^\[data\]/{f=1} f && /^name *=/{print; exit}' "$CFG" | sed -E 's/^[^=]*= *"//; s/".*$//')"
SEQ="$(awk '/^\[data\]/{f=1} f && /^seq_len *=/{print; exit}' "$CFG" | tr -dc 0-9)"
BS="$(awk '/^\[data\]/{f=1} f && /^batch_size *=/{print; exit}' "$CFG" | tr -dc 0-9)"
OUT="$(cfg_get output_dir)"
NGPU_CFG="$(awk '/^\[deployment\]/{f=1} f && /^num_gpus *=/{print; exit}' "$CFG" | tr -dc 0-9)"
SRC_CORPUS="${MATRL_SFT_SOURCE_CORPUS:-$REPO/datasets/matrl_sft_mt_r9/train.jsonl}"
TRAIN_FILE="$DATASET_DIR/train.jsonl"

# ---------------------------------------------------------------- storage --
# Run output -> /work/nvme (500 GB NVMe quota, empty). HF cache stays on
# /projects where the model was pre-downloaded. $HOME is redirected so no
# tool caches into /u (100 GB user quota).
export HF_HOME="${HF_HOME:-$REPO/.cluster-cache/delta/huggingface}"
export HF_HUB_OFFLINE=1            # model + tokenizer are pre-downloaded; never block on the Hub
RUNTIME_HOME="$REPO/.cluster-cache/delta/runtime-home"
mkdir -p "$RUNTIME_HOME" "$(dirname "$OUT")"
export HOME="$RUNTIME_HOME"
export XDG_CACHE_HOME="$HOME/.cache"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PATH="$PRIME/.venv/bin:$PATH"

# ------------------------------------------------------- environment gate --
# Each of these failed silently or fatally at least once; check them in
# seconds rather than discover them after the queue wait.
echo "== environment preflight"
"$PY" -c "import flash_attn" 2>/dev/null \
  || { echo "FATAL: flash_attn is not installed in $PRIME/.venv (attn=flash_attention_2 needs it)" >&2; exit 1; }
grep -q "prefix the template refused" "$PRIME/deps/renderers/renderers/default.py" \
  || { echo "FATAL: patches/prime-rl/0002 (DefaultRenderer prefix deferral) is not applied — the SFT loader would silently train on an EMPTY dataset. See patches/prime-rl/README.md" >&2; exit 1; }
grep -q "deliberate, checked choice" "$PRIME/packages/prime-rl-configs/src/prime_rl/configs/sft.py" \
  || { echo "FATAL: patches/prime-rl/0003 (allow explicit default renderer) is not applied" >&2; exit 1; }
grep -q "isinstance(self.renderer, DefaultRenderer)" "$PRIME/src/prime_rl/trainer/sft/data.py" \
  || { echo "FATAL: patches/prime-rl/0004 (DefaultRenderer role filter in the SFT loader) is not applied — build_training_sample would raise on every row and the run would train on an EMPTY dataset" >&2; exit 1; }
ls -d "$HF_HOME/hub/models--${MODEL//\//--}/snapshots/"*/ >/dev/null 2>&1 \
  || { echo "FATAL: $MODEL is not in $HF_HOME — download it from a login node first" >&2; exit 1; }
echo "   flash_attn, renderer patches, model snapshot: OK"

# ---------------------------------------------------------------- prepare --
# The 27B has its own tokenizer, so the corpus is re-filtered at THIS
# config's seq_len through THIS model's renderer (exact token counts, not
# estimates). Runs on a login node (CPU, ~0.5 s/row via DefaultRenderer).
if [ "$MODE" = prepare ]; then
  [ -s "$SRC_CORPUS" ] || { echo "FATAL: missing source corpus $SRC_CORPUS (download train.jsonl from HF dataset amayuelas/matrl-sft-mt into datasets/matrl_sft_mt_r9/, or set MATRL_SFT_SOURCE_CORPUS)" >&2; exit 1; }
  mkdir -p "$DATASET_DIR"
  echo "== filtering $SRC_CORPUS through renderer '$RENDERER' of $MODEL at seq_len $SEQ"
  ( cd "$PRIME" && "$PY" "$REPO/scripts/filter_corpus_by_render_length.py" "$SRC_CORPUS" \
      --output "$TRAIN_FILE" --seq-len "$SEQ" --model "$MODEL" --renderer "$RENDERER" ) \
    2>&1 | grep -viE '^\[transformers\]|fast path'
  [ -s "$TRAIN_FILE" ] || { echo "FATAL: filter produced no rows" >&2; exit 1; }
fi

[ -s "$TRAIN_FILE" ] || { echo "FATAL: missing $TRAIN_FILE — run: bash $0 --prepare $NAME" >&2; exit 1; }
ROWS=$(wc -l < "$TRAIN_FILE")
MAX_STEPS=$(( ( (ROWS + BS - 1) / BS ) * 3 ))   # 3 epochs, same schedule as the 4B/9B arms
CKPT_INTERVAL=$(( MAX_STEPS / 3 ))               # one checkpoint per epoch
echo "== corpus: $ROWS rows x batch $BS -> $MAX_STEPS steps (3 epochs), checkpoint every $CKPT_INTERVAL"
[ "$MODE" = prepare ] && { echo "prepare done — submit with: sbatch $0 $NAME"; exit 0; }

# ------------------------------------------------------------- SU guard ----
# Same logic as delta_rl.sbatch: refuse to start a job whose wall-clock
# ceiling would overdraw the account. MATRL_DELTA_ALLOW_OVERDRAFT=1 overrides.
NGPU="${SLURM_GPUS_ON_NODE:-$(nvidia-smi --list-gpus 2>/dev/null | wc -l)}"
[ "$NGPU" = "$NGPU_CFG" ] || { echo "FATAL: config wants $NGPU_CFG GPUs, allocation has $NGPU" >&2; exit 1; }
if [ "${MATRL_DELTA_ALLOW_OVERDRAFT:-0}" != "1" ] && command -v accounts >/dev/null 2>&1; then
  balance="$(accounts 2>/dev/null | awk '$1 == "bhoc-delta-gpu" { print $2 }')"
  tlimit="$(squeue -h -j "${SLURM_JOB_ID:-0}" -o '%l' 2>/dev/null | tr -d ' ')"
  hours="$(awk -F'[-:]' '{ if (NF==4) print $1*24 + $2 + $3/60; else if (NF==3) print $1 + $2/60 }' <<<"$tlimit")"
  su_per_gpu_h="$(scontrol show partition "${SLURM_JOB_PARTITION:-}" 2>/dev/null \
    | tr ' ' '\n' | sed -n 's/.*TRESBillingWeights=.*GRES\/gpu=\([0-9.]*\).*/\1/p' \
    | head -1 | awk '{ print $1 / 1000 }')"
  if [ -n "$balance" ] && [ -n "$hours" ] && [ -n "$su_per_gpu_h" ]; then
    cost="$(awk -v h="$hours" -v g="$NGPU" -v w="$su_per_gpu_h" 'BEGIN { printf "%.0f", h * g * w }')"
    echo "== SU preflight: balance ${balance}, this job's ceiling ${cost} SU" \
         "(${hours} h x ${NGPU} GPU x ${su_per_gpu_h} SU/GPU-h on ${SLURM_JOB_PARTITION})"
    if awk -v c="$cost" -v b="$balance" 'BEGIN { exit !(c > b) }'; then
      echo "REFUSING TO START: ${cost} SU exceeds the ${balance} SU balance." >&2
      exit 1
    fi
  fi
fi

echo "== node $(hostname), job $JOB, partition ${SLURM_JOB_PARTITION:-?} =="
nvidia-smi --query-gpu=index,name,memory.total --format=csv
free -g | head -2

launch() {  # $1 = config  $2.. = extra CLI overrides ; log to stdout (slurm log)
  local cfg="$1"; shift
  ( cd "$PRIME" && CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((NGPU-1)))" "$PRIME/.venv/bin/sft" @ "$cfg" "$@" )
}

# ------------------------------------------------------------------ smoke --
# 3 steps into a throwaway dir with the [ckpt] section stripped (ckpt=None ->
# no checkpoint at all; a 27B DCP + HF gather would otherwise add ~15 min and
# ~100 GB to a smoke). Gate: all 3 steps logged, no OOM/traceback, peak
# memory <= MAX_PCT. 92% is where r9 said "fits, but no room for a long-tail
# sequence".
MAX_PCT="${MAX_PCT:-92}"
if [ "${MATRL_SFT_SKIP_SMOKE:-0}" != "1" ]; then
  SMOKE_OUT="$(dirname "$OUT")/.smoke_$NAME"
  SMOKE_CFG="$REPO/configs/sft/delta/.${NAME}_smoke.generated.toml"
  SMOKE_LOG="$REPO/runs/sft-$NAME-$JOB-smoke.log"
  rm -rf "$SMOKE_OUT"
  # Drop the [ckpt] table (up to the next table header) and point output at the throwaway dir.
  awk -v out="$SMOKE_OUT" '
    /^\[ckpt\]/ {skip=1; next}
    /^\[/ {skip=0}
    skip {next}
    /^output_dir *=/ {print "output_dir = \"" out "\""; next}
    {print}' "$CFG" > "$SMOKE_CFG"
  echo; echo "== SMOKE: 3 steps of $NAME -> $SMOKE_OUT (log: $SMOKE_LOG)"; echo
  set +e
  launch "$SMOKE_CFG" --max-steps 3 2>&1 | tee "$SMOKE_LOG"
  set -e
  clean() { sed 's/\x1b\[[0-9;]*m//g' "$SMOKE_LOG"; }
  if clean | grep -qa "CUDA out of memory"; then
    echo "SMOKE FAILED: OOM. Lower max_inflight_activations to 1 or raise cp before retrying." >&2; exit 1
  fi
  if clean | grep -qaE "Traceback|Trainer failed|ChildFailedError"; then
    echo "SMOKE FAILED: trainer raised. Per-rank logs: $SMOKE_OUT/logs/trainer/torchrun" >&2
    grep -rhaE "Error|Exception" "$SMOKE_OUT"/logs/trainer/torchrun/*/attempt_0/*/stdout.log 2>/dev/null | tail -5 | cut -c1-300 >&2 || true
    exit 1
  fi
  steps=$(clean | grep -caE "Step [0-9]+ \|")
  [ "$steps" -ge 3 ] || { echo "SMOKE FAILED: only $steps/3 steps completed" >&2; exit 1; }
  pct=$(clean | grep -oaE "Peak Mem\. [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)" | tail -1 | grep -oE "\([0-9.]+%\)" | tr -dc '0-9.')
  echo "== smoke passed: $steps/3 steps, peak memory ${pct:-unknown}% (limit ${MAX_PCT}%)"
  clean | grep -aE "Step [0-9]+ \|" | cut -c1-200 | tail -3
  if [ -n "$pct" ] && awk -v p="$pct" -v m="$MAX_PCT" 'BEGIN{exit !(p > m)}'; then
    echo "SMOKE FAILED: peak ${pct}% > ${MAX_PCT}% — not launching the full run" >&2; exit 1
  fi
  rm -rf "$SMOKE_OUT"
fi

# --------------------------------------------------------------- full run --
LOG="$REPO/runs/sft-$NAME-$JOB.log"
RESUME=()
if ls -d "$OUT"/checkpoints/step_* >/dev/null 2>&1; then
  echo "== $OUT has checkpoints — resuming from the latest (ckpt.resume_step=-1)"
  RESUME=(--ckpt.resume-step -1)
fi
echo; echo "== FULL RUN: $NAME  max_steps=$MAX_STEPS ckpt.interval=$CKPT_INTERVAL  (log: $LOG)"; echo "== started $(date -Is)"; echo
start=$SECONDS
set +e
launch "$CFG" --max-steps "$MAX_STEPS" --ckpt.interval "$CKPT_INTERVAL" "${RESUME[@]}" 2>&1 | tee "$LOG"
status="${PIPESTATUS[0]}"
set -e
echo "== $NAME finished status=$status after $((SECONDS - start))s ($(date -Is))"
[ "$status" -eq 0 ] || exit "$status"

# ---------------------------------------------------------------- post ----
# vLLM needs the image/video processor configs the trainer does not write
# (Qwen3.5/3.8 are VL-capable classes, even for text-only serving). Copy them
# into EVERY weight checkpoint, since intermediates get served for epoch
# comparison.
SNAP=$(ls -d "$HF_HOME/hub/models--${MODEL//\//--}/snapshots/"*/ | head -1)
n=0
for CKPT in "$OUT"/weights/step_*; do
  [ -d "$CKPT" ] || continue
  cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$CKPT/" && n=$((n+1))
done
if [ "$n" -gt 0 ]; then
  echo "== copied vLLM processor configs into $n weight checkpoint(s) under $OUT/weights"
else
  echo "== WARNING: no HF weight checkpoints under $OUT/weights — if only DCP checkpoints exist, convert with:"
  echo "   $PY scripts/dcp_to_hf.py --ckpt $OUT/checkpoints/step_$MAX_STEPS --base $MODEL --out $OUT/weights/step_$MAX_STEPS --hf-home $HF_HOME"
fi
echo "SFT_JOB_DONE"
