#!/usr/bin/env bash
# Round-4 SFT: train the ST and MT cold-start students in PARALLEL.
#
#   setsid bash scripts/run_sft_r4.sh &     # log: runs/sft_r4.log
#   bash scripts/run_sft_r4.sh --stop
#
# Unlike run_sft_r3_when_ready.sh, this does not serialize the two lineages
# through a GPU lock: the r3 script had to share a box with MLIP servers and a
# concurrent collection, whereas here all 8 GPUs are free. ST takes 0-3, MT
# takes 4-7.
#
# Data (both mp20_train — see datasets/README.md):
#   ST  amayuelas/matrl-sft-st-r4   1856 rows  seq_len 2048   max_steps 696
#   MT  amayuelas/matrl-sft-mt-r4   1220 rows  seq_len 12288  max_steps 459
# max_steps = ceil(rows/batch)*3, the 3-epoch v3 recipe.
#
# Post-training: prime-rl's SFT trainer does not write the processor configs
# vLLM demands for Qwen3.5 (a VL-capable model class insists on an image
# processor config even for text-only use). Without them the eval grid's vLLM
# server dies on load — so copy them from the base snapshot.
# See memory: matrl-vlm-checkpoint-quirks.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/sft_r4.log
PGIDS=$REPO/runs/.sft_r4_pgids
cd "$REPO"
say(){ echo "[sft-r4] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGIDS" ] || { echo "nothing recorded"; exit 0; }
  while read -r pg l; do kill -- "-$pg" 2>/dev/null && echo "stopped $l"; done < "$PGIDS"
  sleep 5; while read -r pg l; do kill -9 -- "-$pg" 2>/dev/null; done < "$PGIDS"
  rm -f "$PGIDS"; exit 0
fi

# preflight: GPUs actually free, datasets present, no stale output
free=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 2000 {print $1}' | wc -l)
[ "$free" -ge 8 ] || { say "FATAL only $free/8 GPUs free"; exit 1; }
for L in st mt; do
  [ -s "datasets/sft_${L}_train.jsonl" ] || { say "FATAL missing datasets/sft_${L}_train.jsonl"; exit 1; }
  [ -d "runs/sft/qwen35_${L}_r4" ] && { say "FATAL runs/sft/qwen35_${L}_r4 exists — move it first"; exit 1; }
done
say "preflight OK: 8 GPUs free, both datasets present"
: > "$PGIDS"

setsid bash "$REPO/scripts/_sft_train_one.sh" st 0,1,2,3 >> "$LOG" 2>&1 &
echo "$! st" >> "$PGIDS"
setsid bash "$REPO/scripts/_sft_train_one.sh" mt 4,5,6,7 >> "$LOG" 2>&1 &
echo "$! mt" >> "$PGIDS"
say "both lineages launched (pgids: $(awk '{printf "%s=%s ", $2, $1}' "$PGIDS"))"

while :; do
  alive=0
  while read -r pg l; do kill -0 -- "-$pg" 2>/dev/null && alive=$((alive+1)); done < "$PGIDS"
  [ "$alive" -eq 0 ] && break
  sleep 120
done
say "SFT_R4_DONE"
for L in st mt; do
  W=$(ls -d runs/sft/qwen35_${L}_r4/weights/step_* 2>/dev/null \
        | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
  say "  $L -> ${W:-NO WEIGHTS}"
done
