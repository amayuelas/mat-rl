#!/usr/bin/env bash
# Round-3 pipeline stage 2: evaluate collected data and run SFT per lineage,
# each as soon as ITS data is ready (ST filtering finishes hours before the
# MT teacher rollouts — no reason to serialize behind the full collection).
#
#   bash scripts/run_sft_r3_when_ready.sh st   # wait for ST data -> ST SFT
#   bash scripts/run_sft_r3_when_ready.sh mt   # wait for full collection -> MT SFT
#
# Both lineages log to runs/sft_r3_chain.log. GPU acquisition is serialized
# through a lock file so the two chains never claim the same 4 GPUs.
set -uo pipefail

REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/sft_r3_chain.log
GPU_LOCK=$REPO/runs/.sft_gpu_lock
LINEAGE="${1:?usage: run_sft_r3_when_ready.sh <st|mt>}"
cd "$REPO"
say() { echo "[sft-chain:$LINEAGE] $(date '+%F %T') $*" >> "$LOG"; }

# ---- 1. wait for this lineage's data ---------------------------------------
if [ "$LINEAGE" = "st" ]; then
  say "waiting for ST data (hub push marker in runs/collect_r3.log)"
  while ! grep -q "matrl-sft-st-r3" runs/collect_r3.log 2>/dev/null; do
    grep -q "^COLLECTION_EXIT=[^0]" runs/collect_r3.log 2>/dev/null && {
      say "ABORT: collection failed before ST data"; exit 1; }
    sleep 60
  done
  DATA=data/sft/st_filtered_r3.jsonl; N_IN=3000; V3=1875; FLOOR=600
  CFG=configs/sft/qwen35_st_r3_cold_start.toml
else
  say "waiting for full collection (COLLECTION_EXIT in runs/collect_r3.log)"
  while ! grep -q "^COLLECTION_EXIT=" runs/collect_r3.log 2>/dev/null; do sleep 60; done
  # LAST occurrence, not first: a killed-and-retried collection run appends
  # a second COLLECTION_EXIT= line, and the retry's outcome is what matters.
  CODE=$(grep "^COLLECTION_EXIT=" runs/collect_r3.log | tail -1 | cut -d= -f2)
  [ "$CODE" = "0" ] || { say "ABORT: collection exited $CODE"; exit 1; }
  DATA=data/sft/mt_traces_r3.jsonl; N_IN=1000; V3=477; FLOOR=150
  CFG=configs/sft/qwen35_mt_r3_cold_start.toml
fi
say "data ready: $DATA"

# ---- 2. evaluate + size ----------------------------------------------------
ROWS=$(.venv/bin/python - "$DATA" "$N_IN" "$V3" "$FLOOR" 2>>"$LOG" <<'PY'
import json, sys

path, n_in, v3, floor = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
rows = [json.loads(l) for l in open(path)]
modes, lengths = {}, []
for r in rows:
    meta = r.get("metadata") or {}
    info = meta.get("info") or {}
    if isinstance(info, str):
        try: info = json.loads(info)
        except Exception: info = {}
    key = info.get("target_type", "?")
    modes[key] = modes.get(key, 0) + 1
    lengths.append(sum(len(str(m.get("content") or "")) for m in r.get("messages", [])) // 4)
ls = sorted(lengths)
print(f"--- {path}", file=sys.stderr)
print(f"  rows: {len(rows)} / {n_in} input ({100*len(rows)/n_in:.1f}%; v3 kept {v3})", file=sys.stderr)
print(f"  mode mix: {modes}", file=sys.stderr)
if ls:
    print(f"  est tokens: p50={ls[len(ls)//2]} p90={ls[int(0.9*(len(ls)-1))]} max={ls[-1]}", file=sys.stderr)
if len(rows) < floor:
    print(f"  ABORT: below sanity floor {floor}", file=sys.stderr)
    sys.exit(2)
print(len(rows))
PY
)
[ $? -eq 0 ] && [ -n "$ROWS" ] || { say "ABORT: data evaluation failed sanity checks"; exit 2; }
say "data evaluation passed: $ROWS rows"

.venv/bin/python - "$CFG" "$ROWS" >> "$LOG" 2>&1 <<'PY'
import math, re, sys

cfg, rows = sys.argv[1], int(sys.argv[2])
s = open(cfg).read()
batch = int(re.search(r"batch_size = (\d+)", s).group(1))
steps = math.ceil(rows / batch) * 3   # 3 epochs, the v3 recipe
s = re.sub(r"max_steps = \d+", f"max_steps = {steps}", s, count=1)
open(cfg, "w").write(s)
print(f"{cfg}: rows={rows} batch={batch} -> max_steps={steps}")
PY

# ---- 3. acquire 4 stable-free GPUs (serialized between lineages) -----------
say "waiting for 4 free GPUs"
exec 9>"$GPU_LOCK"
flock 9
GPUS=""
while [ -z "$GPUS" ]; do
  IDS=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
    | awk -F', ' '$2 < 2000 && $1 != 7 {print $1}' | head -4 | paste -sd,)
  if [ "$(echo "$IDS" | tr ',' '\n' | grep -c .)" -ge 4 ]; then
    sleep 120  # must stay free — don't race a job that is still loading
    AGAIN=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' '$2 < 2000 {print $1}' | paste -sd,)
    OK=1
    for id in ${IDS//,/ }; do echo ",$AGAIN," | grep -q ",$id," || OK=0; done
    [ "$OK" = "1" ] && GPUS=$IDS
  fi
  [ -z "$GPUS" ] && sleep 120
done

# ---- 4. train --------------------------------------------------------------
say "starting $LINEAGE SFT on GPUs $GPUS (config: $CFG)"
( cd "$PRIME" && \
  CUDA_VISIBLE_DEVICES=$GPUS \
  HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
  "$UV" run --no-sync sft @ "$REPO/$CFG" \
  > "$REPO/runs/sft_r3_${LINEAGE}.log" 2>&1 ) &
TRAIN_PID=$!
sleep 300   # holding the lock through warmup so the partner chain sees the GPUs as busy
flock -u 9
wait $TRAIN_PID
CODE=$?
say "$LINEAGE SFT exited $CODE (log: runs/sft_r3_${LINEAGE}.log)"
[ $CODE -eq 0 ] || exit $CODE
# sort -t_ -k2 ties on "st"/"mt" (the path has several underscores) and
# picks an arbitrary checkpoint — sort on the numeric suffix instead.
WEIGHTS=$(ls -d "$REPO"/runs/sft/qwen35_${LINEAGE}_r3/weights/step_* 2>/dev/null \
            | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "final weights: $WEIGHTS"

# vLLM needs processor configs prime-rl's SFT trainer doesn't write (Qwen3.5
# is a VL-capable model class -> vLLM insists on an image processor config
# even text-only). Without this, the eval grid's vLLM server dies on load.
SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
[ -n "$SNAP" ] && [ -n "$WEIGHTS" ] && \
  cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$WEIGHTS/" 2>/dev/null

# ---- 5. stage-3 eval: grid the fresh SFT model on GPU 4 (serialized with
# the baseline evals through the same lock). NOT GPU 7: under real
# concurrent load equflashv2's footprint grows to ~20GB, so an eval vLLM
# server sharing GPU 7 causes CUDA OOMs in the reward server itself.
if [ "$LINEAGE" = "st" ]; then TRACKS="st_id st_ood st_uncond st_app"; else TRACKS="mt_id mt_ood mt_uncond mt_app"; fi
say "queueing eval grid for $WEIGHTS (tracks: $TRACKS)"
flock "$REPO/runs/.eval_gpu_lock" env N=100 R=8 TRACKS="$TRACKS" \
  bash "$REPO/scripts/run_eval_grid.sh" "$WEIGHTS" "eval-r3-sft${LINEAGE}-800" local 4 831$([ "$LINEAGE" = "st" ] && echo 1 || echo 2) \
  >> "$LOG" 2>&1
say "$LINEAGE SFT eval grid done -> runs/eval-r3-sft${LINEAGE}-800"
