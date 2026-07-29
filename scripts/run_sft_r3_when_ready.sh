#!/usr/bin/env bash
# Round-3 pipeline stage 2: wait for data collection, evaluate the collected
# data, size the SFT runs, then train both lineages when GPUs free up.
#
#   bash scripts/run_sft_r3_when_ready.sh          # normally via nohup
#
# Chain (all logged to runs/sft_r3_chain.log):
#   1. Wait for COLLECTION_EXIT=0 in runs/collect_r3.log (abort on nonzero).
#   2. Data evaluation: row counts + acceptance rates vs v3, mode mix,
#      trace-length estimate. Aborts if counts fall below sanity floors
#      (ST >= 600, MT >= 150) so a broken filter never trains a model.
#   3. max_steps := ceil(rows / batch) * 3 epochs, patched into the r3 SFT
#      configs (same 3-epoch recipe as v3).
#   4. Wait for 4 GPUs with <2GB used (stable for 2 min), then run ST SFT,
#      then MT SFT, sequentially, via the prime-rl worktree.
set -uo pipefail

REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/sft_r3_chain.log
cd "$REPO"
say() { echo "[sft-chain] $(date '+%F %T') $*" >> "$LOG"; }

say "waiting for data collection (runs/collect_r3.log)"
while ! grep -q "^COLLECTION_EXIT=" runs/collect_r3.log 2>/dev/null; do sleep 60; done
CODE=$(grep -m1 "^COLLECTION_EXIT=" runs/collect_r3.log | cut -d= -f2)
if [ "$CODE" != "0" ]; then
  say "ABORT: collection exited $CODE — see runs/collect_r3.log"
  exit 1
fi
say "collection done"

say "evaluating collected data"
.venv/bin/python - >> "$LOG" 2>&1 <<'PY'
import json, statistics, sys

def report(path, n_input, v3_rows, floor):
    rows = [json.loads(l) for l in open(path)]
    n = len(rows)
    modes = {}
    lengths = []
    for r in rows:
        meta = r.get("metadata") or {}
        info = meta.get("info") or {}
        if isinstance(info, str):
            try: info = json.loads(info)
            except Exception: info = {}
        modes[info.get("target_type", "?")] = modes.get(info.get("target_type", "?"), 0) + 1
        lengths.append(sum(len(str(m.get("content") or "")) for m in r.get("messages", [])) // 4)
    ls = sorted(lengths)
    print(f"--- {path}")
    print(f"  rows: {n} / {n_input} input ({100*n/n_input:.1f}% accepted; v3 kept {v3_rows})")
    print(f"  mode mix: {modes}")
    if ls:
        print(f"  est tokens: p50={ls[len(ls)//2]} p90={ls[int(0.9*(len(ls)-1))]} max={ls[-1]}")
    if n < floor:
        print(f"  ABORT: below sanity floor {floor}")
        sys.exit(2)
    return n

st = report("data/sft/st_filtered_r3.jsonl", 3000, 1875, 600)
mt = report("data/sft/mt_traces_r3.jsonl", 1000, 477, 150)
json.dump({"st": st, "mt": mt}, open("data/sft/r3_row_counts.json", "w"))
PY
[ $? -eq 0 ] || { say "ABORT: data evaluation failed sanity checks"; exit 2; }

say "sizing SFT runs (3 epochs, like v3)"
.venv/bin/python - >> "$LOG" 2>&1 <<'PY'
import json, math, re

counts = json.load(open("data/sft/r3_row_counts.json"))
for lineage, cfg in (("st", "configs/sft/qwen35_st_r3_cold_start.toml"),
                     ("mt", "configs/sft/qwen35_mt_r3_cold_start.toml")):
    s = open(cfg).read()
    batch = int(re.search(r"batch_size = (\d+)", s).group(1))
    steps = math.ceil(counts[lineage] / batch) * 3
    s = re.sub(r"max_steps = \d+", f"max_steps = {steps}", s, count=1)
    open(cfg, "w").write(s)
    print(f"{cfg}: rows={counts[lineage]} batch={batch} -> max_steps={steps}")
PY

wait_gpus() {  # wait_gpus <n> -> echoes comma-joined ids of n free GPUs
  local n=$1 ids
  while true; do
    ids=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
      | awk -F', ' '$2 < 2000 {print $1}' | head -n "$n" | paste -sd,)
    if [ "$(echo "$ids" | tr ',' '\n' | grep -c .)" -ge "$n" ]; then
      sleep 120  # must stay free — don't race a job that is still loading
      local again
      again=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
        | awk -F', ' '$2 < 2000 {print $1}' | paste -sd,)
      local ok=1 id
      for id in ${ids//,/ }; do echo ",$again," | grep -q ",$id," || ok=0; done
      [ "$ok" = "1" ] && { echo "$ids"; return; }
    fi
    sleep 120
  done
}

run_sft() {  # run_sft <lineage> <config>
  local lineage=$1 cfg=$2 gpus
  say "waiting for 4 free GPUs for $lineage SFT"
  gpus=$(wait_gpus 4)
  say "starting $lineage SFT on GPUs $gpus"
  ( cd "$PRIME" && \
    CUDA_VISIBLE_DEVICES=$gpus \
    HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    "$UV" run --no-sync sft @ "$REPO/$cfg" \
    > "$REPO/runs/sft_r3_${lineage}.log" 2>&1 )
  local code=$?
  say "$lineage SFT exited $code (log: runs/sft_r3_${lineage}.log)"
  return $code
}

run_sft st configs/sft/qwen35_st_r3_cold_start.toml || exit 3
run_sft mt configs/sft/qwen35_mt_r3_cold_start.toml || exit 4

say "SFT chain complete:"
ls -d "$REPO"/runs/sft/qwen35_st_r3/weights/step_* "$REPO"/runs/sft/qwen35_mt_r3/weights/step_* >> "$LOG" 2>&1
say "next: RL matched pair (configs/rl/qwen35_{st,mt}_honest_r3.toml, source scripts/r3_reward_env.sh)"
