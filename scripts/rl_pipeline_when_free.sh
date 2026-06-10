#!/bin/bash
# Wait for ALL 8 GPUs to be free (the root daemon squats ~16GB/GPU; project
# decision: RL must not run degraded), then run RL v4 single-turn, then
# multi-turn. Polls every 10 minutes.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Rubric scoring gets its own GPU: deployment uses 4 train + 3 infer = 7
# GPUs, leaving the last visible device free for CHGNet/MACE (cohabiting
# with a vLLM replica suffocated MACE with cusolver errors and eventually
# segfaulted an API server).
export MACE_DEVICE=cuda:7
export CHGNET_DEVICE=cuda:7

gpus_busy() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk '$1 > 1024 {n++} END {print n+0}'
}

echo "$(date '+%F %T') waiting for all 8 GPUs to be free (<1GiB used each)..."
while true; do
  if [ "$(gpus_busy)" -eq 0 ]; then
    sleep 60  # the daemon's allocations are intermittent — confirm it's really gone
    [ "$(gpus_busy)" -eq 0 ] && break
  fi
  sleep 600
done

echo "$(date '+%F %T') GPUs free — launching single-turn RL (qwen35_st_v4)"
cd "$UPGRADE"
if ! "$UV" run --no-sync rl @ "$ROOT/configs/rl/qwen35_st_v4.toml" > /tmp/qwen35-rl-st-v4.log 2>&1; then
  echo "ST_RL_FAILED (see /tmp/qwen35-rl-st-v4.log)"; exit 1
fi
echo "$(date '+%F %T') single-turn RL done — launching multi-turn RL (qwen35_mt_v4)"
if ! "$UV" run --no-sync rl @ "$ROOT/configs/rl/qwen35_mt_v4.toml" > /tmp/qwen35-rl-mt-v4.log 2>&1; then
  echo "MT_RL_FAILED (see /tmp/qwen35-rl-mt-v4.log)"; exit 1
fi
echo "RL_PIPELINE_DONE"
