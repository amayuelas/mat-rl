#!/usr/bin/env bash
# Continue the 9B RL run from a preserved weights dir, weights-only.
#
#   bash scripts/continue_rl_9b.sh <weights-dir> <remaining-steps>
#   bash scripts/continue_rl_9b.sh runs/rl/_9b_stage8_step70/step_70 40   # from overall 160 to 200
#
# Why weights-only: DCP resume is impossible for this VL-class model (the
# checkpoint has no optimizer state for the vision tower, so dcp_load fails on
# the missing key). Every continuation so far has been weights-only; Adam
# momentum is cheap to rebuild.
#
# Why a script and not inline commands: the tool that runs my commands wraps
# each one in a shell whose cmdline contains the full command text, so any
# `pkill -f`/`pgrep -f` pattern typed inline matches that wrapper and kills it
# (exit 144). Run this as `bash scripts/continue_rl_9b.sh ...` and nothing in
# the wrapper's cmdline matches the patterns below.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
CFG=$REPO/configs/rl/qwen35_9b_mt_prop.toml
cd "$REPO"
W="${1:?weights dir}"; N="${2:?remaining steps}"
W=$(readlink -f "$W")
[ -f "$W/config.json" ] && ls "$W"/*.safetensors >/dev/null 2>&1 || { echo "FATAL $W is not an HF weights dir"; exit 1; }
[ -f "$W/preprocessor_config.json" ] || { echo "FATAL $W lacks vLLM processor configs"; exit 1; }
case "$W" in "$REPO"/runs/rl/qwen35_9b_mt_prop/*) echo "FATAL $W is inside the live run dir — copy it out first (it gets moved aside)"; exit 1;; esac
say(){ echo "[continue] $(date '+%F %T') $*"; }

# 1. stop everything of ours, cleanly then hard
say "stopping launchers ($(pgrep -f 'run_rl_9b_prop.sh' | wc -l)), trainer/orchestrator/vllm, reward servers"
for p in $(pgrep -f 'run_rl_9b_prop.sh'); do kill "$p" 2>/dev/null; done; sleep 2
bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1
for pat in 'PRIME-RL::' 'Verifiers::' 'prime_rl.trainer.rl' 'prime_rl.orchestrator' 'VLLM::' 'EngineCore' 'torchrun' 'local_mlip_server' 'band_gap_server' 'run_rl_9b_prop.sh'; do
  for p in $(pgrep -f "$pat"); do kill -9 "$p" 2>/dev/null; done
done
# CUDA context teardown for 4 ranks x ~19 GB takes tens of seconds after
# SIGKILL; a single 6 s check saw 'busy' GPUs that were merely draining.
t_drain=$(date +%s); busy=1
while [ "$busy" -gt 0 ] && [ $(( $(date +%s)-t_drain )) -lt 120 ]; do
  sleep 5; busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 > 2000' | wc -l)
done
[ "$busy" -eq 0 ] || { say "FATAL $busy GPU(s) still busy 120 s after stop"; nvidia-smi --query-gpu=index,memory.used --format=csv,noheader; exit 1; }
say "GPUs drained in $(( $(date +%s)-t_drain )) s"

# 2. point the config at the new init and remaining steps
sed -i "s#^name = \"/share.*weights/step_[0-9]*\"#name = \"$W\"#; s#^name = \"/share.*/step_[0-9]*\"#name = \"$W\"#" "$CFG"
sed -i "s/^max_steps = [0-9]*/max_steps = $N/" "$CFG"
grep -qF "name = \"$W\"" "$CFG" || { echo "FATAL could not set model name in $CFG"; exit 1; }
say "config: init=$(basename "$(dirname "$W")")/$(basename "$W")  max_steps=$N  seq_len=$(grep -m1 '^seq_len' "$CFG" | tr -dc 0-9)"
( cd "$PRIME" && HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE "$UV" run --no-sync rl @ "$CFG" --dry-run >/dev/null 2>&1 ) || { say "FATAL --dry-run rejected the config"; exit 1; }
[ -d runs/rl/qwen35_9b_mt_prop ] && mv runs/rl/qwen35_9b_mt_prop "runs/rl/qwen35_9b_mt_prop.before-$(date +%m%d-%H%M)"

# 3. fresh memory logger, then launch ONCE and verify on the launcher's milestones
for p in $(pgrep -f 'scripts/memwatch.sh'); do kill "$p" 2>/dev/null; done
[ -f runs/memwatch.tsv ] && mv runs/memwatch.tsv "runs/memwatch.before-$(date +%m%d-%H%M).tsv"
nohup setsid bash scripts/memwatch.sh > /dev/null 2>&1 < /dev/null &
mark=$(wc -l < runs/rl_9b_prop.log 2>/dev/null || echo 0)
RL_SKIP_SMOKE=1 nohup setsid bash scripts/run_rl_9b_prop.sh > /dev/null 2>&1 < /dev/null &
say "launched; waiting for 'RL launched' (reward servers take ~5 min)"
fresh(){ tail -n +$((mark+1)) runs/rl_9b_prop.log; }
t0=$(date +%s)
until fresh | grep -qaE "RL launched|FATAL" || [ $(( $(date +%s)-t0 )) -gt 720 ]; do sleep 15; done
fresh | tail -3 | cut -c1-110
fresh | grep -qa "RL launched" || { say "FATAL launcher did not reach 'RL launched'"; exit 1; }
t1=$(date +%s)
until grep -qaE "Starting orchestrator \(rl\)|Failed to load environment|Orchestrator failed" runs/rl_9b_prop_train.log 2>/dev/null || [ $(( $(date +%s)-t1 )) -gt 300 ]; do sleep 10; done; sleep 30
fails=$(grep -ac 'Failed to load environment' runs/rl_9b_prop_train.log); [ "$fails" -eq 0 ] || { say "FATAL environment failed to load"; grep -a "Failed to load" runs/rl_9b_prop_train.log | head -2; exit 1; }
say "OK — env loaded, trainer ranks $(pgrep -f 'PRIME-RL::Train' | wc -l), env workers $(pgrep -f 'Verifiers::EnvWorker' | wc -l). Watch: tail -f runs/rl_9b_prop_train.log"
