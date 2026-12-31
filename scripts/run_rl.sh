#!/usr/bin/env bash
# Reinforcement learning with prime-rl.
#
#   bash scripts/run_rl.sh configs/rl/4b_gemini31.toml [--dry-run]
#   bash scripts/run_rl.sh --stop            # stop the reward servers
#
# Written for one 8-GPU node: the config's trainer and inference GPUs come first
# (0-6) and the reward servers share the last one (REWARD_GPU, default 7).
#
# The reward terms fail softly: a broken one logs a warning per episode and
# contributes nothing, and the run still looks healthy. The launcher therefore
# runs a real computation through every term before training starts.
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
RL_GPUS="${RL_GPUS:-0,1,2,3,4,5,6}"
REWARD_GPU="${REWARD_GPU:-7}"

stop_servers(){
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true
  bash scripts/run_mlip_servers.sh --stop >/dev/null 2>&1 || true
}
if [ "${1:-}" = "--stop" ]; then stop_servers; say "stopped"; exit 0; fi

CFG="$(realpath "${1:?usage: run_rl.sh <config> [--dry-run]}")"
NAME="$(basename "$CFG" .toml)"
OUT="$(abspath "$(toml "$CFG" output_dir)")"
INIT="$(abspath "$(sed -n '/^\[model\]/,/^\[/p' "$CFG" | grep -m1 '^name' | cut -d'"' -f2)")"
RESOLVED="$REPO/runs/${NAME}_rl.resolved.toml"
[ -x "$PRIME_RL_ROOT/.venv/bin/rl" ] || fail "no prime-rl at $PRIME_RL_ROOT (set PRIME_RL_ROOT)"
resolve_config "$CFG" "$RESOLVED"

if [ "${2:-}" = "--dry-run" ]; then
  cd "$PRIME_RL_ROOT" && exec .venv/bin/rl @ "$RESOLVED" --dry-run
fi

# ---- preflight --------------------------------------------------------------
[ -n "${MP_API_KEY:-}" ] || fail "MP_API_KEY is not set (see .env.example)"
[ -f "$INIT/config.json" ] || fail "missing initial checkpoint $INIT"
[ -f "$INIT/preprocessor_config.json" ] || fail "$INIT lacks the vLLM processor configs"
[ -d "$OUT/weights" ] && fail "$OUT already has weights; move it first"
for t in mp20_{train,val}_{bandgap,bulk}; do
  [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet"
done

# ---- reward settings per config ---------------------------------------------
export MATRL_XML_REASONING=0          # the SFT models reason in the native thinking channel
export MATRL_REFDB_CACHE_SIZE="${MATRL_REFDB_CACHE_SIZE:-32}"
case "$NAME" in
  *argon*)
    export MATRL_SUN_TIER=1
    export MATRL_MLIP2_SCORE_URL=http://127.0.0.1:8301/score MATRL_MLIP2_EXPECT_BACKEND=orb-mpa ;;
esac
case "$NAME" in
  *plain*) export MATRL_REP_MEMORY=0 MATRL_DUP_FEEDBACK=0 MATRL_GROUP_DEDUP=0 ;;
esac

# ---- reward servers ---------------------------------------------------------
stop_servers
trap stop_servers EXIT
# Orb-v3 first: EquFlashV2 sizes its batches from the memory left when it starts.
if [ -n "${MATRL_MLIP2_SCORE_URL:-}" ]; then
  bash scripts/run_mlip_servers.sh --backends orb-mpa --gpus "$REWARD_GPU"
fi
BASE_PORT=8300 bash scripts/run_reward_replicas.sh --replicas 1 --gpus "$REWARD_GPU" --with-bandgap "$REWARD_GPU"
set -a; . runs/reward_replicas.env; set +a
export MATRL_MLIP_PORT=8300
bash scripts/check_reward_components.sh || fail "a reward term does not compute"

# ---- train ------------------------------------------------------------------
export CUDA_VISIBLE_DEVICES="$RL_GPUS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_TIMEOUT=3600 TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600 TORCH_NCCL_TRACE_BUFFER_SIZE=0
say "training from $INIT -> $OUT"
(cd "$PRIME_RL_ROOT" && .venv/bin/rl @ "$RESOLVED")
copy_processor_configs "$([[ $NAME == 9b* ]] && echo Qwen/Qwen3.5-9B || echo Qwen/Qwen3.5-4B)" "$OUT/weights"
say "done: $(ls -d "$OUT"/weights/step_* | sort -V | tail -1)"
