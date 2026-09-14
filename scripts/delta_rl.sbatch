#!/usr/bin/env bash
# RL training on NCSA Delta — one full GPU node, any of the GPU partitions.
#
# Usage (from the repo root):
#   sbatch scripts/delta_rl.sbatch qwen35_st_r4
#   sbatch --time=20:00:00 scripts/delta_rl.sbatch qwen35_mt_r4
#   sbatch --time=03:00:00 -J matrl-smoke scripts/delta_rl.sbatch \
#          qwen35_st_r4_smoke qwen35_mt_r4_smoke
#
# Each argument names a config in configs/rl/delta/ (without the .toml).
# Several are run SEQUENTIALLY inside one allocation, sharing one warm
# equflashv2 pool — that is the cheap way to smoke both lineages, since the
# pool costs ~6 min of model loading to stand up. For production, submit ONE
# lineage per job so the two run CONCURRENTLY on two nodes.
#
# PARTITION. Defaults to gpuH200x8 (8x H200 141 GB, 2 TB host RAM) — the only
# Delta node that holds a 27B full fine-tune + its vLLM replicas (the A100s are
# 40 GB). Override at submit time:
#   sbatch --partition=gpuA100x4-preempt ...          # 0.5 SU/GPU-h, preemptible
#   sbatch --partition=gpuA40x4 ...                   # 0.5 SU/GPU-h, 48 GB cards
#   sbatch --partition=gpuA100x8 --gpus-per-node=8 --cpus-per-task=96 ...
#   sbatch --partition=gpuH200x8 --gpus-per-node=8 --cpus-per-task=96 ...
# The GPU split adapts to whatever the node actually has (see below), so no
# config edit is needed to move between partitions.
#
# Scheduling reality (checked 2026-08-07): the 8-GPU partitions are packed with
# single-GPU jobs, so a whole-node request there waits days — gpuA100x8 was
# quoting Aug 11 and gpuH200x8 Aug 12, while a 4-GPU node was available the
# same day. Re-check with `sbatch --test-only` before choosing.
#
# COST. Billing is per reserved GPU-hour, at the partition's TRESBillingWeights
# GRES/gpu weight / 1000: H200 3.0, A100x8 1.5, A100x4 1.0, A40x4 and
# A100x4-preempt 0.5. The preflight below computes the job's worst case and
# refuses to start if it overdraws the balance. Do NOT use the -interactive
# partitions for real work: they bill at 2x.

#SBATCH --job-name=matrl-rl
#SBATCH --account=bhoc-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=96
#SBATCH --mem=0
#SBATCH --gpus-per-node=8
#SBATCH --time=20:00:00
#SBATCH --output=runs/slurm-rl-%j.log

set -euo pipefail

[ $# -ge 1 ] || { echo "usage: sbatch $0 <config-name> [config-name ...]" >&2; exit 1; }

REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PRIME="${PRIME_RL_ROOT:-$(dirname "$REPO")/prime-rl-upgrade}"
JOB="${SLURM_JOB_ID:-manual}"
JOB_NUM="${SLURM_JOB_ID:-$$}"   # numeric, for the per-job port block below
cd "$REPO"

# Resolve every config up front: a typo should fail in seconds, not after the
# 6-minute reward-pool warmup.
CONFIGS=()
for name in "$@"; do
  path="$REPO/configs/rl/delta/${name%.toml}.toml"
  [ -f "$path" ] || { echo "no such config: $path" >&2; exit 1; }
  CONFIGS+=("$path")
done

# ------------------------------------------------------------- SU guard ----
# The allocation, not the queue, is the scarce resource here: a full H200 node
# is 24 SU/hour against a balance measured in hundreds. Refuse to start a job
# whose worst case (running to its own wall clock) overdraws the account.
# Override with MATRL_DELTA_ALLOW_OVERDRAFT=1 when you deliberately intend to
# be cut off mid-run — checkpoints every 20 steps make that survivable.
NGPU="${SLURM_GPUS_ON_NODE:-$(nvidia-smi --list-gpus 2>/dev/null | wc -l)}"

if [ "${MATRL_DELTA_ALLOW_OVERDRAFT:-0}" != "1" ] && command -v accounts >/dev/null 2>&1; then
  balance="$(accounts 2>/dev/null | awk '$1 == "bhoc-delta-gpu" { print $2 }')"
  tlimit="$(squeue -h -j "${SLURM_JOB_ID:-0}" -o '%l' 2>/dev/null | tr -d ' ')"
  # %l is [DD-]HH:MM:SS
  hours="$(awk -F'[-:]' '{ if (NF==4) print $1*24 + $2 + $3/60; else if (NF==3) print $1 + $2/60 }' <<<"$tlimit")"
  # SU/GPU-hour is the partition's own billing weight, so this stays correct
  # when the job is resubmitted to a different (cheaper) partition.
  su_per_gpu_h="$(scontrol show partition "${SLURM_JOB_PARTITION:-}" 2>/dev/null \
    | tr ' ' '\n' | sed -n 's/.*TRESBillingWeights=.*GRES\/gpu=\([0-9.]*\).*/\1/p' \
    | head -1 | awk '{ print $1 / 1000 }')"
  if [ -n "$balance" ] && [ -n "$hours" ] && [ -n "$su_per_gpu_h" ]; then
    cost="$(awk -v h="$hours" -v g="$NGPU" -v w="$su_per_gpu_h" 'BEGIN { printf "%.0f", h * g * w }')"
    echo "== SU preflight: balance ${balance}, this job's ceiling ${cost} SU" \
         "(${hours} h x ${NGPU} GPU x ${su_per_gpu_h} SU/GPU-h on ${SLURM_JOB_PARTITION})"
    if awk -v c="$cost" -v b="$balance" 'BEGIN { exit !(c > b) }'; then
      echo "REFUSING TO START: ${cost} SU exceeds the ${balance} SU balance." >&2
      echo "Resubmit with a shorter --time, or set MATRL_DELTA_ALLOW_OVERDRAFT=1." >&2
      exit 1
    fi
  fi
fi

# ---------------------------------------------------------------- storage --
# Run output goes to /work/nvme (500 GB allocation quota, empty, and NVMe —
# prime-rl rewrites the whole weight broadcast every step). /projects/bhoc is
# only 500 GB total and already holds the repo, HF cache and MLIP venvs, so a
# few hundred GB of checkpoints there would blow the project quota.
export HF_HOME="${HF_HOME:-$REPO/.cluster-cache/delta/huggingface}"
RUNTIME_HOME="$REPO/.cluster-cache/delta/runtime-home"
mkdir -p "$RUNTIME_HOME" /work/nvme/bhoc/aamayuelasfernandez/matrl/runs

# FlashInfer compiles a sampling extension during vLLM startup and resolves
# ninja through PATH.
export PATH="$PRIME/.venv/bin:$PATH"
# $HOME is redirected so no tool silently caches into /u (100 GB user quota).
export HOME="$RUNTIME_HOME"
export XDG_CACHE_HOME="$HOME/.cache"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export FLASHINFER_WORKSPACE_BASE="$XDG_CACHE_HOME/flashinfer"
mkdir -p "$VLLM_CACHE_ROOT" "$TORCHINDUCTOR_CACHE_DIR" \
  "$TRITON_CACHE_DIR" "$FLASHINFER_WORKSPACE_BASE"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# NCCL timeouts raised so a slow trainer step degrades into slowness, not a dead
# run: the 9B arm lost a run to vLLM's idle data-parallel replicas tripping a
# collective timeout while the trainer caught up (configs/rl/qwen35_9b_mt_prop.toml).
export NCCL_TIMEOUT=3600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
export TORCH_NCCL_TRACE_BUFFER_SIZE=0
# The r8+ cold starts reason in the native <think> channel; the env's per-turn
# XML nudge would demand a format the model was trained NOT to emit.
export MATRL_XML_REASONING=0

# MP_API_KEY: matrl auto-loads .env on import, but the MLIP pool processes
# import mlip_service_core, not matrl, and the launch-time hull build needs it.
set -a; [ -f "$REPO/.env" ] && . "$REPO/.env"; set +a
: "${MP_API_KEY:?set MP_API_KEY in $REPO/.env}"

# ------------------------------------------------------- environment gate --
# Each failed at least once on Delta; check in seconds, not after the queue.
"$PRIME/.venv/bin/python" -c "import atomistics" 2>/dev/null \
  || { echo "FATAL: atomistics missing in $PRIME/.venv — the bulk-modulus reward would be dead (docs/reward-components.md)" >&2; exit 1; }
[ -x "$PRIME/.venv/bin/vllm-router" ] \
  || { echo "FATAL: vllm-router missing in $PRIME/.venv (prime-rl fronts vLLM with it; wheel URL in prime-rl's pyproject)" >&2; exit 1; }
grep -q "moved here before it reaches PyNcclCommunicator" "$PRIME/src/prime_rl/trainer/rl/broadcast/nccl.py" \
  || { echo "FATAL: patches/prime-rl/0005 (NCCL broadcast + fsdp_cpu_offload) is not applied — every weight sync would assert on a CPU tensor" >&2; exit 1; }

# ------------------------------------------------------------- GPU split --
# prime-rl takes the FIRST GPUs (inference first, then trainer — see
# prime_rl/entrypoints/rl.py); the equflashv2 reward pool takes the tail.
#
# Why the pool gets whole cards: a reward relax is served ONE structure at a
# time (client relax_max_batch=1 — batched relax hits a sticky CUDA
# device-side assert on heterogeneous cells, see the comment in
# matrl/evaluators/remote_mlip.py), and one such relax leaves the GPU ~84%
# idle. Reward throughput therefore scales with PROCESSES, not cards: an ST
# step is 64x8 = 512 relaxes, which at the ~6 s/structure measured on an H200
# is ~51 min/step against one server and ~4 min/step against twelve. That is
# also why one pool card is enough on a 4-GPU node — it is the replica count,
# not the card count, that moves the number.
#
# 2 trainer GPUs is the floor for a 4B model: full fine-tune state (bf16
# params + fp32 master + Adam moments) is ~56 GB, which only just fits one
# 80 GB A100 before activations, and does not fit a 48 GB A40 at all.
case "${MATRL_DELTA_SPLIT:-auto}" in
  auto)
    case "$NGPU" in
      # 27B (2026-09-07): 2 vLLM replicas (55 GB weights each), 5 trainer ranks
      # (dp=5, full CPU offload -> the card only holds activations), 1 pool card
      # with 6 equflashv2 replicas. The band-gap head rides on the LAST inference
      # card (vLLM's 0.85 allocation is fixed, so it cannot starve the head the
      # way a greedy equflashv2 neighbour did — see docs/reward-components.md).
      8) N_INFER=2; N_TRAIN=5; N_POOL_GPUS=1 ;;
      4) N_INFER=1; N_TRAIN=2; N_POOL_GPUS=1 ;;
      *) echo "no default GPU split for $NGPU GPUs — set MATRL_DELTA_SPLIT=infer,train,pool" >&2
         exit 1 ;;
    esac
    ;;
  *) IFS=, read -r N_INFER N_TRAIN N_POOL_GPUS <<<"$MATRL_DELTA_SPLIT" ;;
esac
[ $((N_INFER + N_TRAIN + N_POOL_GPUS)) -le "$NGPU" ] || {
  echo "split ${N_INFER}+${N_TRAIN}+${N_POOL_GPUS} exceeds the $NGPU allocated GPUs" >&2
  exit 1
}

RL_GPUS="$(seq -s, 0 $((N_INFER + N_TRAIN - 1)))"
export MATRL_DELTA_MLIP_GPUS="${MATRL_DELTA_MLIP_GPUS:-$(seq -s, $((N_INFER + N_TRAIN)) $((N_INFER + N_TRAIN + N_POOL_GPUS - 1)))}"
export MATRL_DELTA_MLIP_REPLICAS="${MATRL_DELTA_MLIP_REPLICAS:-$((N_POOL_GPUS * 6))}"

echo "== GPU split on $NGPU GPUs: ${N_INFER} inference + ${N_TRAIN} trainer (GPUs $RL_GPUS)" \
     "+ ${MATRL_DELTA_MLIP_REPLICAS} equflashv2 replicas on GPUs $MATRL_DELTA_MLIP_GPUS"

export MLIP_RUN_DIR="$REPO/runs/mlip-pool-$JOB"
POOL_DIR="$MLIP_RUN_DIR"

echo "== node $(hostname), job $JOB =="
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv

cleanup() {
  echo "== stopping reward pool =="
  [ -n "${BG_PID:-}" ] && kill "$BG_PID" 2>/dev/null || true
  [ -n "${COPIER_PID:-}" ] && kill "$COPIER_PID" 2>/dev/null || true
  bash scripts/delta_mlip.sh stop --train-only 2>/dev/null || true
}
trap cleanup EXIT

echo "== starting equflashv2 pool: $MATRL_DELTA_MLIP_REPLICAS replicas on GPUs $MATRL_DELTA_MLIP_GPUS =="
bash scripts/delta_mlip.sh start-pool

export MATRL_MLIP_SCORE_URL="$(cat "$POOL_DIR/equflashv2.score_url")"
export MATRL_MLIP_RELAX_URL="$(cat "$POOL_DIR/equflashv2.relax_urls")"
# Without EXPECT_BACKEND a missing or wrong server silently falls back to
# local CHGNet — i.e. trains the policy against a different potential than the
# one the results claim. Fail the launch instead.
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
# 600, not 3600: this is the aiohttp ClientTimeout(total=...) on every reward
# call, so it is also how long a hung request pins an env-server worker. At
# 3600 the 2026-09-09 stall (CLOSE-WAIT sockets to the replicas) froze the
# whole run for over an hour with 8 GPUs idle; a relax is ~6 s, so 600 s is
# already 100x headroom and lets the client's 8 retries actually fire.
export MATRL_MLIP_TIMEOUT_S="${MATRL_MLIP_TIMEOUT_S:-600}"
echo "score: $MATRL_MLIP_SCORE_URL"
echo "relax: $MATRL_MLIP_RELAX_URL"

# ------------------------------------------------------- band-gap head ----
# The property tasks (band_gap_frac > 0 / property_tools) grade with a served
# MatterSim band-gap head. It lives in its own venv (.mlip-envs-delta/mattersim,
# torch cu128 like prime-rl's) and sits on the last INFERENCE card: ~2 GB next
# to vLLM's fixed 0.85 allocation. Started before vLLM so vLLM's free-memory
# check sees it. Health has a deadline — a server that died at import looks
# exactly like a slow load otherwise (run_reward_replicas.sh, 2026-09-06).
BG_PORT="${MATRL_BAND_GAP_PORT:-8306}"
BG_GPU=$((N_INFER - 1))
BG_PY="$REPO/.mlip-envs-delta/mattersim/bin/python"
[ -x "$BG_PY" ] || { echo "FATAL: band-gap venv missing: $BG_PY (uv venv + pip install mattersim fastapi uvicorn; see docs/reward-components.md)" >&2; exit 1; }
[ -f "$REPO/weights/band_gap.pt" ] || { echo "FATAL: weights/band_gap.pt missing" >&2; exit 1; }
CUDA_VISIBLE_DEVICES="$BG_GPU" nohup "$BG_PY" "$REPO/scripts/band_gap_server.py" \
  --port "$BG_PORT" --device cuda > "$POOL_DIR/bandgap.log" 2>&1 &
BG_PID=$!
export MATRL_BAND_GAP_URL="http://127.0.0.1:$BG_PORT/band_gap"
for i in $(seq 1 60); do
  curl -sf --max-time 5 "http://127.0.0.1:$BG_PORT/health" >/dev/null 2>&1 && break
  kill -0 "$BG_PID" 2>/dev/null || { echo "FATAL: band-gap server died — $POOL_DIR/bandgap.log:" >&2; tail -20 "$POOL_DIR/bandgap.log" >&2; exit 1; }
  sleep 5
done
curl -sf --max-time 5 "http://127.0.0.1:$BG_PORT/health" >/dev/null || { echo "FATAL: band-gap server not healthy after 300 s" >&2; tail -20 "$POOL_DIR/bandgap.log" >&2; exit 1; }
echo "== band-gap head up on GPU $BG_GPU :$BG_PORT ($MATRL_BAND_GAP_URL)"

# --------------------------------------------- reward components MUST compute --
# /health is not evidence of function (docs/reward-components.md): this does a
# real relax, a real band-gap prediction and the elastic-fit import in the
# venv the env server uses. A degraded component stops the job here, before
# a single GPU-hour is spent training on a partial signal.
export MATRL_MLIP_PORT="$(sed -E 's#.*:([0-9]+)/score#\1#' <<<"$MATRL_MLIP_SCORE_URL")"
bash scripts/check_reward_components.sh || { echo "FATAL: reward components degraded — refusing to train" >&2; exit 1; }

# MATRL_DELTA_PREFLIGHT_ONLY=1: stop here, after the pool, the band-gap head and
# the reward-components check have all come up on a real node — the exact
# production startup path, without paying for vLLM + trainer. Interactive-
# partition smoke for the launch path itself (2026-09-11).
if [ "${MATRL_DELTA_PREFLIGHT_ONLY:-0}" = "1" ]; then
  echo "== PREFLIGHT_OK: pool + band-gap head + reward components up after ${SECONDS}s ($(date -Is))"
  bash scripts/delta_mlip.sh status --train-only || true
  exit 0
fi

# ------------------------------------------------------------------- runs --
for cfg in "${CONFIGS[@]}"; do
  name="$(basename "$cfg" .toml)"
  log="$REPO/runs/rl-$name-$JOB.log"
  echo
  echo "=============================================================="
  echo "== RL run: $name   (log: $log)"
  echo "== started $(date -Is)"
  echo "=============================================================="
  curl -sf "${MATRL_MLIP_SCORE_URL%/score}/stats" > "$REPO/runs/mlip-stats-$name-$JOB-before.json" || true

  # vLLM needs the image/video processor configs the RL trainer does not write
  # (Qwen3.5/3.8 are VL-capable classes even for text-only serving), so every
  # weight checkpoint is unservable until they are copied in. Take them from
  # the init checkpoint (the SFT launcher put them there) and copy as
  # checkpoints appear, so eval never has to.
  OUT_DIR="$(grep -m1 '^output_dir *=' "$cfg" | sed -E 's/^[^=]*= *"//; s/".*$//')"
  INIT_DIR="$(awk '/^\[model\]/{f=1} f && /^name *=/{print; exit}' "$cfg" | sed -E 's/^[^=]*= *"//; s/".*$//')"
  copy_processor_configs() {
    for W in "$OUT_DIR"/weights/step_*; do
      [ -d "$W" ] && [ ! -f "$W/preprocessor_config.json" ] && [ -f "$INIT_DIR/preprocessor_config.json" ] \
        && cp "$INIT_DIR/preprocessor_config.json" "$INIT_DIR/video_preprocessor_config.json" "$W/" 2>/dev/null
    done; :
  }
  ( while true; do copy_processor_configs; sleep 300; done ) &
  COPIER_PID=$!

  start=$SECONDS
  set +e
  # The deployment split is overridden on the CLI, not baked into the config,
  # so one config runs unchanged on a 4-GPU or an 8-GPU node. The resolved
  # values are echoed above and written to $output_dir/configs.
  # DP MUST BE EXPLICIT. prime-rl 0.7.0 computes the NCCL weight-broadcast
  # inference_world_size from inference.parallel.dp BEFORE the deployment
  # validator derives dp from num_infer_gpus, so with 2 inference GPUs and dp
  # left implicit every vLLM worker is told inference_world_size=1 and the
  # second one fails to join the NCCL group ("rank 2 of world_size 2") — the
  # weight update stalls and the orchestrator dies on /resume (production job
  # 21867294, 2026-09-08). Passing dp = num_infer_gpus (tp=1) makes both
  # validators agree. The 4-GPU smoke passed only because it had dp=1.
  # PORTS. prime-rl defaults to fixed ports (router 8000, engine 8100, DP RPC
  # 13345, ZMQ rollout transport 5555, NCCL weight broadcast 29501). On a SHARED
  # node — every interactive-partition smoke — another tenant can hold any of
  # them: smoke 21862846 died with "Address already in use (tcp://localhost:5555)"
  # in the trainer's data loader. Derive a private block from the job id. The
  # orchestrator's client URL does NOT follow inference.server.port for
  # policy-sourced runs, so it is set explicitly; admin_base_url follows backend_port.
  PBASE=$(( 20000 + (JOB_NUM % 400) * 100 ))
  echo "== ports: router $PBASE, engine $((PBASE+1)), dp-rpc $((PBASE+2)), zmq $((PBASE+10)), nccl $((PBASE+20))"
  CUDA_VISIBLE_DEVICES="$RL_GPUS" \
    "$PRIME/.venv/bin/rl" @ "$cfg" \
      --deployment.num-infer-gpus "$N_INFER" \
      --deployment.num-train-gpus "$N_TRAIN" \
      --inference.parallel.dp "$N_INFER" \
      --inference.server.port "$PBASE" \
      --inference.backend-port "$((PBASE+1))" \
      --inference.data-parallel-rpc-port "$((PBASE+2))" \
      --orchestrator.model.client.base-url "http://localhost:$PBASE/v1" \
      --rollout-transport.type zmq --rollout-transport.port "$((PBASE+10))" \
      --weight-broadcast.type nccl --weight-broadcast.port "$((PBASE+20))" 2>&1 | tee "$log"
  status="${PIPESTATUS[0]}"
  set -e
  elapsed=$((SECONDS - start))

  curl -sf "${MATRL_MLIP_SCORE_URL%/score}/stats" > "$REPO/runs/mlip-stats-$name-$JOB-after.json" || true
  kill "$COPIER_PID" 2>/dev/null; COPIER_PID=""
  copy_processor_configs
  echo "== $name finished status=$status after ${elapsed}s ($(date -Is)); weights: $(ls -d "$OUT_DIR"/weights/step_* 2>/dev/null | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"

  if [ "$status" -ne 0 ]; then
    echo "== $name FAILED — skipping the rest of the queue" >&2
    exit "$status"
  fi
done

echo
echo "== reward pool accounting (all replicas) =="
bash scripts/delta_mlip.sh status --train-only || true
echo "RL_JOB_DONE"
