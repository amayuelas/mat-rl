#!/usr/bin/env bash
# Run the MT eval tracks as PARALLEL single-track grids, each with its own
# vLLM server and its own equflashv2 reward replica.
#
# Why not tensor-parallel: measured 2026-08-03, MT settles at ~70% vLLM
# utilisation once evaluations start, while /relax serves ONE structure at a
# time at p50 14.2s (relax_max_batch=1 — batched relax hits a device-side
# assert on heterogeneous cells). At even 3 evaluations per rollout that is
# ~9.5h of serial reward queueing per track. Generation is not the binding
# constraint; the reward server is, and it does not parallelise within a
# process. So scale by running tracks side by side on separate replicas
# rather than by adding ranks to one vLLM.
#
# NOTE the reward server's GPU utilisation reads ~11% while it is the
# bottleneck. Serial batch-1 relax blocks callers while leaving the GPU idle,
# so utilisation is a misleading health metric here — use p50_s and the
# request count instead.
#
#   vLLM GPU / port      reward GPU / port     track
#   1 / 8314             2 / 8310              mt_id
#   3 / 8315             4 / 8311              mt_ood
#   0 / 8316             7 / 8300              mt_uncond  (after ST frees them)
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
LOG=$REPO/runs/base_full_eval.log
cd "$REPO"
say() { echo "[mt-parallel] $(date '+%F %T') $*" | tee -a "$LOG"; }

MODEL=Qwen/Qwen3.5-4B
OUT=eval-base-full-800
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=55164.5   # skip the ~5min probe

start_reward() {  # <gpu> <port> <tag>
  local gpu="$1" port="$2" tag="$3"
  curl -sf --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && {
    say "reward :$port already up"; return 0; }
  say "starting equflashv2 replica GPU $gpu :$port"
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$REPO/.mlip-envs/equflashv2/bin/python" \
    "$REPO/scripts/local_mlip_server.py" --backend equflashv2 \
    --port "$port" --host 127.0.0.1 --device cuda \
    > "$REPO/runs/mlip-servers/equflashv2-$tag.log" 2>&1 &
  echo $! > "$REPO/runs/mlip-servers/equflashv2-$tag.pid"
  local deadline=$((SECONDS + 900))
  until curl -sf --max-time 10 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    kill -0 "$(cat "$REPO/runs/mlip-servers/equflashv2-$tag.pid")" 2>/dev/null || {
      say "FATAL reward :$port died"; return 1; }
    [ "$SECONDS" -lt "$deadline" ] || { say "FATAL reward :$port timeout"; return 1; }
    sleep 10
  done
  say "reward :$port ready"
}

run_track() {  # <track> <vllm-gpu> <vllm-port> <reward-port>
  local track="$1" gpu="$2" vport="$3" rport="$4"
  say "$track starting (vLLM GPU $gpu :$vport, reward :$rport)"
  env N=100 R=8 GPU_MEM_UTIL=0.85 MATRL_MLIP_PORT="$rport" TRACKS="$track" \
    bash scripts/run_eval_grid.sh "$MODEL" "$OUT" local "$gpu" "$vport" >> "$LOG" 2>&1
  say "$track grid exited $?"
}

start_reward 4 8311 ood || exit 1

run_track mt_id   1 8314 8310 & P1=$!
run_track mt_ood  3 8315 8311 & P2=$!

# mt_uncond waits for the ST grid to release GPU 0 (vLLM) and GPU 7 (reward).
( while pgrep -f 'run_eval_grid.sh Qwen/Qwen3.5-4B eval-base-full-800 local 0 8313' >/dev/null; do sleep 60; done
  say "ST grid released GPUs 0/7 — starting mt_uncond"
  run_track mt_uncond 0 8316 8300 ) & P3=$!

wait $P1; wait $P2; wait $P3
say "MT_PARALLEL_DONE"
