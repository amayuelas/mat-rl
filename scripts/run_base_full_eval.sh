#!/usr/bin/env bash
# Full base-model (Qwen3.5-4B) eval: all 8 tracks at n=100 r=8.
#
#   nohup bash scripts/run_base_full_eval.sh &   # log: runs/base_full_eval.log
#
# Layout rationale:
#   ST and MT run as TWO PARALLEL grids, each with its own vLLM server AND its
#   own equflashv2 reward replica. This deviates from run_baseline_evals_r3.sh
#   (which flocks them into sequence) for two reasons:
#
#   1. Throughput. relax_score is serial — one request in flight, ~6.5s per
#      structure (matrl/evaluators/remote_mlip.py: _relax_max_batch=1). MT
#      spends up to 8 evaluations x 800 rollouts = 6400 relaxes per track, so
#      a single shared reward server makes MT ~46h of pure queueing.
#   2. Isolation. The run_baseline_evals_r3.sh header documents MT rollouts
#      saturating one equflashv2 process until /health stalls 10s+ and
#      crash-loops the eval worker. Separate replicas remove the contention
#      rather than scheduling around it.
#
# GPU map: 0=vLLM(ST) 1=vLLM(MT) 2=equflashv2(MT reward) 5=orb-mpa 6=eqv3
#          7=equflashv2(ST reward, already up). GPU 7 is reward-only — vLLM
#          co-located there OOMs the reward server (see r3 header note); its
#          real footprint is ~38GB after the capacity probe, not 0.6GB idle.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
LOG=$REPO/runs/base_full_eval.log
cd "$REPO"
say() { echo "[base-full-eval] $(date '+%F %T') $*" | tee -a "$LOG"; }

MODEL=Qwen/Qwen3.5-4B
OUT=eval-base-full-800
MT_REWARD_PORT=8310

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
# Reuse the scaler measured by the GPU-7 server's probe — saves ~5min of
# startup and makes the two replicas' batching behaviour identical.
export MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=55164.5

# --- second equflashv2 replica for the MT grid -----------------------------
if ! curl -sf --max-time 5 "http://127.0.0.1:$MT_REWARD_PORT/health" >/dev/null 2>&1; then
  say "starting equflashv2 replica on GPU 2 :$MT_REWARD_PORT"
  CUDA_VISIBLE_DEVICES=2 nohup "$REPO/.mlip-envs/equflashv2/bin/python" \
    "$REPO/scripts/local_mlip_server.py" --backend equflashv2 \
    --port "$MT_REWARD_PORT" --host 127.0.0.1 --device cuda \
    > "$REPO/runs/mlip-servers/equflashv2-mt.log" 2>&1 &
  echo $! > "$REPO/runs/mlip-servers/equflashv2-mt.pid"
  deadline=$((SECONDS + 900))
  until curl -sf --max-time 10 "http://127.0.0.1:$MT_REWARD_PORT/health" >/dev/null 2>&1; do
    kill -0 "$(cat "$REPO/runs/mlip-servers/equflashv2-mt.pid")" 2>/dev/null || {
      say "FATAL: MT reward replica died"; tail -20 "$REPO/runs/mlip-servers/equflashv2-mt.log"; exit 1; }
    [ "$SECONDS" -lt "$deadline" ] || { say "FATAL: MT reward replica not healthy in 900s"; exit 1; }
    sleep 10
  done
fi
say "MT reward replica ready: $(curl -s -m 10 http://127.0.0.1:$MT_REWARD_PORT/health)"

# --- the two grids ---------------------------------------------------------
st_grid() {
  say "ST grid starting (vLLM GPU 0 :8313, reward :8300)"
  env N=100 R=8 GPU_MEM_UTIL=0.85 TRACKS="st_id st_ood st_uncond st_app" \
    bash scripts/run_eval_grid.sh "$MODEL" "$OUT" local 0 8313 >> "$LOG" 2>&1
  say "ST grid exited $?"
}

mt_grid() {
  say "MT grid starting (vLLM GPU 1 :8314, reward :$MT_REWARD_PORT)"
  env N=100 R=8 GPU_MEM_UTIL=0.85 MATRL_MLIP_PORT="$MT_REWARD_PORT" \
    TRACKS="mt_id mt_ood mt_uncond mt_app" \
    bash scripts/run_eval_grid.sh "$MODEL" "$OUT" local 1 8314 >> "$LOG" 2>&1
  say "MT grid exited $?"
}

st_grid & ST=$!
mt_grid & MT=$!
wait $ST; wait $MT
say "BASE_FULL_EVAL_DONE -> runs/$OUT"

# Track-level success is NOT implied by exit 0: run_eval_grid.sh masks
# per-track failures behind `cmd && echo DONE` (the && shields set -e), so a
# grid where every track died still exits 0. Count the DONE markers instead.
say "DONE markers: $(grep -c '^DONE ' "$LOG") / 8"
