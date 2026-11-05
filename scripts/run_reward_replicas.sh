#!/usr/bin/env bash
# Bring up K equflashv2 reward replicas (+ optional co-located band-gap head)
# and print the env exports a collection / eval run needs.
#
# Why replicas: measured on the r4 MT teacher collection (1500 rollouts, one
# reward server, -c 32) — 134 of 186 concurrent-hours were spent waiting in
# evaluate_structure, i.e. 76% of the run's capacity was queueing behind ONE
# GPU. A 20-step relax is ~2 s of compute; the mean observed wait per call was
# ~146 s. RemoteMLIPEvaluator drains one shared pending queue through
# MATRL_MLIP_RELAX_URL as a COMMA-SEPARATED replica list (one flusher task per
# url x MATRL_MLIP_RELAX_INFLIGHT), so K replicas ~= Kx relax throughput with
# no client changes.
#
# Usage:
#   bash scripts/run_reward_replicas.sh --replicas 6 --gpus 0,1,2,3,4,5 --with-bandgap 6
#   set -a; . runs/reward_replicas.env; set +a       # in the consuming shell
#   bash scripts/run_reward_replicas.sh --stop
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
ENV_ROOT="${MLIP_ENV_ROOT:-$REPO/.mlip-envs}"
RUN_DIR="${MLIP_RUN_DIR:-$REPO/runs/mlip-servers}"
ENV_FILE="$REPO/runs/reward_replicas.env"
PIDFILE="$REPO/runs/.reward_replicas.pids"
BASE_PORT="${BASE_PORT:-8340}"
BAND_GAP_PORT="${BAND_GAP_PORT:-8306}"
REPLICAS=4
GPUS=""
BANDGAP_GPU=""
WAIT_S="${WAIT_S:-900}"
say(){ echo "[replicas] $(date '+%F %T') $*"; }

while [ $# -gt 0 ]; do
  case "$1" in
    --replicas)     REPLICAS="$2"; shift 2 ;;
    --gpus)         GPUS="${2//,/ }"; shift 2 ;;
    --with-bandgap) BANDGAP_GPU="$2"; shift 2 ;;
    --stop)
      [ -f "$PIDFILE" ] && { xargs -r kill < "$PIDFILE" 2>/dev/null; rm -f "$PIDFILE"; }
      # Belt and braces: anything the pidfile missed.
      pkill -f "scripts/local_mlip_server.py" 2>/dev/null
      pkill -f "scripts/band_gap_server.py" 2>/dev/null
      say "stopped"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
mkdir -p "$RUN_DIR"
[ -n "$GPUS" ] || { echo "--gpus is required" >&2; exit 1; }
read -r -a GPU_ARR <<< "$GPUS"
[ "${#GPU_ARR[@]}" -ge "$REPLICAS" ] || {
  echo "need $REPLICAS GPUs, got ${#GPU_ARR[@]}" >&2; exit 1; }

export HF_HOME="${HF_HOME:-/share/edc/home/aamayuelasfernandez/HUGGINGFACE}"
export SSL_CERT_FILE="${SSL_CERT_FILE:-/etc/pki/tls/certs/ca-bundle.crt}"
# APPEND, never truncate: a second invocation that adds replicas to an
# already-serving set must not forget the first set, or --stop leaves the
# older replicas squatting their GPUs (bit the r9 chain, 2026-08-30).
touch "$PIDFILE"

# Band-gap head FIRST when co-located: it loads in ~8 s, so it is resident
# before the equflashv2 sharing that GPU runs its capacity probe (~2 min in),
# and the probe therefore sizes the batcher around the head's ~1 GB.
if [ -n "$BANDGAP_GPU" ]; then
  if curl -sf --max-time 5 "http://127.0.0.1:$BAND_GAP_PORT/health" >/dev/null 2>&1; then
    say "band-gap already serving on :$BAND_GAP_PORT"
  else
    # Restart wrapper (round 11): the server exits 3 when it detects a poisoned
    # CUDA context (scripts/band_gap_server.py); any other exit code ends the
    # loop. --stop's pkill of band_gap_server.py therefore also ends the wrapper.
    CUDA_VISIBLE_DEVICES="$BANDGAP_GPU" nohup bash -c '
      while :; do
        "$0" scripts/band_gap_server.py --port "$1" --device cuda
        rc=$?; [ "$rc" -eq 3 ] || exit "$rc"
        echo "[band-gap wrapper] $(date "+%F %T") server exited 3 (poisoned CUDA context) — restarting in 5 s"
        sleep 5
      done' "$ENV_ROOT/mattersim/bin/python" "$BAND_GAP_PORT" \
      > "$RUN_DIR/bandgap.log" 2>&1 &
    echo $! >> "$PIDFILE"
    say "band-gap -> GPU $BANDGAP_GPU, port $BAND_GAP_PORT (restart-on-poison wrapper)"
  fi
  # A scaler measured on an empty GPU overcommits once the head is resident.
  for i in $(seq 0 $((REPLICAS-1))); do
    [ "${GPU_ARR[$i]}" = "$BANDGAP_GPU" ] && unset MATRL_EQUFLASHV2_MAX_MEMORY_SCALER
  done
fi

for i in $(seq 0 $((REPLICAS-1))); do
  port=$((BASE_PORT+i)); gpu="${GPU_ARR[$i]}"
  if curl -sf --max-time 5 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    say "replica $i already serving on :$port"; continue
  fi
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$ENV_ROOT/equflashv2/bin/python" \
    scripts/local_mlip_server.py --backend equflashv2 --port "$port" \
    > "$RUN_DIR/replica-$i.log" 2>&1 &
  echo $! >> "$PIDFILE"
  say "replica $i -> GPU $gpu, port $port"
done

say "waiting for /health"
for i in $(seq 0 $((REPLICAS-1))); do
  port=$((BASE_PORT+i)); deadline=$((SECONDS+WAIT_S))
  until curl -sf --max-time 10 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    [ "$SECONDS" -lt "$deadline" ] || { say "FATAL replica $i not healthy (see $RUN_DIR/replica-$i.log)"; exit 1; }
    sleep 5
  done
  say "  replica $i ready"
done
if [ -n "$BANDGAP_GPU" ]; then
  # DEADLINE, like the replica loop above. Without one this waited forever:
  # on 2026-09-03 the band-gap venv's interpreter was a symlink into /local,
  # which had been evicted, so the server died instantly with "No such file or
  # directory" and the RL launcher sat here for 31 minutes reporting nothing.
  # A hang that looks identical to a slow load is the worst failure shape.
  deadline=$((SECONDS+WAIT_S))
  until curl -sf --max-time 10 "http://127.0.0.1:$BAND_GAP_PORT/health" >/dev/null 2>&1; do
    if [ "$SECONDS" -ge "$deadline" ]; then
      say "FATAL band-gap not healthy after ${WAIT_S}s — see $RUN_DIR/bandgap.log"
      tail -5 "$RUN_DIR/bandgap.log" 2>/dev/null | sed 's/^/    /'
      exit 1
    fi
    sleep 5
  done
  say "  band-gap ready"
fi

RELAX_URLS=""
for i in $(seq 0 $((REPLICAS-1))); do
  RELAX_URLS="$RELAX_URLS,http://127.0.0.1:$((BASE_PORT+i))/relax"
done
RELAX_URLS="${RELAX_URLS#,}"
{
  echo "# generated by scripts/run_reward_replicas.sh $(date '+%F %T')"
  echo "MATRL_MLIP_SCORE_URL=http://127.0.0.1:$BASE_PORT/score"
  echo "MATRL_MLIP_RELAX_URL=$RELAX_URLS"
  echo "MATRL_MLIP_EXPECT_BACKEND=equflashv2"
  [ -n "$BANDGAP_GPU" ] && echo "MATRL_BAND_GAP_URL=http://127.0.0.1:$BAND_GAP_PORT/band_gap"
} > "$ENV_FILE"

say "REPLICAS_READY ($REPLICAS relax replicas) -> $ENV_FILE"
cat "$ENV_FILE"
