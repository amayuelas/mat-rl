#!/usr/bin/env bash
# Launch the matrl MLIP fleet: one warm backend per GPU, one port each.
#
# Backend policy (README "MLIP backends"):
#   equflashv2  RL training reward engine   port 8300
#   orb-mpa     held-out test judge         port 8301
#   eqv3        held-out test judge         port 8302
#   esen        held-out test judge         port 8303
#
# The three judges are held out from training: none of them is the model the
# policy is rewarded by, so their agreement is evidence of real stability
# rather than of reward hacking against one potential.
#
# Usage:
#   bash scripts/run_mlip_servers.sh                    # all four, GPUs 4,5,6,7
#   bash scripts/run_mlip_servers.sh --gpus 0,1,2,3
#   bash scripts/run_mlip_servers.sh --backends equflashv2 --gpus 7
#   bash scripts/run_mlip_servers.sh --judges-only      # the 3 test judges
#   bash scripts/run_mlip_servers.sh --backends bandgap --gpus 6   # band-gap tool
#   bash scripts/run_mlip_servers.sh --backends bandgap equflashv2 --gpus 7,7
#     ^ property-run standard: co-locate the band-gap head (<1 GB, 1M-param
#       backbone) with the reward engine on ONE GPU. List bandgap FIRST: it
#       loads in ~8 s, so it is resident by the time equflashv2's startup
#       capacity probe runs ~2 min later — the probe then measures the GPU
#       WITH the head loaded and sizes equflashv2's batcher around it.
#   bash scripts/run_mlip_servers.sh --stop             # stop the fleet
#   bash scripts/run_mlip_servers.sh --status           # health + /stats
#
# REPLICAS (RL reward throughput). A reward relax is served one structure at a
# time and leaves the GPU ~84% idle (measured: gpu_utilization_frac 0.16 on an
# H200), so throughput scales with *processes*, not GPUs — several replicas
# cohabit one GPU happily at ~8 GB each. The client fans out over them: give
# MATRL_MLIP_RELAX_URL the comma-separated list and it keeps one relax in
# flight per replica.
#
#   bash scripts/run_mlip_servers.sh --train-only --gpus 5,6,7 --replicas 12
#
# Replica 0 keeps the backend's canonical port (8300 for equflashv2) so every
# existing single-server caller keeps working; replicas 1.. take 8400, 8401, …
# (clear of the judge ports). The launcher writes the ready-to-export URL list
# to $MLIP_RUN_DIR/<backend>.relax_urls and .score_url.
#
# Each backend runs in its own venv (scripts/setup_local_mlip_env.sh builds
# them; conflicting torch/fairchem pins never share a process). Servers are
# nohup'd, logs + pids under $MLIP_RUN_DIR (default: runs/mlip-servers, on
# /share per CLAUDE.md). The script waits for /health before returning, so a
# successful exit means every requested backend is loaded and serving.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_ROOT="${MLIP_ENV_ROOT:-$REPO_ROOT/.mlip-envs}"
RUN_DIR="${MLIP_RUN_DIR:-$REPO_ROOT/runs/mlip-servers}"
HOST="${MLIP_HOST:-127.0.0.1}"
WAIT_S="${MLIP_WAIT_S:-2400}"  # 2026-09-11: a slow /projects day made the torch_sim import alone take >20 min (job 21921331); 900 s turned that into a failed job

# backend:port defaults — keep in sync with sun_from_eval.DEFAULT_TEST_JUDGES.
declare -A PORTS=(
  [equflashv2]=8300
  [orb-mpa]=8301
  [eqv3]=8302
  [esen]=8303
  [orb]=8304
  [eqv2]=8305
  # Not an MLIP: the band-gap predictor (scripts/band_gap_server.py). Same
  # deal though — a model whose deps cannot live in the training env, served
  # over HTTP instead. Opt in with `--backends bandgap`.
  [bandgap]=8306
)

# Backends whose venv directory is not named after the backend.
declare -A ENV_DIRS=(
  [bandgap]=mattersim
)

BACKENDS="equflashv2 orb-mpa eqv3 esen"
GPUS=""
ACTION="start"
REPLICAS=1
# Replicas 1.. live here, clear of the canonical backend ports (8300-8305).
REPLICA_PORT_BASE="${MLIP_REPLICA_PORT_BASE:-8400}"

while [ $# -gt 0 ]; do
  case "$1" in
    --backends)   BACKENDS="${2//,/ }"; shift 2 ;;
    --gpus)       GPUS="${2//,/ }"; shift 2 ;;
    --replicas)   REPLICAS="$2"; shift 2 ;;
    --judges-only) BACKENDS="orb-mpa eqv3 esen"; shift ;;
    --train-only) BACKENDS="equflashv2"; shift ;;
    --stop)       ACTION="stop"; shift ;;
    --status)     ACTION="status"; shift ;;
    -h|--help)    sed -n '2,42p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done

[ "$REPLICAS" -ge 1 ] 2>/dev/null || {
  echo "--replicas must be a positive integer (got '$REPLICAS')" >&2; exit 1
}

mkdir -p "$RUN_DIR"

port_for() {
  local b="$1"
  [ -n "${PORTS[$b]:-}" ] || { echo "no default port for backend '$b'" >&2; exit 1; }
  echo "${PORTS[$b]}"
}

# Expand (backends x replicas) into flat tag/port arrays. Replica 0 keeps the
# canonical port so single-server callers are unaffected by --replicas.
TAG_ARR=(); TAGBACKEND_ARR=(); TAGPORT_ARR=()
replica_offset=0
for b in $BACKENDS; do
  for r in $(seq 0 $((REPLICAS - 1))); do
    if [ "$r" -eq 0 ]; then
      TAG_ARR+=("$b"); TAGPORT_ARR+=("$(port_for "$b")")
    else
      TAG_ARR+=("$b-r$r"); TAGPORT_ARR+=("$((REPLICA_PORT_BASE + replica_offset))")
      replica_offset=$((replica_offset + 1))
    fi
    TAGBACKEND_ARR+=("$b")
  done
done

if [ "$ACTION" = "stop" ]; then
  for tag in "${TAG_ARR[@]}"; do
    pidfile="$RUN_DIR/$tag.pid"
    if [ -f "$pidfile" ] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
      kill "$(cat "$pidfile")" && echo "stopped $tag (pid $(cat "$pidfile"))"
      rm -f "$pidfile"
    else
      echo "$tag: not running"
    fi
  done
  exit 0
fi

if [ "$ACTION" = "status" ]; then
  PY="${MLIP_STATUS_PYTHON:-$REPO_ROOT/.venv/bin/python}"
  printf "%-16s %-6s %7s %9s %11s %11s %9s %9s\n" \
    server up load_s requests structures p50_s/str GPU-s peak_MB
  for i in "${!TAG_ARR[@]}"; do
    tag="${TAG_ARR[$i]}"
    port="${TAGPORT_ARR[$i]}"
    stats="$(curl -sf --max-time 10 "http://$HOST:$port/stats" 2>/dev/null || true)"
    if [ -z "$stats" ]; then
      printf "%-16s %-6s %7s\n" "$tag:$port" "DOWN" "-"
      continue
    fi
    if [ -x "$PY" ]; then
      echo "$stats" | MLIP_TAG="$tag:$port" "$PY" -c '
import json, os, sys
d = json.load(sys.stdin)
eps = d.get("endpoints", {})
req = sum(e.get("requests", 0) for e in eps.values())
structs = sum(e.get("structures", 0) for e in eps.values())
relax = eps.get("relax", {}).get("per_structure_s", {})
p50 = relax.get("p50_s")
print("%-16s %-6s %7s %9d %11d %11s %9s %9s" % (
    os.environ.get("MLIP_TAG", d.get("backend", "?")), "up",
    d.get("load_s", "-"), req, structs,
    ("%.4f" % p50) if p50 is not None else "-",
    d.get("gpu_seconds_busy", "-"), d.get("gpu_mem_peak_mb", "-"),
))'
    else
      echo "$tag:$port: $stats"
    fi
  done
  echo
  echo "(p50_s/str is relaxation; full detail: curl http://$HOST:<port>/stats)"
  exit 0
fi

# Default GPU assignment: the last N GPUs, one per backend.
if [ -z "$GPUS" ]; then
  n_backends="$(echo "$BACKENDS" | wc -w)"
  n_gpus="$(nvidia-smi --list-gpus 2>/dev/null | wc -l)"
  [ "$n_gpus" -ge "$n_backends" ] || {
    echo "need $n_backends GPUs for [$BACKENDS], found $n_gpus" >&2
    echo "pass --gpus explicitly (backends may share a GPU at ~1/N throughput)" >&2
    exit 1
  }
  GPUS="$(seq $((n_gpus - n_backends)) $((n_gpus - 1)) | tr '\n' ' ')"
fi

read -r -a GPU_ARR <<< "$GPUS"
read -r -a BACKEND_ARR <<< "$BACKENDS"
# Co-location guard: a pre-measured MATRL_EQUFLASHV2_MAX_MEMORY_SCALER was
# almost certainly measured on an EMPTY GPU. If equflashv2 shares its GPU
# with bandgap, that value overcommits by the head's ~1 GB — unset it so the
# startup probe re-measures with the head resident (bandgap loads first).
eq_gpu="" bg_gpu=""
for i in "${!BACKEND_ARR[@]}"; do
  case "${BACKEND_ARR[$i]}" in
    equflashv2) eq_gpu="${GPU_ARR[$i]:-}" ;;
    bandgap)    bg_gpu="${GPU_ARR[$i]:-}" ;;
  esac
done
if [ -n "$eq_gpu" ] && [ "$eq_gpu" = "$bg_gpu" ] && [ -n "${MATRL_EQUFLASHV2_MAX_MEMORY_SCALER:-}" ]; then
  echo "WARNING: co-locating bandgap with equflashv2 on GPU $eq_gpu:" >&2
  echo "         ignoring preset MATRL_EQUFLASHV2_MAX_MEMORY_SCALER so the" >&2
  echo "         startup probe re-measures with the band-gap head resident" >&2
  unset MATRL_EQUFLASHV2_MAX_MEMORY_SCALER
fi
if [ "$REPLICAS" -eq 1 ]; then
  [ "${#GPU_ARR[@]}" -ge "${#BACKEND_ARR[@]}" ] || {
    echo "got ${#GPU_ARR[@]} GPUs for ${#BACKEND_ARR[@]} backends" >&2; exit 1
  }
fi
# Replicas share GPUs by design (a serial relax leaves the card mostly idle),
# so with --replicas the assignment is round-robin instead of one-to-one.
TAGGPU_ARR=()
for i in "${!TAG_ARR[@]}"; do
  TAGGPU_ARR+=("${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}")
done

: "${HF_HOME:=/share/edc/home/aamayuelasfernandez/HUGGINGFACE}"
export HF_HOME
# uv-managed Pythons ship without the system CA path wired up, so the
# checkpoint downloads (urllib in mlip_service_core) fail cert verification
# on this host. Prefer the venv's certifi bundle; fall back to the system one.
if [ -z "${SSL_CERT_FILE:-}" ]; then
  export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
fi

# This host is RHEL 8: system g++ is 8.5, too old to build what torch inductor
# generates. orb-mpa (torch 2.13) calls torch.compile inside /relax, so with
# the system compiler every structure that triggers a fresh compile comes back
# `CppCompileError` — and the server returns HTTP 200 with those in the errors
# dict, so it looks healthy while silently failing most structures (observed
# 2026-07-31: ok=121 / err=256 in one judging pass, while eqv3 on the same
# structures had zero errors). Point inductor at the gcc12 shim on /share.
# Bonus: with a working compiler orb-mpa relax went p50 11.2s -> 0.4s.
# MATRL_GCC12_HOME lets a cluster wrapper (scripts/delta_mlip.sh) point this at
# its own build; the /share path is the legacy cluster's default.
GCC12_SHIM="${MATRL_GCC12_HOME:-/share/edc/home/aamayuelasfernandez/gcc12-build}/shim"
if [ -x "$GCC12_SHIM/g++" ]; then
  export PATH="$GCC12_SHIM:$PATH"
  export CC="${CC:-$GCC12_SHIM/gcc}" CXX="${CXX:-$GCC12_SHIM/g++}"
else
  echo "WARNING: $GCC12_SHIM/g++ missing — inductor will fall back to the" >&2
  echo "         system g++ $(g++ -dumpversion 2>/dev/null), which fails for orb-mpa" >&2
fi
# Keep compile caches on /share (CLAUDE.md: /local is evicted).
: "${XDG_CACHE_HOME:=/share/edc/home/aamayuelasfernandez/.cache}"
: "${TORCHINDUCTOR_CACHE_DIR:=$XDG_CACHE_HOME/torchinductor}"
: "${TRITON_CACHE_DIR:=$XDG_CACHE_HOME/triton}"
export XDG_CACHE_HOME TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR

echo "==> launching ${#TAG_ARR[@]} MLIP servers (logs: $RUN_DIR)"
for i in "${!TAG_ARR[@]}"; do
  tag="${TAG_ARR[$i]}"
  b="${TAGBACKEND_ARR[$i]}"
  gpu="${TAGGPU_ARR[$i]}"
  port="${TAGPORT_ARR[$i]}"
  # Idempotent: an already-healthy server is left alone (and needs no venv
  # on this host), so re-running the launcher tops up a partial fleet.
  if curl -sf --max-time 5 "http://$HOST:$port/health" >/dev/null 2>&1; then
    echo "  $tag already serving on :$port — leaving it alone"
    continue
  fi
  py="$ENV_ROOT/${ENV_DIRS[$b]:-$b}/bin/python"
  [ -x "$py" ] || {
    echo "missing venv for $b: $py" >&2
    echo "build it first: bash scripts/setup_local_mlip_env.sh $b" >&2
    exit 1
  }
  log="$RUN_DIR/$tag.log"
  if [ "$b" = "bandgap" ]; then
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$py" "$REPO_ROOT/scripts/band_gap_server.py" \
      --port "$port" --host "$HOST" --device cuda \
      >"$log" 2>&1 &
  else
    CUDA_VISIBLE_DEVICES="$gpu" nohup "$py" "$REPO_ROOT/scripts/local_mlip_server.py" \
      --backend "$b" --port "$port" --host "$HOST" --device cuda \
      >"$log" 2>&1 &
  fi
  echo $! > "$RUN_DIR/$tag.pid"
  echo "  $tag -> GPU $gpu, port $port, pid $!, log $log"
  # Stagger: N processes loading the same checkpoint onto one card at once
  # thrashes host RAM and the HF cache. Cheap next to a ~350 s load.
  [ "$REPLICAS" -gt 1 ] && sleep "${MLIP_REPLICA_STAGGER_S:-5}"
done

echo "==> waiting for /health (up to ${WAIT_S}s each)"
for i in "${!TAG_ARR[@]}"; do
  tag="${TAG_ARR[$i]}"
  port="${TAGPORT_ARR[$i]}"
  deadline=$((SECONDS + WAIT_S))
  until curl -sf --max-time 10 "http://$HOST:$port/health" >/dev/null 2>&1; do
    pidfile="$RUN_DIR/$tag.pid"
    if [ -f "$pidfile" ] && ! kill -0 "$(cat "$pidfile")" 2>/dev/null; then
      echo "  $tag died during load — last log lines:" >&2
      tail -20 "$RUN_DIR/$tag.log" >&2
      exit 1
    fi
    if [ "$SECONDS" -ge "$deadline" ]; then
      echo "  $tag not healthy after ${WAIT_S}s (see $RUN_DIR/$tag.log)" >&2
      exit 1
    fi
    sleep 5
  done
  load_s="$(curl -sf "http://$HOST:$port/health" | sed -n 's/.*"load_s":\([0-9.]*\).*/\1/p')"
  echo "  $tag ready on :$port (load ${load_s:-?}s)"
done

# Per-backend URL lists, ready to export. The relax list is what makes the
# reward path parallel; score stays a single URL (the client micro-batches
# energy-only calls into one request, so a second score server buys nothing).
for b in $BACKENDS; do
  relax_urls=""
  for i in "${!TAG_ARR[@]}"; do
    [ "${TAGBACKEND_ARR[$i]}" = "$b" ] || continue
    url="http://$HOST:${TAGPORT_ARR[$i]}/relax"
    relax_urls="${relax_urls:+$relax_urls,}$url"
  done
  echo "$relax_urls" > "$RUN_DIR/$b.relax_urls"
  echo "http://$HOST:$(port_for "$b")/score" > "$RUN_DIR/$b.score_url"
done

cat <<EOF

==> fleet up. Training (reward = equflashv2), $REPLICAS replica(s) each:

  export MATRL_MLIP_SCORE_URL=\$(cat $RUN_DIR/equflashv2.score_url)
  export MATRL_MLIP_RELAX_URL=\$(cat $RUN_DIR/equflashv2.relax_urls)
  export MATRL_MLIP_EXPECT_BACKEND=equflashv2

==> Testing (held-out judges, scored in parallel):

  .venv/bin/python scripts/sun_from_eval.py --judges mt:runs/<run> st:runs/<run>

==> Band-gap tool (only if launched with --backends bandgap):

  export MATRL_BAND_GAP_URL=http://$HOST:${PORTS[bandgap]}/band_gap

==> Timing all backends in parallel:

  .venv/bin/python scripts/bench_mlip_servers.py --n 20

==> Per-server compute accounting at any time:

  bash scripts/run_mlip_servers.sh --status
EOF
