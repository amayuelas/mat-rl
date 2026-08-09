#!/usr/bin/env bash
# Continuous guard against poisoned-MLIP results.
#
#   setsid bash scripts/poison_guard.sh &   # log: runs/poison_guard.log
#
# Two jobs, every 60s:
#
# 1. CANARY every equflashv2/orb-mpa/eqv3 server with a known-good NaCl cell.
#    equflashv2 can hit `CUDA error: device-side assert triggered`, which
#    corrupts the process CUDA context so every later request fails — while the
#    server keeps returning HTTP 200 with the error inside the payload. Observed
#    2026-08-04: :8300 poisoned for ~2h, silently invalidating 12 judge passes.
#    A poisoned server is RESTARTED automatically here, because the alternative
#    is hours of judging that writes plausible zeros.
#
# 2. QUARANTINE any result file with the poison signature — >50 structures
#    reconstructed but stable@0.1 == 0. That combination is not a real result:
#    if the judge rebuilt hundreds of structures, some are stable. Files are
#    moved to results/_poisoned/ so they can never reach the tables, and the
#    pass will be re-run.
#
# This exists because the failure is SILENT and indistinguishable from a
# genuine zero unless you look at the stable count.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/poison_guard.log
mkdir -p results/_poisoned
say() { echo "[guard] $(date '+%F %T') $*" | tee -a "$LOG"; }

# Which GPU to restart each equflashv2 replica onto. THIS MUST MATCH THE
# CURRENT LAYOUT: a restart onto a GPU that training is using will OOM the
# trainer, and the guard fires exactly when things are already going wrong.
#   RL (default):   reward :8300 is alone on GPU 7; training owns 0-6.
#   eval campaigns: export MATRL_GUARD_GPU_MAP="8300:5 8310:6"
declare -A GPU_OF=()
for _m in ${MATRL_GUARD_GPU_MAP:-8300:7}; do GPU_OF[${_m%%:*}]=${_m##*:}; done

canary_ok() {  # <port>
  .venv/bin/python - "$1" >/dev/null 2>&1 <<'PY'
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
body = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/relax", data=body,
                             headers={"Content-Type":"application/json"})
r = json.load(urllib.request.urlopen(req, timeout=300))
e = (r.get("energies_ev") or [None])[0]
sys.exit(0 if (e is not None and e == e) else 1)
PY
}

restart_equflash() {  # <port> <gpu>
  local port="$1" gpu="$2"
  local pid
  pid=$(for x in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
    c=$(tr '\0' ' ' < /proc/$x/cmdline 2>/dev/null); case "$c" in *"--port $port"*) echo $x;; esac; done | head -1)
  [ -n "$pid" ] && kill -9 "$pid" 2>/dev/null
  sleep 8
  # append, never truncate: the dying server's CUDA assert backtrace is
  # the only record of what killed it.
  echo "===== restart $(date '+%F %T') =====" >> "$REPO/runs/mlip-servers/equflashv2-guard-$port.log"
  HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
  SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt \
  MATRL_EQUFLASHV2_MAX_MEMORY_SCALER=55164.5 \
  CUDA_VISIBLE_DEVICES="$gpu" setsid nohup "$REPO/.mlip-envs/equflashv2/bin/python" \
    "$REPO/scripts/local_mlip_server.py" --backend equflashv2 --port "$port" \
    --host 127.0.0.1 --device cuda >> "$REPO/runs/mlip-servers/equflashv2-guard-$port.log" 2>&1 &
  say "RESTARTED equflashv2 :$port on GPU $gpu"
}

# A server can fail in TWO ways, and the original guard only handled one.
#   poisoned    -> answers /health 200, returns nulls          (canary catches)
#   unresponsive-> /health times out entirely                  (was SKIPPED)
# `|| continue` treated an unresponsive server as "not running, not mine",
# so a hung process was never restarted. On 2026-08-09 that cost an 18-minute
# training step with Trainable 38/64, against ~3.5min for a caught poisoning.
# Now: a port that has EVER been healthy and then fails FAIL_LIMIT consecutive
# checks is restarted too. SEEN gates it so we never fight a port that simply
# is not up in this campaign; GRACE suppresses counting during the ~3.5min
# startup so a restart cannot loop on itself.
declare -A FAILS SEEN GRACE
FAIL_LIMIT=5          # x60s -- comfortably longer than the ~209s cold start
GRACE_S=420

say "=== poison guard started ==="
while true; do
  # 1. canary the equflashv2 replicas (the ones that can poison)
  for port in "${!GPU_OF[@]}"; do
    now=$(date +%s)
    if curl -sf --max-time 8 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      SEEN[$port]=1; FAILS[$port]=0
      if ! canary_ok "$port"; then
        say "POISONED :$port — canary returned no finite energy; restarting"
        restart_equflash "$port" "${GPU_OF[$port]}"
        GRACE[$port]=$((now + GRACE_S))
      fi
    else
      [ "${SEEN[$port]:-0}" = 1 ] || continue          # never been up: not ours
      [ "$now" -lt "${GRACE[$port]:-0}" ] && continue  # still booting after a restart
      FAILS[$port]=$(( ${FAILS[$port]:-0} + 1 ))
      if [ "${FAILS[$port]}" -ge "$FAIL_LIMIT" ]; then
        say "UNRESPONSIVE :$port — /health failed ${FAILS[$port]} consecutive checks; restarting"
        restart_equflash "$port" "${GPU_OF[$port]}"
        GRACE[$port]=$((now + GRACE_S)); FAILS[$port]=0
      fi
    fi
  done

  # 2. quarantine any result carrying the poison signature
  .venv/bin/python - >> "$LOG" 2>&1 <<'PY'
import json, glob, os, shutil
moved = 0
for f in sorted(glob.glob("results/*/raw/*.json")):
    if "fbbest" in f or "_poisoned" in f:
        continue
    try: d = json.load(open(f))
    except Exception: continue
    for k, v in d.items():
        if isinstance(v, dict) and v.get("judge"):
            r, s = v.get("reconstructed", 0), v.get("stable@0.1", 0)
            if r > 50 and s == 0:
                dst = os.path.join("results/_poisoned",
                                   f.replace("results/", "").replace("/raw/", "_"))
                base, ext = os.path.splitext(dst); n = 2
                while os.path.exists(dst): dst = f"{base}_{n}{ext}"; n += 1
                shutil.move(f, dst)
                print(f"[guard] QUARANTINED {f} (recon={r} stable=0) -> {dst}")
                moved += 1
            break
PY
  sleep 60
done
