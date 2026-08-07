#!/usr/bin/env bash
# Re-run reference (equflashv2) passes invalidated by a poisoned server.
#
# 2026-08-04: :8300 hit `CUDA error: device-side assert triggered`. The assert
# corrupts the process CUDA context, so EVERY subsequent request failed — but
# the server kept returning HTTP 200 with the error tucked inside the payload.
# The judge counted those as "invalid -> non-discovery", producing files with
# hundreds of reconstructed structures and stable=0. That is indistinguishable
# from a real zero unless you look at the stable count.
#
# CANARY: before and after every pass, relax a known-good NaCl cell and require
# a finite energy. A poisoned server fails this instantly, so a bad run aborts
# instead of writing plausible zeros.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/rerun_reference.log
say() { echo "[rerun-ref] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED

canary() {  # <port> -> 0 healthy, 1 poisoned
  .venv/bin/python - "$1" <<'PY'
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
body = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/relax", data=body,
                             headers={"Content-Type":"application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=300))
    e = (r.get("energies_ev") or [None])[0]
    if e is None or e != e:
        print(f"CANARY FAIL :{sys.argv[1]} energies={r.get('energies_ev')} errors={r.get('errors')}"); sys.exit(1)
    print(f"canary :{sys.argv[1]} OK ({e:.3f} eV)")
except SystemExit: raise
except Exception as ex:
    print(f"CANARY FAIL :{sys.argv[1]} {ex}"); sys.exit(1)
PY
}

run_pass() {  # <model> <spec> <out> <port> [extra]
  local model="$1" spec="$2" out="$3" port="$4" extra="${5:-}"
  local log="${out%.json}_stdout.log"
  [ -s "$out" ] && { say "SKIP $(basename "$out")"; return 0; }
  canary "$port" >> "$LOG" 2>&1 || { say "ABORT $(basename "$out"): server :$port unhealthy"; return 1; }
  say "START $(basename "$out") on :$port"
  if .venv/bin/python scripts/sun_from_eval.py "$spec" \
       --judges "equflashv2@http://127.0.0.1:$port" $extra > "$log" 2>"${log%.log}.stderr"; then
    .venv/bin/python - "$log" "$out" <<'PY'
import json, sys
t=open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit("no FINAL block")
b=t.split("=== FINAL ===")[-1].strip(); d=json.loads(b)
# Refuse to write a result that carries the poisoned signature.
for k,v in d.items():
    if isinstance(v,dict) and v.get("judge"):
        r,s = v.get("reconstructed",0), v.get("stable@0.1",0)
        if r > 50 and s == 0:
            sys.exit(f"REFUSED: {r} reconstructed but 0 stable — poisoned-server signature")
open(sys.argv[2],"w").write(b)
PY
    if [ $? -eq 0 ]; then say "OK $(basename "$out")"; else say "REJECTED $(basename "$out") (poisoned signature)"; fi
  else say "FAILED $(basename "$out")"; fi
  canary "$port" >> "$LOG" 2>&1 || say "WARNING :$port went unhealthy DURING $(basename "$out") — result suspect"
}

PORT_A="${1:-8300}"
PORT_B="${2:-$PORT_A}"

streamA() {
  run_pass base "st:runs/eval-base-full-800/st_id"  /dev/null "$PORT_A" >/dev/null 2>&1 || true  # warm
  for t in mt_id mt_ood mt_uncond; do
    run_pass base "mt:runs/eval-base-full-800/$t" "results/base/raw/reference_${t}_fb.json" "$PORT_A" --submit-fallback
  done
  for t in st_id st_ood st_uncond; do
    run_pass teacher "st:runs/eval-teacher-full-800/$t" "results/teacher/raw/reference_${t}.json" "$PORT_A"
  done
}
streamB() {
  for t in mt_id mt_ood mt_uncond; do
    run_pass teacher "mt:runs/eval-teacher-full-800/$t" "results/teacher/raw/reference_${t}.json" "$PORT_B"
    run_pass teacher "mt:runs/eval-teacher-full-800/$t" "results/teacher/raw/reference_${t}_fb.json" "$PORT_B" --submit-fallback
  done
}

say "=== re-running 12 reference passes (A=:$PORT_A B=:$PORT_B) ==="
streamA & A=$!
[ "$PORT_B" != "$PORT_A" ] && { streamB & B=$!; wait $B; }
wait $A
say "RERUN_REFERENCE_DONE"
.venv/bin/python scripts/build_results_tables.py
