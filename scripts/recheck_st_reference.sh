#!/usr/bin/env bash
# Re-judge the two ST reference passes that ran THROUGH a poisoning window
# (reference_st_id spans 17:25, reference_st_ood spans 18:12 on 2026-08-10).
# A poisoned server answers HTTP 200 with nulls, so affected structures were
# silently counted as non-discoveries. ~3-4min of outage inside a ~30min pass
# is on the order of 10% of structures -- enough to move a SUN number.
#
# Writes to *_RECHECK.json so the originals stay intact for comparison; the
# canonical file is only replaced if the numbers actually differ.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/recheck_st.log
say(){ echo "[recheck] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED

canary(){ .venv/bin/python - <<'PY'
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:8300/relax", data=b, headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
sys.exit(0 if (e is not None and e == e) else 1)
PY
}

for t in st_id st_ood; do
  out=results/rl-st/raw/reference_${t}_RECHECK.json
  log=${out%.json}_stdout.log
  [ -s "$out" ] && { say "SKIP $t (recheck present)"; continue; }
  canary || { say "ABORT $t: :8300 unhealthy before pass"; continue; }
  say "START recheck $t"
  if .venv/bin/python scripts/sun_from_eval.py "st:runs/eval-rl-st-full-800/$t" \
       --judges "equflashv2@http://127.0.0.1:8300" > "$log" 2>"${log%.log}.stderr"; then
    .venv/bin/python - "$log" "$out" <<'PY'
import json, sys
t = open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit("no FINAL block")
b = t.split("=== FINAL ===")[-1].strip(); d = json.loads(b)
for k, v in d.items():
    if isinstance(v, dict) and v.get("judge"):
        r, s = v.get("reconstructed", 0), v.get("stable@0.1", 0)
        if r > 50 and s == 0:
            sys.exit(f"REFUSED: {r} reconstructed but 0 stable — poisoned-server signature")
open(sys.argv[2], "w").write(b)
PY
    [ $? -eq 0 ] && say "OK recheck $t" || say "REJECTED recheck $t"
  else say "FAILED recheck $t"; fi
  canary || say "WARNING :8300 went unhealthy DURING $t — recheck itself suspect"
done
say "RECHECK_DONE"
