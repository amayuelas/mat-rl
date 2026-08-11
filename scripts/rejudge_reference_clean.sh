#!/usr/bin/env bash
# Re-judge the reference (equflashv2) column for the r4 RL checkpoints.
#
# Why: on 2026-08-10 five of six reference passes failed 77-92% of their relax
# requests. sun_from_eval scores a failed relax as "not stable", so those files
# understated results massively -- reference_st_id reported 42 novel where a
# clean re-judge of the same rollouts gave 287.
#
# Two things make this run different:
#   1. It waits for the held-out passes to finish, so :8300 is not contended.
#   2. matrl retries a relax across a server restart now (621600d), so a
#      poison-guard restart costs latency instead of corrupting the pass.
#
# Each pass is ACCEPTED only if its failed_requests fraction is under the gate;
# otherwise it is kept aside as *_REJECTED and retried on the next sweep.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/rejudge_reference.log
MAXFAIL=${MATRL_MAX_FAILED_FRAC:-0.15}
say(){ echo "[rejudge] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED

say "waiting for held-out judging to finish (keeps :8300 uncontended)"
while :; do
  n=0
  for p in $(ls /proc | grep -E '^[0-9]+$'); do
    c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null) || continue
    case "$c" in *scripts/sun_from_eval.py*heldout*|*judge_parallel_generic.sh*) n=$((n+1)) ;; esac
  done
  [ "$n" -eq 0 ] && break
  sleep 120
done
say "held-out done; :8300 is free"

pass(){  # <model-dir> <lineage> <track>
  local model="$1" pre="$2" track="$3"
  local out=results/$model/raw/reference_${track}.json
  local tmp=results/$model/raw/.reference_${track}.new.json
  local log=${tmp%.json}_stdout.log
  say "START $model/$track"
  if ! .venv/bin/python scripts/sun_from_eval.py "${pre}:runs/eval-${model}-full-800/${track}" \
        --judges "equflashv2@http://127.0.0.1:8300" > "$log" 2>"${log%.log}.stderr"; then
    say "FAILED $model/$track (judge exited nonzero)"; return 1
  fi
  .venv/bin/python - "$log" "$tmp" "$MAXFAIL" <<'PY'
import json, sys
txt = open(sys.argv[1]).read()
if "=== FINAL ===" not in txt: sys.exit("no FINAL block")
blob = txt.split("=== FINAL ===")[-1].strip()
d = json.loads(blob)
for k, v in d.items():
    if not (isinstance(v, dict) and v.get("judge")): continue
    t = (v.get("judge_timing") or {}).get("endpoints", {}).get("relax", {})
    req, fail = t.get("requests", 0), t.get("failed_requests", 0)
    frac = fail / req if req else 0.0
    if frac > float(sys.argv[3]):
        sys.exit(f"REJECT: {fail}/{req} relax requests failed ({frac*100:.0f}%)")
    print(f"  fail={frac*100:.1f}% novel={v.get('novel',0)} SUN={v.get('sun_rate',0)*100:.1f}%")
open(sys.argv[2], "w").write(blob)
PY
  if [ $? -eq 0 ] && [ -s "$tmp" ]; then
    mv "$tmp" "$out"; say "OK $model/$track -> replaced canonical"
  else
    mv "$tmp" "${out%.json}_REJECTED.json" 2>/dev/null
    say "REJECTED $model/$track (high failure rate; will retry next sweep)"
  fi
}

for sweep in 1 2 3; do
  say "=== sweep $sweep ==="
  bad=0
  for spec in "rl-st st st_id" "rl-st st st_ood" "rl-st st st_uncond" \
              "rl-mt mt mt_id" "rl-mt mt mt_ood" "rl-mt mt mt_uncond"; do
    set -- $spec
    out=results/$1/raw/reference_$3.json
    # already clean from a previous sweep? check its recorded failure rate
    if [ -s "$out" ] && .venv/bin/python - "$out" "$MAXFAIL" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k, v in d.items():
    if isinstance(v, dict) and v.get("judge"):
        t = (v.get("judge_timing") or {}).get("endpoints", {}).get("relax", {})
        req = t.get("requests", 0)
        frac = (t.get("failed_requests", 0) / req) if req else 1.0
        sys.exit(0 if frac <= float(sys.argv[2]) else 1)
sys.exit(1)
PY
    then say "SKIP $1/$3 (already clean)"; continue; fi
    pass "$1" "$2" "$3" || bad=1
  done
  [ "$bad" -eq 0 ] && { say "all reference passes clean"; break; }
done
say "REJUDGE_DONE"
.venv/bin/python scripts/build_results_tables.py && say "RESULTS.md rebuilt"
