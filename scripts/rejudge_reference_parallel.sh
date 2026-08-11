#!/usr/bin/env bash
# Re-judge reference passes CONCURRENTLY. These are CPU-bound in spglib /
# StructureMatcher (uniqueness+novelty), not MLIP-bound: measured 2026-08-11,
# a clean st_id pass moved ~1 structure/min through :8300 while pinning a core.
# The box has 96 cores at load ~6, so running them sequentially wasted ~15h.
#
# Distinct temp names (.reference_<track>.par.json) so this cannot collide with
# the sequential rejudge_reference_clean.sh still finishing st_id.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/rejudge_parallel.log
MAXFAIL=${MATRL_MAX_FAILED_FRAC:-0.15}
say(){ echo "[rejudge-par] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED

one(){  # <model> <lineage> <track>
  local model="$1" pre="$2" track="$3"
  local out=results/$model/raw/reference_${track}.json
  local tmp=results/$model/raw/.reference_${track}.par.json
  local log=${tmp%.json}_stdout.log
  # already clean? (the sequential run or an earlier sweep may have fixed it)
  if [ -s "$out" ] && .venv/bin/python - "$out" "$MAXFAIL" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
for k, v in d.items():
    if isinstance(v, dict) and v.get("judge"):
        t = (v.get("judge_timing") or {}).get("endpoints", {}).get("relax", {})
        r = t.get("requests", 0)
        sys.exit(0 if r and t.get("failed_requests", 0)/r <= float(sys.argv[2]) else 1)
sys.exit(1)
PY
  then say "SKIP $model/$track (already clean)"; return 0; fi

  say "START $model/$track"
  if ! .venv/bin/python scripts/sun_from_eval.py "${pre}:runs/eval-${model}-full-800/${track}" \
        --judges "equflashv2@http://127.0.0.1:8300" > "$log" 2>"${log%.log}.stderr"; then
    say "FAILED $model/$track"; return 1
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
    frac = fail/req if req else 1.0
    if frac > float(sys.argv[3]):
        sys.exit(f"REJECT {fail}/{req} failed ({frac*100:.0f}%)")
    print(f"    fail={frac*100:.1f}% novel={v.get('novel',0)} SUN={v.get('sun_rate',0)*100:.1f}%")
open(sys.argv[2], "w").write(blob)
PY
  if [ $? -eq 0 ] && [ -s "$tmp" ]; then mv "$tmp" "$out"; say "OK $model/$track"
  else say "REJECTED $model/$track"; fi
}

say "=== parallel reference re-judge (4 tracks) ==="
one rl-st st st_ood     & P1=$!
one rl-st st st_uncond  & P2=$!
one rl-mt mt mt_id      & P3=$!
one rl-mt mt mt_uncond  & P4=$!
wait $P1; wait $P2; wait $P3; wait $P4
say "PARALLEL_REJUDGE_DONE"
