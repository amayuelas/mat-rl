#!/usr/bin/env bash
# st_id alone: its first clean attempt WEDGED in spglib/StructureMatcher --
# 3.4h of CPU with no stderr written for 3h. The earlier re-check of the same
# track finished in 39min, so this is a hang on a pathological structure, not
# slowness. Re-run it on its own with the deep retry ladder.
set -uo pipefail
cd /share/edc/home/aamayuelasfernandez/mat-rl
LOG=runs/rejudge_st_id.log
say(){ echo "[st_id] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED
out=results/rl-st/raw/reference_st_id.json
tmp=results/rl-st/raw/.reference_st_id.solo.json
log=${tmp%.json}_stdout.log
say "START (retries=${MATRL_MLIP_RELAX_RETRIES:-?})"
if .venv/bin/python scripts/sun_from_eval.py "st:runs/eval-rl-st-full-800/st_id" \
     --judges "equflashv2@http://127.0.0.1:8300" > "$log" 2>"${log%.log}.stderr"; then
  .venv/bin/python - "$log" "$tmp" <<'PY'
import json, sys
txt=open(sys.argv[1]).read()
if "=== FINAL ===" not in txt: sys.exit("no FINAL block")
blob=txt.split("=== FINAL ===")[-1].strip(); d=json.loads(blob)
for k,v in d.items():
    if not (isinstance(v,dict) and v.get("judge")): continue
    t=(v.get("judge_timing") or {}).get("endpoints",{}).get("relax",{})
    req,fail=t.get("requests",0),t.get("failed_requests",0)
    frac=fail/req if req else 1.0
    if frac > 0.15: sys.exit(f"REJECT {fail}/{req} failed ({frac*100:.0f}%)")
    print(f"  fail={frac*100:.1f}% novel={v.get('novel',0)} SUN={v.get('sun_rate',0)*100:.1f}%")
open(sys.argv[2],"w").write(blob)
PY
  if [ $? -eq 0 ] && [ -s "$tmp" ]; then mv "$tmp" "$out"; say "OK -> canonical"; else say "REJECTED"; fi
else say "FAILED"; fi
say "ST_ID_DONE"
