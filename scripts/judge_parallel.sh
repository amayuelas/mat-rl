#!/usr/bin/env bash
# Parallel judging: run held-out passes concurrently, each on its own eqv3
# replica, because eqv3 gates every held-out pass (p50 ~10-18s/structure vs
# orb-mpa's ~2.5s, and relax is served one structure at a time).
#
#   setsid bash scripts/judge_parallel.sh &   # log: runs/judge_parallel.log
#
# Server map (must not touch :8300/:8301/:8302 — the base finisher owns those):
#   stream A: orb-mpa :8321 + eqv3 :8322        reference equflashv2 :8312
#   stream B: orb-mpa :8321 + eqv3 :8324        reference equflashv2 :8312
# orb-mpa is shared: it is fast enough to serve both streams without gating.
#
# Fallback mode is LAST-PROPOSED (the default). Best-evaluated selects on the
# judged quantity and is retained only as *_fbbest.json for diagnostics.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/judge_parallel.log
RAW=$REPO/results/base/raw
RUN=eval-base-full-800
REF="equflashv2@http://127.0.0.1:8312"
say() { echo "[par] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED

extract() {
  .venv/bin/python - "$1" "$2" <<'PY'
import json, sys
t=open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit("no FINAL block")
b=t.split("=== FINAL ===")[-1].strip(); json.loads(b); open(sys.argv[2],"w").write(b)
PY
}

run_pass() {  # <spec> <outfile> <judges> [extra-flags]
  local spec="$1" out="$2" judges="$3" extra="${4:-}"
  local log="${out%.json}_stdout.log"
  say "START $(basename "$out")"
  if .venv/bin/python scripts/sun_from_eval.py "$spec" --judges "$judges" $extra \
       > "$log" 2>"${log%.log}.stderr"; then
    extract "$log" "$out" && say "OK $(basename "$out")" || say "PARSE-FAILED $(basename "$out")"
  else
    say "FAILED $(basename "$out")"
  fi
}

streamA() {
  local J="orb-mpa@http://127.0.0.1:8321,eqv3@http://127.0.0.1:8322"
  run_pass "st:runs/$RUN/st_ood"  "$RAW/heldout_st_ood.json"     "$J"
  run_pass "mt:runs/$RUN/mt_ood"  "$RAW/heldout_mt_ood_fb.json"  "$J" --submit-fallback
}
streamB() {
  local J="orb-mpa@http://127.0.0.1:8321,eqv3@http://127.0.0.1:8324"
  run_pass "mt:runs/$RUN/mt_id"     "$RAW/heldout_mt_id_fb.json"     "$J" --submit-fallback
  run_pass "mt:runs/$RUN/mt_uncond" "$RAW/heldout_mt_uncond_fb.json" "$J" --submit-fallback
}
# equflashv2 reference passes are ~4x faster; one stream covers all of them.
streamRef() {
  for t in mt_id mt_ood mt_uncond; do
    run_pass "mt:runs/$RUN/$t" "$RAW/reference_${t}_fb.json" "$REF" --submit-fallback
  done
}

say "=== parallel judging: 2 held-out streams + 1 reference stream ==="
streamA & A=$!
streamB & B=$!
streamRef & R=$!
wait $A; wait $B; wait $R
say "JUDGE_PARALLEL_DONE"
.venv/bin/python scripts/build_results_tables.py
