#!/usr/bin/env bash
# Sequential judging queue on the spare replicas (:8311 equflashv2, :8321
# orb-mpa, :8322 eqv3), so it never contends with the main finisher's
# :8300/:8301/:8302 or with Gemini's reward servers.
#
# 1. heldout st_ood  — re-run; the original was killed by an over-broad
#    `pkill -f sun_from_eval` while stopping the fallback judging.
# 2. MT fallback x3  — with the corrected LAST-PROPOSED fallback (the earlier
#    pass used best-evaluated, which selects on the judged quantity; kept as
#    *_fbbest.json for diagnostics only).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/judge_queue.log
RAW=$REPO/results/base/raw
RUN=eval-base-full-800
REF="equflashv2@http://127.0.0.1:8311"
HELDOUT="orb-mpa@http://127.0.0.1:8321,eqv3@http://127.0.0.1:8322"
say() { echo "[queue] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED     # last-proposed is the reported fallback

for p in 8311 8321 8322; do
  curl -sf --max-time 10 "http://127.0.0.1:$p/health" >/dev/null 2>&1 || { say "FATAL no server :$p"; exit 1; }
done

extract() {
  .venv/bin/python - "$1" "$2" <<'PY'
import json, sys
t=open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit("no FINAL block")
b=t.split("=== FINAL ===")[-1].strip(); json.loads(b); open(sys.argv[2],"w").write(b)
PY
}

run_pass() {  # <spec> <outfile> <judges> [--submit-fallback]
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

# 1. repair the killed st_ood held-out pass
run_pass "st:runs/$RUN/st_ood" "$RAW/heldout_st_ood.json" "$HELDOUT"

# 2. MT fallback, last-proposed
for t in mt_id mt_ood mt_uncond; do
  [ -d "runs/$RUN/$t/evals" ] || { say "skip $t"; continue; }
  run_pass "mt:runs/$RUN/$t" "$RAW/heldout_${t}_fb.json"   "$HELDOUT" --submit-fallback
  run_pass "mt:runs/$RUN/$t" "$RAW/reference_${t}_fb.json" "$REF"     --submit-fallback
done

say "JUDGE_QUEUE_DONE"
.venv/bin/python scripts/build_results_tables.py
