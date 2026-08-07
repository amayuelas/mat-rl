#!/usr/bin/env bash
# Re-judge the MT tracks with --submit-fallback and store the results ALONGSIDE
# (not instead of) the strict numbers.
#
#   bash scripts/judge_mt_fallback.sh <model-dir> <run-name>
#
# Why: strict reconstruction requires an explicit `submit` tool call. The
# Qwen3.5-4B base model called submit in 2 of 800 mt_id rollouts while proposing
# in 781 and evaluating in 441, so the strict MT SUN measured submit-rate rather
# than structure quality (2 structures reconstructed vs 240 the env's own rubric
# had accepted as valid). With fallback, mt_id reconstructs 613.
#
# Both numbers are kept because they answer different questions:
#   strict   — did the agent commit to an answer within its turn budget?
#   fallback — was anything it built any good?
# The strict number stays the headline; overwriting it would silently redefine
# the metric and make these rows incomparable with earlier runs.
#
# Uses dedicated judge replicas (:8321/:8322) so this can run concurrently with
# other judging on :8301/:8302.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
MODEL_DIR="${1:?usage: judge_mt_fallback.sh <model-dir> <run-name>}"
RUN="${2:?usage: judge_mt_fallback.sh <model-dir> <run-name>}"
RAW="$REPO/results/$MODEL_DIR/raw"
LOG="$REPO/runs/judge_mt_fallback.log"
mkdir -p "$RAW"

REF="equflashv2@http://127.0.0.1:8310"
HELDOUT="orb-mpa@http://127.0.0.1:8321,eqv3@http://127.0.0.1:8322"

for p in 8310 8321 8322; do
  curl -sf --max-time 10 "http://127.0.0.1:$p/health" >/dev/null 2>&1 || {
    echo "FATAL: no MLIP server on :$p" >&2; exit 1; }
done

extract_final() {
  .venv/bin/python - "$1" "$2" <<'PY'
import json, sys
t = open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit(f"no FINAL block in {sys.argv[1]}")
b = t.split("=== FINAL ===")[-1].strip(); json.loads(b)
open(sys.argv[2], "w").write(b)
PY
}

judge_one() {  # <track> <pass> <judges>
  local track="$1" pass="$2" judges="$3"
  local out="$RAW/${pass}_${track}_fb.json" log="$RAW/${pass}_${track}_fb_stdout.log"
  echo "[$(date '+%T')] $pass $track (fallback)" | tee -a "$LOG"
  if .venv/bin/python scripts/sun_from_eval.py "mt:runs/$RUN/$track" --judges "$judges" \
       --submit-fallback > "$log" 2>"${log%.log}.stderr"; then
    extract_final "$log" "$out" && echo "[$(date '+%T')] OK $pass $track" | tee -a "$LOG"
  else
    echo "[$(date '+%T')] FAILED $pass $track (see $log)" | tee -a "$LOG"
  fi
}

for track in mt_id mt_ood mt_uncond; do
  [ -d "runs/$RUN/$track/evals" ] || { echo "skip $track (no evals)"; continue; }
  judge_one "$track" heldout   "$HELDOUT" &
  judge_one "$track" reference "$REF" &
  wait                      # one track at a time; two passes in parallel
done

echo "[$(date '+%T')] MT_FALLBACK_JUDGING_DONE" | tee -a "$LOG"
.venv/bin/python scripts/build_results_tables.py
