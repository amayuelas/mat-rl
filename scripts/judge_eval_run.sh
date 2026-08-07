#!/usr/bin/env bash
# Judge every track of an eval run with the reference + held-out MLIP panels
# and rebuild results/RESULTS.md.
#
#   bash scripts/judge_eval_run.sh <model-dir> <run-name>
#   bash scripts/judge_eval_run.sh base eval-base-full-800
#
# Two passes per track, deliberately NOT one pass with all three judges:
#   reference_<track>.json  equflashv2 only  — the TRAINING REWARD
#   heldout_<track>.json    orb-mpa + eqv3   — held out, carries the consensus
# A single combined pass would fold the reward model into the consensus row and
# erase the reward-vs-held-out gap the report exists to measure.
#
# Prereq: all three servers up (bash scripts/run_mlip_servers.sh --backends
# equflashv2,orb-mpa,eqv3 --gpus 7,5,6).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"

MODEL_DIR="${1:?usage: judge_eval_run.sh <model-dir> <run-name>}"
RUN="${2:?usage: judge_eval_run.sh <model-dir> <run-name>}"
RAW="$REPO/results/$MODEL_DIR/raw"
mkdir -p "$RAW"

REF_JUDGES="equflashv2@http://127.0.0.1:8300"
HELDOUT_JUDGES="orb-mpa@http://127.0.0.1:8301,eqv3@http://127.0.0.1:8302"

# Fail loudly if a judge is missing — a silently absent server yields an empty
# column that reads exactly like a genuine zero.
for p in 8300 8301 8302; do
  curl -sf --max-time 10 "http://127.0.0.1:$p/health" >/dev/null 2>&1 || {
    echo "FATAL: no MLIP server on :$p — start the fleet first" >&2; exit 1; }
done

extract_final() {  # <stdout-file> <dest.json>
  .venv/bin/python - "$1" "$2" <<'PY'
import json, sys
text = open(sys.argv[1]).read()
if "=== FINAL ===" not in text:
    sys.exit(f"no FINAL block in {sys.argv[1]}")
blob = text.split("=== FINAL ===")[-1].strip()
json.loads(blob)                      # validate before writing
open(sys.argv[2], "w").write(blob)
PY
}

failed=0
for dir in "$REPO/runs/$RUN"/*/; do
  track="$(basename "$dir")"
  case "$track" in
    st_*) prefix=st ;;
    mt_*) prefix=mt ;;
    *) continue ;;
  esac
  [ -d "$dir/evals" ] || { echo "SKIP $track (no evals/ — track did not run)"; failed=1; continue; }

  for pass in reference heldout; do
    [ "$pass" = reference ] && judges="$REF_JUDGES" || judges="$HELDOUT_JUDGES"
    out="$RAW/${pass}_${track}.json"
    log="$RAW/${pass}_${track}_stdout.log"
    echo "==> $pass $track"
    if .venv/bin/python scripts/sun_from_eval.py "$prefix:runs/$RUN/$track" \
         --judges "$judges" > "$log" 2>"${log%.log}.stderr"; then
      extract_final "$log" "$out" || { echo "PARSE FAILED $pass $track"; failed=1; }
    else
      echo "JUDGE FAILED $pass $track (see $log)"; failed=1
    fi
  done
done

.venv/bin/python scripts/build_results_tables.py
[ "$failed" -eq 0 ] && echo "JUDGING_OK" || echo "JUDGING_INCOMPLETE — some tracks missing above"
exit "$failed"
