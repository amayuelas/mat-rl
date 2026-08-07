#!/usr/bin/env bash
# Launch every REMAINING judge pass concurrently. Nothing already running is
# touched; passes whose output already exists are skipped.
#
# Rationale: the box has 96 cores and was running at load ~15. Each judge pass
# is single-threaded (hull scoring against the 154,718-entry MP phase diagram
# dominates wall time at ~15s/structure, against ~2.2s of GPU relax), so
# sequential streams left ~80 cores idle. Fanning out is the only lever that
# matters here — more GPU replicas did not help, because GPU was never the
# constraint.
#
# Every write is guarded: a result with >50 structures reconstructed but
# stable@0.1 == 0 carries the poisoned-MLIP signature and is refused.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/judge_fanout.log
say() { echo "[fanout] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED

EQ=(8300 8330)                       # equflashv2 (reference)
ORB=(8301 8321)                      # orb-mpa
EV=(8302 8322 8324 8326)             # eqv3

run_pass() {  # <spec> <out> <judges> [extra]
  local spec="$1" out="$2" judges="$3" extra="${4:-}"
  local log="${out%.json}_stdout.log"
  [ -s "$out" ] && { say "SKIP $(basename "$out")"; return 0; }
  say "START $(basename "$out")"
  if .venv/bin/python scripts/sun_from_eval.py "$spec" --judges "$judges" $extra \
       > "$log" 2>"${log%.log}.stderr"; then
    .venv/bin/python - "$log" "$out" <<'PY'
import json, sys
t = open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit("no FINAL block")
b = t.split("=== FINAL ===")[-1].strip(); d = json.loads(b)
for k, v in d.items():
    if isinstance(v, dict) and v.get("judge"):
        r, s = v.get("reconstructed", 0), v.get("stable@0.1", 0)
        if r > 50 and s == 0:
            sys.exit(f"REFUSED: {r} reconstructed, 0 stable — poisoned-server signature")
        break
open(sys.argv[2], "w").write(b)
PY
    [ $? -eq 0 ] && say "OK $(basename "$out")" || say "REFUSED $(basename "$out")"
  else say "FAILED $(basename "$out")"; fi
}

i=0
launch() {  # <spec> <out> <kind: ref|held> [extra]
  local spec="$1" out="$2" kind="$3" extra="${4:-}"
  [ -s "$out" ] && return 0
  local j
  if [ "$kind" = ref ]; then
    j="equflashv2@http://127.0.0.1:${EQ[$((i % ${#EQ[@]}))]}"
  else
    j="orb-mpa@http://127.0.0.1:${ORB[$((i % ${#ORB[@]}))]},eqv3@http://127.0.0.1:${EV[$((i % ${#EV[@]}))]}"
  fi
  run_pass "$spec" "$out" "$j" "$extra" &
  i=$((i+1))
}

say "=== fanning out remaining passes (96 cores, load was ~15) ==="

# teacher references (6) — equflashv2 only, fast per-structure
for t in st_id st_ood st_uncond; do
  launch "st:runs/eval-teacher-full-800/$t" "results/teacher/raw/reference_$t.json" ref
done
for t in mt_id mt_ood mt_uncond; do
  launch "mt:runs/eval-teacher-full-800/$t" "results/teacher/raw/reference_$t.json" ref
done
# base MT fallback references (3)
for t in mt_id mt_ood mt_uncond; do
  launch "mt:runs/eval-base-full-800/$t" "results/base/raw/reference_${t}_fb.json" ref --submit-fallback
done
# teacher held-out still missing (2)
launch "st:runs/eval-teacher-full-800/st_ood"     "results/teacher/raw/heldout_st_ood.json"     held
launch "mt:runs/eval-teacher-full-800/mt_uncond"  "results/teacher/raw/heldout_mt_uncond.json"  held
# base held-out fallback still missing (1)
launch "mt:runs/eval-base-full-800/mt_ood" "results/base/raw/heldout_mt_ood_fb.json" held --submit-fallback

say "launched $i passes; waiting"
wait
say "JUDGE_FANOUT_DONE"
.venv/bin/python scripts/build_results_tables.py
