#!/usr/bin/env bash
# Wait for every base-model eval grid to finish, then judge and build tables.
#
#   nohup bash scripts/finish_base_eval.sh &   # log: runs/finish_base_eval.log
#
# Waits on PROCESS EXIT rather than DONE markers because run_eval_grid.sh masks
# per-track failures behind `cmd && echo DONE` — a failed track produces no
# marker but the grid still exits 0. Both are reported at the end so a partial
# run is visible instead of silently judged as complete.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
LOG=$REPO/runs/finish_base_eval.log
cd "$REPO"
say() { echo "[finish] $(date '+%F %T') $*" | tee -a "$LOG"; }

RUN=eval-base-full-800
WANT="st_id st_ood st_uncond mt_id mt_ood mt_uncond"

say "waiting for all eval grids to exit"
while true; do
  running=$(pgrep -f 'run_eval_grid.sh' 2>/dev/null | while read p; do
    tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | grep -q "$RUN" && echo x; done | wc -l)
  launcher=$(pgrep -f 'run_mt_parallel_tracks' 2>/dev/null | wc -l)
  [ "$running" -eq 0 ] && [ "$launcher" -eq 0 ] && break
  sleep 120
done
say "all grids exited"

# Report what actually produced data before judging anything.
missing=""
for t in $WANT; do
  if [ -d "runs/$RUN/$t/evals" ]; then
    n=$(find "runs/$RUN/$t/evals" -name results.jsonl -exec wc -l {} + 2>/dev/null | tail -1 | awk '{print $1}')
    hb=$(grep -ac 'heartbeat timeout' "runs/$RUN/$t.log" 2>/dev/null || echo 0)
    say "  $t: ${n:-0} rollouts, heartbeat_timeouts=$hb"
  else
    say "  $t: MISSING (no evals/)"; missing="$missing $t"
  fi
done
[ -n "$missing" ] && say "WARNING incomplete tracks:$missing"

say "judging (reference=equflashv2, held-out=orb-mpa+eqv3)"
bash scripts/judge_eval_run.sh base "$RUN" >> "$LOG" 2>&1
say "judging exited $?"
say "FINISH_BASE_EVAL_DONE — see results/RESULTS.md"
