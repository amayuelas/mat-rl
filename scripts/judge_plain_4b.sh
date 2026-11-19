#!/usr/bin/env bash
# Judge-only rerun for rl-mt-argon-4b-plain-300 (2026-11-16).
# Generation completed on BOTH tinkywinky and po (each 800 rollouts/track, 0
# errors) into the same run dir, so verification saw 2 results.jsonl per track
# and marked it failed. The po copies are parked under
# runs/eval/.rl-mt-argon-4b-plain-300_dupe_po/; this judges the remaining
# (tinkywinky) copy with --allow-failed, then rebuilds results/RESULTS.md.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export MLIP_RUN_DIR="$REPO/runs/mlip-servers-$(hostname -s)"
PY=$REPO/.venv/bin/python
NAME=rl-mt-argon-4b-plain-300
LOG=$REPO/runs/judge_plain_4b.log
say(){ echo "[judge-plain-4b] $(date '+%F %T') $*" | tee -a "$LOG"; }

bash scripts/run_mlip_servers.sh --stop >/dev/null 2>&1
say "starting judge fleet (equflashv2 + orb-mpa + esen) on GPUs 0-7"
bash scripts/run_mlip_servers.sh --backends equflashv2,orb-mpa,esen --gpus 0,1,2,3,4,5,6,7 --replicas 2 >> "$LOG" 2>&1 \
  || { say "FATAL judge fleet failed to start"; exit 1; }
say "judging $NAME (id,ood,uncond)"
if "$PY" evals/run.py judge "$NAME" --tracks id,ood,uncond --allow-failed >> "$REPO/runs/eval_judge_${NAME}.log" 2>&1; then
  say "judged: $NAME"; rc=0
else
  say "judge FAILED: $NAME (runs/eval_judge_${NAME}.log)"; rc=1
fi
bash scripts/run_mlip_servers.sh --stop >/dev/null 2>&1
"$PY" evals/run.py report >> "$LOG" 2>&1 && say "report written to results/RESULTS.md"
[ "$rc" = 0 ] && say "JUDGE_PLAIN_4B_DONE" || { say "JUDGE_PLAIN_4B_FAILED"; exit 1; }
