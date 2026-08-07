#!/usr/bin/env bash
# Launch the full base-model eval (ST + MT x id/ood/uncond) with clean,
# atomically-killable process groups.
#
#   bash scripts/base_eval_launch.sh          # start
#   bash scripts/base_eval_launch.sh --stop   # stop EVERYTHING it started
#
# Why process groups: run_eval_grid.sh spawns vf-eval, which spawns a
# ZMQEnvServer, which spawns EnvWorker processes (~9GB each). Killing the bash
# wrapper alone orphans all of them — they keep their GPU allocation, keep
# burning CPU, and KEEP WRITING into the run's output directory, producing
# duplicate results.jsonl files under fresh hash dirs. Observed 2026-08-03:
# nine orphaned vf-eval processes across six restarts silently starved the
# live run (relax throughput 0.5/min vs 10/min once reaped) and mixed old
# results into a wiped output tree. setsid + `kill -- -PGID` kills the whole
# tree in one shot.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/base_full_eval.log
PGIDS=$REPO/runs/.base_eval_pgids
MODEL=Qwen/Qwen3.5-4B
OUT=eval-base-full-800
say() { echo "[base-eval] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGIDS" ] || { echo "no pgid file — nothing recorded"; exit 0; }
  while read -r pgid label; do
    kill -- "-$pgid" 2>/dev/null && echo "stopped $label (pgid $pgid)"
  done < "$PGIDS"
  sleep 5
  while read -r pgid label; do kill -9 -- "-$pgid" 2>/dev/null; done < "$PGIDS"
  rm -f "$PGIDS"
  echo "stopped all recorded groups"
  exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
: > "$PGIDS"

launch() {  # <label> <tracks> <vllm-gpu> <vllm-port> <reward-port>
  local label="$1" tracks="$2" gpu="$3" vport="$4" rport="$5"
  setsid env N=100 R=8 GPU_MEM_UTIL=0.85 MATRL_MLIP_PORT="$rport" TRACKS="$tracks" \
    bash scripts/run_eval_grid.sh "$MODEL" "$OUT" local "$gpu" "$vport" >> "$LOG" 2>&1 &
  local pid=$!
  echo "$pid $label" >> "$PGIDS"       # setsid makes pid == pgid
  say "$label -> vLLM GPU $gpu :$vport, reward :$rport (pgid $pid)"
}

say "=== launching base eval: ST + MT x id/ood/uncond, n=100 r=8 ==="
say "relax protocol: $(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS} steps / fmax {RELAX_FMAX}")' 2>/dev/null)"

launch st       "st_id st_ood st_uncond" 0 8313 8300
launch mt_id    "mt_id"                  1 8314 8310
launch mt_ood   "mt_ood"                 3 8315 8311

# mt_uncond waits for the ST group to exit, then reuses GPU 0 / reward :8300.
setsid bash -c '
  REPO=/share/edc/home/aamayuelasfernandez/mat-rl; cd "$REPO"
  ST_PGID=$(awk "/ st\$/{print \$1}" runs/.base_eval_pgids)
  while kill -0 -- "-$ST_PGID" 2>/dev/null; do sleep 60; done
  echo "[base-eval] $(date "+%F %T") ST finished — starting mt_uncond" >> runs/base_full_eval.log
  env N=100 R=8 GPU_MEM_UTIL=0.85 MATRL_MLIP_PORT=8300 TRACKS=mt_uncond \
    bash scripts/run_eval_grid.sh Qwen/Qwen3.5-4B eval-base-full-800 local 0 8316 \
    >> runs/base_full_eval.log 2>&1
' >> "$LOG" 2>&1 &
echo "$! mt_uncond" >> "$PGIDS"
say "mt_uncond queued (pgid $!) — starts when ST group exits"

say "all groups launched; stop with: bash scripts/base_eval_launch.sh --stop"
