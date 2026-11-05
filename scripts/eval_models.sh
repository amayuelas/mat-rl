#!/usr/bin/env bash
# Evaluate N local checkpoints under the eval protocol, all 8 GPUs, one pass.
#
#   bash scripts/eval_models.sh [--tracks id,ood] [--lineage mt] [--concurrency 48] \
#        <name>=<weights dir> [<name>=<weights dir> ...]      # 1-4 models
#   bash scripts/eval_models.sh --stop
#
# Generalises scripts/eval_after_training.sh (which hard-coded the 9B v2 ladder):
# generation gets ONE GPU per model (tp=1; MT eval is MLIP-bound, not vLLM-bound —
# see memory eval-parallel-lanes) and every remaining GPU runs an equflashv2
# reward replica; then the judge fleet (equflashv2 + orb-mpa + esen) takes all 8
# GPUs and judges each run; then the report is rebuilt.
#
# Each weights dir must carry vLLM processor configs (preprocessor_config.json);
# the SFT and RL launchers copy them in. If one is missing it is copied from the
# matching Qwen3.5 snapshot (4B unless the path says 9b).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
PY=$REPO/.venv/bin/python
LOG=$REPO/runs/eval_models.log
TRACKS=id,ood; LINEAGE=mt; MAX_CONCURRENT=48
NAMES=(); MODELS=()
say(){ echo "[eval-models] $(date '+%F %T') $*" | tee -a "$LOG"; }

stop_all_mlip(){
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1
  bash scripts/run_mlip_servers.sh --stop >/dev/null 2>&1
  for sig in TERM KILL; do
    local pids
    pids=$(ps -eo pid=,args= | grep -aE '[l]ocal_mlip_server|[b]and_gap_server' | awk '{print $1}')
    [ -z "$pids" ] && break
    for p in $pids; do kill $([ "$sig" = KILL ] && echo -9) "$p" 2>/dev/null; done
    sleep 15
  done
  rm -f runs/mlip-servers/*.pid 2>/dev/null
  local waited=0
  while [ "$waited" -lt 120 ]; do
    [ -z "$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{print $1}')" ] && break
    sleep 5; waited=$((waited+5))
  done
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tracks) TRACKS="$2"; shift 2 ;;
    --lineage) LINEAGE="$2"; shift 2 ;;
    --concurrency) MAX_CONCURRENT="$2"; shift 2 ;;
    --stop)
      for p in $(ps -eo pid=,args= | awk -v me=$$ '$2=="bash" && $3=="scripts/eval_models.sh" && $1!=me {print $1}'); do kill "$p" 2>/dev/null; done
      for n in $(ls runs/eval 2>/dev/null); do "$PY" evals/run.py stop "$n" >/dev/null 2>&1; done
      stop_all_mlip; say "stopped"; exit 0 ;;
    *=*) NAMES+=("${1%%=*}"); MODELS+=("${1#*=}"); shift ;;
    *) echo "unknown argument: $1" >&2; exit 1 ;;
  esac
done
N=${#NAMES[@]}
[ "$N" -ge 1 ] && [ "$N" -le 4 ] || { echo "give 1-4 name=weights pairs" >&2; exit 1; }

# generation GPUs 0..N-1, reward fleet on the rest
GEN_GPUS=(); for i in $(seq 0 $((N-1))); do GEN_GPUS+=("$i"); done
REWARD_GPUS=$(seq -s, "$N" 7)
missing=0
for i in $(seq 0 $((N-1))); do
  m="${MODELS[$i]}"
  [ -f "$m/config.json" ] || { say "MISSING ${NAMES[$i]}: $m"; missing=1; continue; }
  if [ ! -f "$m/preprocessor_config.json" ]; then
    case "$m" in *9b*|*9B*) hf=Qwen3.5-9B ;; *) hf=Qwen3.5-4B ;; esac
    SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--$hf/snapshots/*/ 2>/dev/null | head -1)
    [ -n "$SNAP" ] && cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$m/" 2>/dev/null \
      && say "copied $hf processor configs into $m"
  fi
  [ -f "$m/preprocessor_config.json" ] || { say "MISSING processor configs: $m"; missing=1; }
  [ -d "runs/eval/${NAMES[$i]}" ] && say "NOTE runs/eval/${NAMES[$i]} exists — generate will --resume into it"
done
[ "$missing" = 1 ] && { say "FATAL one or more eval targets unusable"; exit 1; }
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}')
[ -z "$busy" ] || { say "FATAL GPUs busy: [$busy]"; exit 1; }

say "plan: tracks=$TRACKS lineage=$LINEAGE concurrency=$MAX_CONCURRENT/model"
for i in $(seq 0 $((N-1))); do say "  ${NAMES[$i]}  GPU ${GEN_GPUS[$i]}  port $((8313+i))  <- ${MODELS[$i]}"; done
say "  reward fleet: equflashv2 on GPUs $REWARD_GPUS (one replica per card)"

stop_all_mlip
n_reward=$((8-N))
bash scripts/run_mlip_servers.sh --backends equflashv2 --gpus "$REWARD_GPUS" --replicas "$n_reward" >> "$LOG" 2>&1 \
  || { say "FATAL reward fleet failed to start"; exit 1; }
pids=()
for i in $(seq 0 $((N-1))); do
  say "generate ${NAMES[$i]} on GPU ${GEN_GPUS[$i]}"
  "$PY" evals/run.py generate "${NAMES[$i]}" --model "${MODELS[$i]}" --mode local \
      --tracks "$TRACKS" --lineage "$LINEAGE" --gpus "${GEN_GPUS[$i]}" \
      --vllm-port "$((8313+i))" --max-concurrent "$MAX_CONCURRENT" --resume \
      >> "$REPO/runs/eval_gen_${NAMES[$i]}.log" 2>&1 &
  pids+=($!)
  sleep 30
done
fail=0
for i in $(seq 0 $((N-1))); do
  if wait "${pids[$i]}"; then say "generation done: ${NAMES[$i]}"; else say "generation FAILED: ${NAMES[$i]} (runs/eval_gen_${NAMES[$i]}.log)"; fail=1; fi
done
stop_all_mlip
say "starting judge fleet (equflashv2 + orb-mpa + esen) across all GPUs"
bash scripts/run_mlip_servers.sh --backends equflashv2,orb-mpa,esen --gpus 0,1,2,3,4,5,6,7 --replicas 2 >> "$LOG" 2>&1 \
  || { say "FATAL judge fleet failed to start"; exit 1; }
for i in $(seq 0 $((N-1))); do
  [ -d "$REPO/runs/eval/${NAMES[$i]}" ] || { say "skip judge ${NAMES[$i]}: no generation output"; continue; }
  say "judging ${NAMES[$i]}"
  "$PY" evals/run.py judge "${NAMES[$i]}" --tracks "$TRACKS" >> "$REPO/runs/eval_judge_${NAMES[$i]}.log" 2>&1 \
    && say "judged: ${NAMES[$i]}" || { say "judge FAILED: ${NAMES[$i]} (runs/eval_judge_${NAMES[$i]}.log)"; fail=1; }
done
stop_all_mlip
"$PY" evals/run.py report >> "$LOG" 2>&1 && say "report written to results/RESULTS.md"
[ "$fail" = 0 ] && say "EVAL_MODELS_DONE ${NAMES[*]}" || { say "EVAL_MODELS_PARTIAL ${NAMES[*]}"; exit 1; }
