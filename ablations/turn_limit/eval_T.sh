#!/usr/bin/env bash
# Evaluate ONE model at ONE turn budget T, reference judge only.
#
#   bash ablations/turn_limit/eval_T.sh <T>
#   env   ABL_MODEL=runs/rl/qwen35_mt_prop_r9/weights/step_200   the model (the final 4B RL model)
#         ABL_TRACKS=ood        (id,ood,bandgap,bulk = the full r9 MT eval set)
#         ABL_GPUS=0,1,2,3      one vLLM lane per GPU when several tracks are asked for
#         ABL_HINT=0            1 adds the final-turn propose+submit prompt hint
#                               (matrl/data/targets.py); off = exactly the prompt
#                               the model was trained with, only the budget changes
#         ABL_REWARD_GPU=7      equflashv2 replicas (+ band-gap head if bandgap is in the tracks)
#         ABL_REPLICAS=4        reward replicas (rollout-time reward AND the judge)
#         ABL_KEEP_SERVERS=1    leave the reward servers up afterwards
#         ABL_FORCE=1           regenerate/re-judge even if results exist
#   Results: results/abl-turns-T<T>/ (raw/mt_*.json, protocol.json, manifest with
#   the max_turns override), run dir runs/eval/abl-turns-T<T>/.
#
# WHY reference-only: the training reward (equflashv2) alone, as asked — one
# judge instead of three, no orb-mpa/esen servers. These numbers are an
# INTERNAL comparison across T; they are not comparable to results/RESULTS.md's
# held-out consensus rows and must not be quoted as such (the report marks the
# run as non-protocol).
#
# WHY lanes: evals/run.py generate runs its tracks one after another on a
# single vLLM (~45 min per 800-rollout MT track at T=10). With several tracks,
# one lane per GPU merged afterwards (merge_lanes.py) cuts the wall-clock to
# the longest track's. Lanes start 40 s apart: generate's preflight counts
# every vf-eval/EnvWorker on the host as an orphan, and a lane's vf-eval only
# starts once its vLLM is up (minutes).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
T=${1:?usage: eval_T.sh <T>}
[ "$T" -ge 1 ] 2>/dev/null || { echo "T must be a positive integer" >&2; exit 2; }
MODEL="${ABL_MODEL:-runs/rl/qwen35_mt_prop_r9/weights/step_200}"
GPUS="${ABL_GPUS:-0,1,2,3}"
TRACKS="${ABL_TRACKS:-ood}"
REWARD_GPU="${ABL_REWARD_GPU:-7}"
REPLICAS="${ABL_REPLICAS:-4}"
PY=$REPO/.venv/bin/python
NAME=abl-turns-T${T}${ABL_NAME_SUFFIX:-}
LOG=$REPO/runs/eval/abl_turns.log
say(){ echo "[abl-eval T=$T] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }
mkdir -p runs/eval

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export XDG_CACHE_HOME=/share/edc/home/aamayuelasfernandez/.cache
export VLLM_CACHE_ROOT=$XDG_CACHE_HOME/vllm TORCHINDUCTOR_CACHE_DIR=$XDG_CACHE_HOME/torchinductor TRITON_CACHE_DIR=$XDG_CACHE_HOME/triton
set -a; . ./.env; set +a

# --- model -----------------------------------------------------------------
[ -d "$MODEL" ] || fail "model missing: $MODEL"
if [ ! -f "$MODEL/preprocessor_config.json" ]; then
  # prime-rl never writes the processor configs vLLM demands for Qwen3.5.
  SNAP=$(ls -d "$HF_HOME"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
  [ -n "$SNAP" ] && cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$MODEL/" 2>/dev/null
  [ -f "$MODEL/preprocessor_config.json" ] || fail "$MODEL lacks vLLM processor configs and no HF snapshot to copy from"
fi
ENV_ARGS_OPT=()
[ "${ABL_HINT:-0}" = 1 ] && ENV_ARGS_OPT=(--env-args '{"final_turn_propose_hint": true}')

IFS=',' read -r -a TRACK_ARR <<< "$TRACKS"
if [ "${ABL_FORCE:-0}" != 1 ] && [ -d "results/$NAME/raw" ]; then
  missing=0
  for t in "${TRACK_ARR[@]}"; do [ -f "results/$NAME/raw/mt_$t.json" ] || missing=1; done
  [ "$missing" = 0 ] && { say "already judged: results/$NAME/raw has every track — ABL_FORCE=1 to redo"; exit 0; }
fi

# --- reward servers (rollout-time reward for generation, and the judge) -----
need_bg=0; case ",$TRACKS," in *,bandgap,*) need_bg=1;; esac
gpus_rep=$(printf "%s," $(for _ in $(seq "$REPLICAS"); do echo "$REWARD_GPU"; done)); gpus_rep=${gpus_rep%,}
if [ "$need_bg" = 1 ]; then
  BASE_PORT=8400 bash scripts/run_reward_replicas.sh --replicas "$REPLICAS" --gpus "$gpus_rep" --with-bandgap "$REWARD_GPU" >> "$LOG" 2>&1 \
    || fail "reward/band-gap servers failed to start (runs/mlip-servers/)"
else
  BASE_PORT=8400 bash scripts/run_reward_replicas.sh --replicas "$REPLICAS" --gpus "$gpus_rep" >> "$LOG" 2>&1 \
    || fail "reward servers failed to start (runs/mlip-servers/)"
fi
# The component check probes :8300 unless told otherwise; our replicas sit at 8400+.
MATRL_MLIP_PORT=8400 bash scripts/check_reward_components.sh --quiet >> "$LOG" 2>&1 || fail "reward components degraded (MATRL_MLIP_PORT=8400 bash scripts/check_reward_components.sh)"
$PY evals/run.py fleet | tee -a "$LOG"

# --- generation lanes --------------------------------------------------------
IFS=',' read -r -a GPU_ARR <<< "$GPUS"
n_lanes=${#GPU_ARR[@]}; [ "$n_lanes" -gt "${#TRACK_ARR[@]}" ] && n_lanes=${#TRACK_ARR[@]}
declare -a LANE_TRACKS LANE_PIDS LANE_NAMES
for ((i=0;i<n_lanes;i++)); do LANE_TRACKS[$i]=""; done
for ((j=0;j<${#TRACK_ARR[@]};j++)); do
  i=$((j % n_lanes)); LANE_TRACKS[$i]="${LANE_TRACKS[$i]:+${LANE_TRACKS[$i]},}${TRACK_ARR[$j]}"
done
if [ -d "runs/eval/$NAME" ] && [ "${ABL_FORCE:-0}" = 1 ]; then
  mv "runs/eval/$NAME" "runs/eval/$NAME.old-$(date +%m%d-%H%M%S)"
  [ -d "results/$NAME" ] && mv "results/$NAME" "runs/eval/$NAME.old-results-$(date +%m%d-%H%M%S)"
fi
[ -d "runs/eval/$NAME" ] && fail "runs/eval/$NAME exists but is not fully judged — ABL_FORCE=1 to redo, or judge it: $PY evals/run.py judge $NAME --reference-only"
say "model $MODEL; max_turns $T; hint ${ABL_HINT:-0}; tracks $TRACKS on $n_lanes lane(s) over GPUs $GPUS"
for ((i=0;i<n_lanes;i++)); do
  lane="$NAME--lane-$i"; LANE_NAMES[$i]=$lane
  [ -d "runs/eval/$lane" ] && mv "runs/eval/$lane" "runs/eval/$lane.old-$(date +%m%d-%H%M%S)"
  port=$((8313 + i))
  $PY evals/run.py generate "$lane" --model "$MODEL" --tracks "${LANE_TRACKS[$i]}" --lineage mt \
      --max-turns "$T" "${ENV_ARGS_OPT[@]}" --no-xml-reasoning \
      --gpus "${GPU_ARR[$i]}" --vllm-port "$port" > "runs/eval/$lane.stdout" 2>&1 &
  LANE_PIDS[$i]=$!
  say "lane $i: tracks ${LANE_TRACKS[$i]} on GPU ${GPU_ARR[$i]} :$port (pid ${LANE_PIDS[$i]}; log runs/eval/$lane/generate.log)"
  [ $((i+1)) -lt "$n_lanes" ] && sleep 40
done
rc_all=0
for ((i=0;i<n_lanes;i++)); do
  wait "${LANE_PIDS[$i]}"; rc=$?
  say "lane $i exited rc=$rc"
  [ "$rc" = 0 ] || rc_all=1
done
[ "$rc_all" = 0 ] || fail "a generation lane failed — see runs/eval/$NAME--lane-*/generate.log; nothing merged"

# --- merge, judge (reference only), summary ----------------------------------
$PY ablations/turn_limit/merge_lanes.py "$NAME" "${LANE_NAMES[@]}" | tee -a "$LOG" || fail "merge"
say "judging $NAME with the reference judge only"
$PY evals/run.py judge "$NAME" --reference-only > "runs/eval/$NAME.judge.stdout" 2>&1 \
  || fail "judge failed — see runs/eval/$NAME/judge.log (servers left up for a retry)"
say "judged: $(ls results/$NAME/raw/ | tr '\n' ' ')"
$PY ablations/turn_limit/aggregate.py >> "$LOG" 2>&1 && $PY ablations/turn_limit/plot.py >> "$LOG" 2>&1 \
  || say "WARN aggregate/plot failed (see log)"

if [ "${ABL_KEEP_SERVERS:-0}" != 1 ]; then
  bash scripts/run_reward_replicas.sh --stop >> "$LOG" 2>&1
  say "reward servers stopped"
fi
say "DONE $NAME"
