#!/usr/bin/env bash
# 9B eval: score the finished 9B RL model with the canonical pipeline — the
# reference judge (equflashv2, which was the training reward) plus the two
# HELD-OUT judges (orb-mpa, eqv3) that never touched training. Reporting all
# three is the project convention: the reward-vs-held-out gap is what says
# whether gains are real or reward hacking.
#
#   setsid bash scripts/run_9b_eval.sh &     # log: runs/9b_eval_schedule.log
#
# Evaluates the FINAL checkpoint only (one pipeline pass, matching the r9
# convention). To score an earlier one instead:
#   CKPTS=runs/rl/qwen35_9b_mt_prop/weights/step_150 setsid bash scripts/run_9b_eval.sh &
#
# GPU layout (GPU 6 belongs to another tenant as of 2026-09-06 — avoided):
#   0,1,2  vLLM serving the policy      3,4  equflashv2 rollout-scoring replicas
#   5      orb-mpa + eqv3 held-out      7    equflashv2 reference (:8300)
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/9b_eval_schedule.log
RLDIR=$REPO/runs/rl/qwen35_9b_mt_prop
say(){ echo "[9b-eval] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

W_FINAL=$(ls -d "$RLDIR"/weights/step_* 2>/dev/null | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
[ -n "$W_FINAL" ] || fail "no weights in $RLDIR"
say "evaluating final weights: $W_FINAL"

# leftover RL processes must not hold GPUs or write into eval outputs
pkill -f "[V]LLM::" 2>/dev/null; pkill -f "[P]RIME-RL::" 2>/dev/null
pkill -f "[V]erifiers::" 2>/dev/null; sleep 10

# ---- MLIP fleet -----------------------------------------------------------
# 8300 equflashv2 reference: reuse the RL reward server if still healthy.
curl -sf --max-time 5 http://127.0.0.1:8300/health >/dev/null 2>&1 \
  || { bash scripts/run_mlip_servers.sh --backends equflashv2 --gpus 7 || fail "equflashv2 :8300"; }
# 8310/8311 MT rollout-scoring replicas — SEPARATE GPUs (3 and 4), matching
# the historical eval layout (eval_sft_lineage.sh). Two equflashv2 on one GPU
# fails: MATRL_EQUFLASHV2_MAX_MEMORY_SCALER is torch-sim's max_memory_scaler
# (a probe METRIC, typical values in the hundreds), not a memory fraction —
# 0.42 crashed startup with "Max metric 399.7 > max_metric 0.42" (2026-09-01).
# GPU 4 carries only the other tenant's 1 GB keeper.
if ! curl -sf --max-time 5 http://127.0.0.1:8310/health >/dev/null 2>&1; then
  BASE_PORT=8310 \
    bash scripts/run_reward_replicas.sh --replicas 2 --gpus 3,4 || fail "replicas 8310/8311"
fi
# 8301 orb-mpa + 8302 eqv3 held-out judges. BOTH on GPU 5: GPU 6 is held by
# another tenant (17 GiB / 93% as of 2026-09-06) and the r9 layout's 5,6 split
# would collide with it. These two judges are light enough to share a card.
curl -sf --max-time 5 http://127.0.0.1:8301/health >/dev/null 2>&1 \
  && curl -sf --max-time 5 http://127.0.0.1:8302/health >/dev/null 2>&1 \
  || { bash scripts/run_mlip_servers.sh --backends orb-mpa,eqv3 --gpus 5,5 || fail "held-out judges"; }
for p in 8300 8301 8302 8310 8311; do
  curl -sf --max-time 10 "http://127.0.0.1:$p/health" >/dev/null || fail "port $p unhealthy"
done
say "MLIP fleet healthy: 8300 ref + 8310/8311 replicas + 8301/8302 held-out"

# ---- checkpoint sweep ------------------------------------------------------
CKPTS="${CKPTS:-$W_FINAL}"
for W in $CKPTS; do
  [ -d "$W" ] || { say "SKIP $W (missing)"; continue; }
  # Self-heal: the RL launcher's background copier races the RL exit and can
  # miss the FINAL checkpoint (bit r9b's step_50, 2026-09-02: eval sat dead
  # for 3h on a FATAL). Copy from the HF snapshot instead of failing.
  if [ ! -f "$W/preprocessor_config.json" ]; then
    SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ | head -1)
    cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$W/" \
      || fail "$W lacks vLLM processor configs and snapshot copy failed"
    say "copied vLLM processor configs into $W"
  fi
  tag="rlmt-9b-$(basename "$W" | tr -d 'step_')"
  say "=== eval $tag <- $W ==="
  LINEAGE=mt bash scripts/eval_pipeline.sh "$tag" "$W" local 0,1,2 >> "$LOG" 2>&1 \
    && say "eval $tag PIPELINE_DONE" \
    || say "eval $tag FAILED — see runs/pipeline_$tag.log (continuing to next ckpt)"
done
say "NINEB_EVAL_SWEEP_DONE — results/RESULTS.md"
