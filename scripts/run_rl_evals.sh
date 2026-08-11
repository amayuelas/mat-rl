#!/usr/bin/env bash
# Evaluate the two round-4 RL checkpoints, ST then MT, via the canonical
# pipeline. Sequential rather than concurrent: both lineages want :8300 for
# reward and the pipeline pins vLLM ports per lineage, so overlapping them
# would contend on the equflashv2 replica that gates rollout throughput.
#
# LINEAGE matters here. The ST-RL model has never seen a multi-turn episode;
# scoring it on MT tracks would measure nothing and cost hours.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/rl_evals.log
say(){ echo "[rl-evals] $(date '+%F %T') $*" | tee -a "$LOG"; }

ST_W=$REPO/runs/rl/qwen35_st_honest_r4/weights/step_500
MT_W=$REPO/runs/rl/qwen35_mt_honest_r4b/weights/step_400

say "=== ST (step_500) -> results/rl-st ==="
LINEAGE=st bash scripts/eval_pipeline.sh rl-st "$ST_W" local 0,1,3 >> "$LOG" 2>&1
say "ST pipeline exited $?"

say "=== MT (r4b step_400) -> results/rl-mt ==="
LINEAGE=mt bash scripts/eval_pipeline.sh rl-mt "$MT_W" local 0,1,3 >> "$LOG" 2>&1
say "MT pipeline exited $?"

say "RL_EVALS_DONE"
