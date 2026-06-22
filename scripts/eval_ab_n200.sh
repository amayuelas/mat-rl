#!/bin/bash
# De-noise re-eval of the A/B at n=200 (100 prompts x 2 rollouts), MT-id.
# Same 3 checkpoints (sft270 init, control step_40, relaxed step_40), scored on
# CHGNet (reward MLIP) AND MACE (held-out judge). Output -> runs/ab2-eval-*.
# Does NOT retrain; reuses existing weights. New dirs so n=80 results survive.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$ROOT"
export N="${N:-100}" R="${R:-2}"
SFT=$ROOT/runs/sft/qwen35_v2/weights/step_270
CTRL=$ROOT/runs/rl/qwen35_mt_ab_control/weights/step_40
RLX=$ROOT/runs/rl/qwen35_mt_ab_relaxed/weights/step_40

echo "EVAL_GEN_START $(date)"
N=$N R=$R bash scripts/run_eval_one.sh "$SFT"  ab2-eval-sft     mt_id 0 8411 > runs/ab2-eval-sft.gen.log 2>&1 &
N=$N R=$R bash scripts/run_eval_one.sh "$CTRL" ab2-eval-control mt_id 1 8412 > runs/ab2-eval-control.gen.log 2>&1 &
N=$N R=$R bash scripts/run_eval_one.sh "$RLX"  ab2-eval-relaxed mt_id 2 8413 > runs/ab2-eval-relaxed.gen.log 2>&1 &
wait
echo "EVAL_GEN_DONE $(date)"

score() {  # name gpu
  local name=$1 gpu=$2
  CUDA_VISIBLE_DEVICES=$gpu CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax \
    "mt:runs/ab2-eval-$name/mt_id" > "runs/ab2-eval-$name.chgnet.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax --mace \
    "mt:runs/ab2-eval-$name/mt_id" > "runs/ab2-eval-$name.mace.log" 2>&1
  echo "SCORED $name"
}
echo "EVAL_SCORE_START $(date)"
score sft 0 &
score control 1 &
score relaxed 2 &
wait
echo "EVAL_SCORE_DONE $(date)"
echo "EVAL_ALL_DONE"
