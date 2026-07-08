#!/bin/bash
# Decision-tier A/B re-eval at n=200 (100 prompts x 2 rollouts), MT-id.
# Three checkpoints: sft270 init, control step_120, relaxed step_120. Scored on
# CHGNet (reward MLIP) AND MACE (held-out judge). Output -> runs/ab3-eval-*.
# Does NOT retrain; reuses the weights produced by run_ab_decision.sh.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$ROOT"
export N="${N:-100}" R="${R:-2}"
SFT=$ROOT/runs/sft/qwen35_v2/weights/step_270
CTRL=$ROOT/runs/rl/qwen35_mt_ab_control_dec/weights/step_120
RLX=$ROOT/runs/rl/qwen35_mt_ab_relaxed_dec/weights/step_120

for w in "$CTRL" "$RLX"; do
  if [ ! -d "$w" ]; then echo "MISSING checkpoint: $w (did training finish?)"; exit 1; fi
done

echo "EVAL_GEN_START $(date)"
N=$N R=$R bash scripts/run_eval_one.sh "$SFT"  ab3-eval-sft     mt_id 0 8411 > runs/ab3-eval-sft.gen.log 2>&1 &
N=$N R=$R bash scripts/run_eval_one.sh "$CTRL" ab3-eval-control mt_id 1 8412 > runs/ab3-eval-control.gen.log 2>&1 &
N=$N R=$R bash scripts/run_eval_one.sh "$RLX"  ab3-eval-relaxed mt_id 2 8413 > runs/ab3-eval-relaxed.gen.log 2>&1 &
wait
echo "EVAL_GEN_DONE $(date)"

score() {  # name gpu
  local name=$1 gpu=$2
  CUDA_VISIBLE_DEVICES=$gpu CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax \
    "mt:runs/ab3-eval-$name/mt_id" > "runs/ab3-eval-$name.chgnet.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax --mace \
    "mt:runs/ab3-eval-$name/mt_id" > "runs/ab3-eval-$name.mace.log" 2>&1
  echo "SCORED $name"
}
echo "EVAL_SCORE_START $(date)"
score sft 0 &
score control 1 &
score relaxed 2 &
wait
echo "EVAL_SCORE_DONE $(date)"
echo "EVAL_ALL_DONE $(date)"
