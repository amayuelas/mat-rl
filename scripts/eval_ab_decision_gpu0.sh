#!/bin/bash
# Single-GPU (GPU 0) variant of eval_ab_decision.sh: zwang796's Pythia job holds
# GPUs 1-7, so we run everything sequentially on the one free GPU. Same 3
# checkpoints (sft270, control step_120, relaxed step_120), n=200 (100x2), MT-id,
# scored on CHGNet (reward MLIP) AND MACE (held-out judge). Output -> runs/ab3-eval-*.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$ROOT"
export N="${N:-100}" R="${R:-2}"
GPU="${GPU:-0}"
SFT=$ROOT/runs/sft/qwen35_v2/weights/step_270
CTRL=$ROOT/runs/rl/qwen35_mt_ab_control_dec/weights/step_120
RLX=$ROOT/runs/rl/qwen35_mt_ab_relaxed_dec/weights/step_120

for w in "$CTRL" "$RLX" "$SFT"; do
  if [ ! -d "$w" ]; then echo "MISSING checkpoint: $w"; exit 1; fi
done

echo "EVAL_GEN_START $(date)  (sequential on GPU $GPU)"
N=$N R=$R bash scripts/run_eval_one.sh "$SFT"  ab3-eval-sft     mt_id $GPU 8421 > runs/ab3-eval-sft.gen.log 2>&1
echo "GEN_DONE sft $(date)"
N=$N R=$R bash scripts/run_eval_one.sh "$CTRL" ab3-eval-control mt_id $GPU 8422 > runs/ab3-eval-control.gen.log 2>&1
echo "GEN_DONE control $(date)"
N=$N R=$R bash scripts/run_eval_one.sh "$RLX"  ab3-eval-relaxed mt_id $GPU 8423 > runs/ab3-eval-relaxed.gen.log 2>&1
echo "GEN_DONE relaxed $(date)"

score() {  # name
  local name=$1
  CUDA_VISIBLE_DEVICES=$GPU CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax \
    "mt:runs/ab3-eval-$name/mt_id" > "runs/ab3-eval-$name.chgnet.log" 2>&1
  CUDA_VISIBLE_DEVICES=$GPU CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax --mace \
    "mt:runs/ab3-eval-$name/mt_id" > "runs/ab3-eval-$name.mace.log" 2>&1
  echo "SCORED $name $(date)"
}
echo "EVAL_SCORE_START $(date)"
score sft
score control
score relaxed
echo "EVAL_SCORE_DONE $(date)"
echo "EVAL_ALL_DONE $(date)"
