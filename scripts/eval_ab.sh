#!/bin/bash
# Eval the A/B: generate MT-id structures from sft270 (init), control step_40,
# relaxed step_40, then score relaxed S.U.N. with CHGNet (reward model) AND
# MACE (held-out judge). Reveals real gain vs reward-hacking.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$ROOT"
export N="${N:-40}" R="${R:-2}"
SFT=$ROOT/runs/sft/qwen35_v2/weights/step_270
CTRL=$ROOT/runs/rl/qwen35_mt_ab_control/weights/step_40
RLX=$ROOT/runs/rl/qwen35_mt_ab_relaxed/weights/step_40

echo "EVAL_GEN_START $(date)"
N=$N R=$R bash scripts/run_eval_one.sh "$SFT"  ab-eval-sft     mt_id 0 8401 > runs/ab-eval-sft.gen.log 2>&1 &
N=$N R=$R bash scripts/run_eval_one.sh "$CTRL" ab-eval-control mt_id 1 8402 > runs/ab-eval-control.gen.log 2>&1 &
N=$N R=$R bash scripts/run_eval_one.sh "$RLX"  ab-eval-relaxed mt_id 2 8403 > runs/ab-eval-relaxed.gen.log 2>&1 &
wait
echo "EVAL_GEN_DONE $(date)"

score() {  # name gpu
  local name=$1 gpu=$2
  CUDA_VISIBLE_DEVICES=$gpu CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax \
    "mt:runs/ab-eval-$name/mt_id" > "runs/ab-eval-$name.chgnet.log" 2>&1
  CUDA_VISIBLE_DEVICES=$gpu CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
    "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax --mace \
    "mt:runs/ab-eval-$name/mt_id" > "runs/ab-eval-$name.mace.log" 2>&1
  echo "SCORED $name"
}
echo "EVAL_SCORE_START $(date)"
score sft 0 &
score control 1 &
score relaxed 2 &
wait
echo "EVAL_SCORE_DONE $(date)"

echo "===== A/B RESULTS (relaxed S.U.N., MT-id, n=$N r=$R) ====="
for name in sft control relaxed; do
  for judge in chgnet mace; do
    line=$(grep -a '"sun_rate"' "runs/ab-eval-$name.$judge.log" 2>/dev/null | tail -1)
    echo "$name [$judge judge]: $line"
  done
done
echo "EVAL_ALL_DONE"
