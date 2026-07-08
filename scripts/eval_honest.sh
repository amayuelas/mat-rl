#!/bin/bash
# Eval the honest-reward arm at n=200 (100 prompts x 2 rollouts), MT-id, and score
# on CHGNet (reward MLIP) + MACE (for comparison w/ prior arms; note MACE shown
# unreliable by DFT). Compare against the existing decision-tier numbers:
#   CHGNet S.U.N.:  sft 15/200 (7.5%)  control 23/200 (11.5%)  relaxed 20/200 (10%)
#   MACE   S.U.N.:  sft  9/200 (4.5%)  control  6/200 (3.0%)   relaxed 10/200 (5%)
# Then DFT-certify the honest arm's claimed S.U.N. via scripts/dft_calibrate.py.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$ROOT"
export N="${N:-100}" R="${R:-2}" GPU="${GPU:-0}"
SFT=$ROOT/runs/sft/qwen35_v2/weights/step_270
HON=$ROOT/runs/rl/qwen35_mt_honest/weights/step_120

if [ ! -d "$HON" ]; then echo "MISSING honest step_120 ($HON)"; exit 1; fi

# VLM checkpoint quirk: RL weights lack the image/video processor configs vLLM
# needs to serve them. Copy the static ones from the sft270 base if absent.
for f in preprocessor_config.json video_preprocessor_config.json; do
  [ -f "$HON/$f" ] || cp "$SFT/$f" "$HON/$f"
done
echo "patched processor configs: $(ls "$HON" | grep -c preprocessor) present"

echo "EVAL_GEN_START $(date)"
N=$N R=$R bash scripts/run_eval_one.sh "$HON" ab3-eval-honest mt_id "$GPU" 8431 > runs/ab3-eval-honest.gen.log 2>&1
echo "EVAL_GEN_DONE $(date)"

echo "EVAL_SCORE_START $(date)"
CUDA_VISIBLE_DEVICES=$GPU CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
  "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax \
  "mt:runs/ab3-eval-honest/mt_id" > runs/ab3-eval-honest.chgnet.log 2>&1
CUDA_VISIBLE_DEVICES=$GPU CHGNET_DEVICE=cuda MACE_DEVICE=cuda \
  "$ROOT/.venv/bin/python" scripts/sun_from_eval.py --relax --mace \
  "mt:runs/ab3-eval-honest/mt_id" > runs/ab3-eval-honest.mace.log 2>&1
echo "EVAL_SCORE_DONE $(date)"
echo "=== HONEST CHGNet S.U.N. ==="; grep -E "mt_id ->" runs/ab3-eval-honest.chgnet.log | tail -1
echo "=== HONEST MACE   S.U.N. ==="; grep -E "mt_id ->" runs/ab3-eval-honest.mace.log | tail -1
echo "EVAL_ALL_DONE $(date)"
