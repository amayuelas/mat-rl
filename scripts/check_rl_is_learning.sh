#!/usr/bin/env bash
# Is the RL run actually changing the model? Answer it EARLY, from evidence.
#
#   bash scripts/check_rl_is_learning.sh <run-dir> [ckpt-a] [ckpt-b]
#   bash scripts/check_rl_is_learning.sh runs/rl/qwen35_9b_mt_prop
#
# WHY THIS EXISTS
# ---------------
# The 9B RL run of 2026-09-03 completed all 200 steps with zero errors, 0%
# truncation, stable grad norms and plausible losses — and learned NOTHING.
# `optimization_dtype` was bfloat16, so at lr 1e-6 every Adam update was ~80x
# smaller than the gap between adjacent bf16 values and rounded to zero. 25
# hours produced a copy of the SFT checkpoint. Every dashboard metric looked
# healthy; the only tells were entropy that would not move and, decisively,
# weights that did not change.
#
# So: never infer "training worked" from a clean run. Measure the weights.
#
# Run this once two checkpoints exist (interval=10, so ~20 steps in) and again
# mid-run. It is cheap — it reads one shard from each checkpoint.
set -uo pipefail
# Path derives from the script location (old cluster /share/edc, Delta /projects/bhoc).
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
RUN="${1:?usage: check_rl_is_learning.sh <run-dir> [ckpt-a] [ckpt-b]}"

mapfile -t CKPTS < <(ls -d "$RUN"/weights/step_* 2>/dev/null | awk -F'step_' '{print $2"\t"$0}' | sort -n | cut -f2)
if [ "${#CKPTS[@]}" -lt 2 ]; then
  echo "need >=2 checkpoints in $RUN/weights (have ${#CKPTS[@]}) — wait for another"
  exit 2
fi
A="${2:-${CKPTS[0]}}"
B="${3:-${CKPTS[-1]}}"
echo "comparing: $(basename "$A")  ->  $(basename "$B")"

# Reference points, both measured on this project's own runs:
#   4B fp32, healthy, 150 steps : mean|dW| 2.29e-06
#   9B bf16, frozen,  150 steps : mean|dW| 5.09e-08
# Anything at or below ~1e-7 per 100 steps means the optimizer is not moving
# the model and the run should be stopped.
HF_HOME="${HF_HOME:-/share/edc/home/aamayuelasfernandez/HUGGINGFACE}" .venv/bin/python - "$A" "$B" <<'PY'
import glob, sys
from safetensors import safe_open

a_dir, b_dir = sys.argv[1], sys.argv[2]
fa = sorted(glob.glob(f"{a_dir}/model-*.safetensors"))[0]
fb = sorted(glob.glob(f"{b_dir}/model-*.safetensors"))[0]

tot, n, mx = 0.0, 0, 0.0
with safe_open(fa, "pt") as A, safe_open(fb, "pt") as B:
    keys = [k for k in A.keys() if k in B.keys() and "weight" in k][:12]
    for k in keys:
        x, y = A.get_tensor(k).float(), B.get_tensor(k).float()
        if x.shape != y.shape:
            continue
        d = (x - y).abs()
        tot += d.sum().item(); n += d.numel(); mx = max(mx, d.max().item())

mean = tot / max(n, 1)
print(f"  mean|dW| = {mean:.3e}   max|dW| = {mx:.3e}   ({len(keys)} tensors)")
if mean < 1e-7:
    print("  VERDICT: FROZEN — the optimizer is not updating the model.")
    print("           Check optimization_dtype (must be float32 at lr ~1e-6) and lr.")
    raise SystemExit(1)
print("  VERDICT: learning (weights are moving)")
PY
rc=$?

# Entropy is the cheap corroborating signal: a policy that is learning sharpens.
TL="$RUN/logs/trainer.log"
if [ -f "$TL" ]; then
  echo "entropy trajectory (want a downward trend, not a flat line):"
  grep -aoE "Entropy [0-9.]+" "$TL" | awk 'NR==1 || NR%20==0' | tail -8 | sed 's/^/  /'
fi
exit $rc
