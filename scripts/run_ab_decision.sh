#!/bin/bash
# Decision-tier A/B: resume CONTROL then TREATMENT from their step_40
# checkpoints and continue to 120 steps each (resume_step=-1 in the configs).
# Both arms need all 8 GPUs, so they run sequentially. Eval is run separately
# (scripts/eval_ab_decision.sh) once both finish. Fresh log names so the
# 40-step A/B logs (runs/ab_control.log, runs/ab_relaxed.log) survive.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
CFG=$ROOT/configs/rl
echo "ABDEC_START control $(date)"
bash "$ROOT/scripts/run_ab_arm.sh" "$CFG/qwen35_mt_ab_control.toml" 15 > "$ROOT/runs/ab_control_dec.log" 2>&1
echo "ABDEC_DONE control $(date)"
echo "ABDEC_START relaxed $(date)"
bash "$ROOT/scripts/run_ab_arm.sh" "$CFG/qwen35_mt_ab_relaxed.toml" 15 > "$ROOT/runs/ab_relaxed_dec.log" 2>&1
echo "ABDEC_DONE relaxed $(date)"
echo "ABDEC_ALL_DONE $(date)"
