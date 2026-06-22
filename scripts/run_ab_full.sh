#!/bin/bash
# Full A/B: run CONTROL (v6 single-point reward) then TREATMENT (relaxed+
# ensemble), 40 steps each from sft270, sequentially (each needs all GPUs).
# Eval is done separately once both finish. Logs to runs/ab_<arm>.log.
set -uo pipefail
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
CFG=$ROOT/configs/rl
echo "AB_START control $(date)"
bash "$ROOT/scripts/run_ab_arm.sh" "$CFG/qwen35_mt_ab_control.toml" 15 > "$ROOT/runs/ab_control.log" 2>&1
echo "AB_DONE control $(date)"
echo "AB_START relaxed $(date)"
bash "$ROOT/scripts/run_ab_arm.sh" "$CFG/qwen35_mt_ab_relaxed.toml" 15 > "$ROOT/runs/ab_relaxed.log" 2>&1
echo "AB_DONE relaxed $(date)"
echo "AB_ALL_DONE"
