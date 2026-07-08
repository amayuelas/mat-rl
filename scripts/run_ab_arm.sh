#!/bin/bash
# Launch one A/B RL arm via prime-rl. Usage: run_ab_arm.sh <config.toml> [relax_steps]
# Scoring (CHGNet relax + MACE) runs on cuda:7; train/infer on 0-6.
set -uo pipefail
CFG="$1"; RELAX_STEPS="${2:-15}"
UPG=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export MACE_DEVICE=cuda:7 CHGNET_DEVICE=cuda:7
export MATRL_RELAX_STEPS="$RELAX_STEPS"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$UPG"
exec /share/edc/home/aamayuelasfernandez/.uv-latest/uv run --no-sync rl @ "$CFG"
