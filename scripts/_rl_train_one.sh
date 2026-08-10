#!/usr/bin/env bash
# Train ONE RL lineage. Called by run_rl_r4.sh; not meant to be run directly.
#
#   _rl_train_one.sh <st|mt>
#
# Separate file rather than an inlined `bash -c` function: inlining under double
# quotes expands $L in the PARENT shell, which silently produced a config path
# of qwen35__r4_cold_start.toml during the SFT run and failed instantly.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/rl_r4.log
#   _rl_train_one.sh <st|mt> [config.toml]
# A second argument reruns a lineage under a different config (e.g. the MT
# seq_len rerun). Everything downstream is derived from that config's
# output_dir, so a rerun never writes into the original run's directory.
L="${1:?lineage}"
CFG="${2:-$REPO/configs/rl/qwen35_${L}_honest_r4.toml}"
cd "$REPO"
RUNDIR=$(grep -m1 '^output_dir' "$CFG" | sed 's/.*= *"//; s/"[[:space:]]*$//')
[ -n "$RUNDIR" ] || { echo "[rl-r4:$L] FATAL no output_dir in $CFG" >> "$LOG"; exit 1; }
TAG=$(basename "$RUNDIR")
if [ -n "${2:-}" ]; then RUNLOG="$REPO/runs/rl_${TAG}.log"; else RUNLOG="$REPO/runs/rl_r4_${L}.log"; fi
say(){ echo "[rl-r4:$L] $(date '+%F %T') $*" >> "$LOG"; }

[ -f "$CFG" ] || { say "FATAL missing $CFG"; exit 1; }

# Re-canary immediately before committing hours of GPU time: the reward server
# may have been poisoned by the PREVIOUS lineage's run.
.venv/bin/python - <<'PY' || { say "FATAL reward server unhealthy at start"; exit 1; }
import json, os, sys, urllib.request
from pymatgen.core import Lattice, Structure
url = os.environ.get("MATRL_MLIP_RELAX_URL", "http://127.0.0.1:8300/relax")
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    url, data=b, headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
sys.exit(0 if (e is not None and e == e) else 1)
PY

say "starting on GPUs 0-6 | $(grep -m1 'max_steps' "$CFG") | init $(grep -m1 '^name = "/share' "$CFG" | grep -oE 'step_[0-9]+')"
say "reward relax: $(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS} steps / fmax {RELAX_FMAX}")')"
say "relax in-flight: ${MATRL_MLIP_RELAX_INFLIGHT:-32}"

( cd "$PRIME" && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
    HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE \
    MATRL_MLIP_SCORE_URL="${MATRL_MLIP_SCORE_URL:-http://127.0.0.1:8300/score}" \
    MATRL_MLIP_RELAX_URL="${MATRL_MLIP_RELAX_URL:-http://127.0.0.1:8300/relax}" \
    MATRL_MLIP_EXPECT_BACKEND=equflashv2 \
    MATRL_MLIP_RELAX_INFLIGHT="${MATRL_MLIP_RELAX_INFLIGHT:-32}" \
    "$UV" run --no-sync rl @ "$CFG" > "$RUNLOG" 2>&1 )
code=$?
say "training exited $code"
[ $code -eq 0 ] || exit $code

W=$(ls -d "$RUNDIR"/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
say "final weights: ${W:-NONE}"

# vLLM needs processor configs prime-rl does not write (Qwen3.5 is a VL-capable
# class). Without them the eval grid's vLLM server dies on load.
SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
if [ -n "$SNAP" ] && [ -n "$W" ]; then
  cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$W/" 2>/dev/null \
    && say "copied vLLM processor configs into $W"
fi
say "LINEAGE_DONE"
