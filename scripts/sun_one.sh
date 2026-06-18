#!/bin/bash
# Compute S.U.N. for a single eval condition (one spec), raw or relaxed,
# writing the FINAL json to OUT. Designed to run many in parallel (one per
# condition) across cores. Usage: sun_one.sh <spec> <raw|relax> <out.json>
set -euo pipefail
SPEC="$1"; MODE="$2"; OUT="$3"
cd /share/edc/home/aamayuelasfernandez/mat-rl
source .venv/bin/activate
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
# Cap per-process virtual memory at 64 GB. Normal usage is a few GB; a structure
# that blows up during CHGNet scoring/relax (e.g. a cell that expands into a
# pathological geometry mid-relaxation) then hits a *catchable* MemoryError
# instead of triggering the OS OOM-killer (which SIGKILLs the whole job, and can
# take down innocent concurrent jobs as the largest process).
ulimit -v 67108864 2>/dev/null || true
FLAG=""; [ "$MODE" = "relax" ] && FLAG="--relax"
python scripts/sun_from_eval.py $FLAG "$SPEC" > "${OUT}.stdout" 2> "${OUT}.stderr"
python3 -c "import json; t=open('${OUT}.stdout').read(); j=t.split('=== FINAL ===')[-1].strip(); json.loads(j); open('${OUT}','w').write(j)"
echo "SUN_DONE $OUT"
