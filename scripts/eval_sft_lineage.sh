#!/usr/bin/env bash
# Evaluate one SFT lineage's tracks fully in PARALLEL — one vLLM server and one
# dedicated equflashv2 reward replica per track.
#
#   setsid bash scripts/eval_sft_lineage.sh st &
#   setsid bash scripts/eval_sft_lineage.sh mt &
#   bash scripts/eval_sft_lineage.sh <st|mt> --stop
#
# Layout (all 8 GPUs; reward fleet already up on 8300/8310/8311):
#   track 1  vLLM GPU 0 :8317   reward :8300 (GPU 5)
#   track 2  vLLM GPU 1 :8318   reward :8310 (GPU 6)
#   track 3  vLLM GPU 2 :8319   reward :8311 (GPU 7)
#   judges   orb-mpa :8301 (GPU 3)   eqv3 :8302 (GPU 4)   — idle until judging
#
# Running all three tracks concurrently on DEDICATED reward replicas is the
# whole point: measured 2026-08-04, relaxation is served one structure at a
# time, so three tracks sharing one reward server serialize behind it. Giving
# each its own replica took MT generation from ~4h to ~50min.
#
# A lineage is scored on its own turn mode only — the ST student is trained on
# single-turn traces and the MT student on multi-turn, matching
# run_sft_r3_when_ready.sh.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
L="${1:?usage: eval_sft_lineage.sh <st|mt> [--stop]}"
LOG=$REPO/runs/eval_sft_${L}.log
PGIDS=$REPO/runs/.eval_sft_${L}_pgids
OUT=eval-sft${L}-r4-800
say(){ echo "[eval-sft:$L] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${2:-}" = "--stop" ]; then
  [ -f "$PGIDS" ] || { echo "nothing recorded"; exit 0; }
  while read -r pg t; do kill -- "-$pg" 2>/dev/null && echo "stopped $t"; done < "$PGIDS"
  sleep 5; while read -r pg t; do kill -9 -- "-$pg" 2>/dev/null; done < "$PGIDS"
  rm -f "$PGIDS"; exit 0
fi

# final checkpoint — sort on the NUMERIC suffix (a plain `sort -t_ -k2` ties on
# the lineage token and silently returns an arbitrary checkpoint)
W=$(ls -d runs/sft/qwen35_${L}_r4/weights/step_* 2>/dev/null \
      | awk -F'step_' '{print $2"\t"$0}' | sort -n | tail -1 | cut -f2)
[ -n "$W" ] || { say "FATAL no weights for $L"; exit 1; }
for f in config.json preprocessor_config.json video_preprocessor_config.json tokenizer.json; do
  [ -f "$W/$f" ] || { say "FATAL $W missing $f — vLLM will not load it"; exit 1; }
done
say "model: $W"
# Stamp the protocol into the log: a silent reward/judge drift between runs is
# what makes results non-comparable, and nothing else records it.
say "reward relax: $(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS} steps / fmax {RELAX_FMAX}")')"
say "judge  relax: $(.venv/bin/python -c 'import sys; sys.path.insert(0,"scripts"); import sun_from_eval as s; print(f"{s.RELAX_STEPS} steps / fmax {s.RELAX_FMAX}")' 2>/dev/null)"

[ "$L" = st ] && TRACKS=(st_id st_ood st_uncond) || TRACKS=(mt_id mt_ood mt_uncond)
REWARD=(8300 8310 8311)
VGPU=(0 1 2)
VPORT=(8317 8318 8319)

# every reward replica must return a FINITE energy, not merely HTTP 200
for p in "${REWARD[@]}"; do
  .venv/bin/python - "$p" <<'PY' || { say "FATAL reward :$p unhealthy"; exit 1; }
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/relax", data=b,
    headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
sys.exit(0 if (e is not None and e == e) else 1)
PY
done
say "all 3 reward replicas canary OK"
[ -d "runs/$OUT" ] && { say "FATAL runs/$OUT exists — move it first"; exit 1; }
: > "$PGIDS"

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
for i in 0 1 2; do
  t="${TRACKS[$i]}"
  setsid env N=100 R=8 GPU_MEM_UTIL=0.90 MATRL_MLIP_PORT="${REWARD[$i]}" TRACKS="$t" \
    bash scripts/run_eval_grid.sh "$W" "$OUT" local "${VGPU[$i]}" "${VPORT[$i]}" >> "$LOG" 2>&1 &
  echo "$! $t" >> "$PGIDS"
  say "  $t -> vLLM GPU ${VGPU[$i]} :${VPORT[$i]}, reward :${REWARD[$i]} (pgid $!)"
done

while :; do
  alive=0
  while read -r pg t; do kill -0 -- "-$pg" 2>/dev/null && alive=$((alive+1)); done < "$PGIDS"
  [ "$alive" -eq 0 ] && break
  sleep 120
done
say "generation complete"

bad=0
for t in "${TRACKS[@]}"; do
  d="runs/$OUT/$t"
  if [ ! -d "$d/evals" ]; then say "  VERIFY FAIL $t: no evals/"; bad=1; continue; fi
  nf=$(find "$d" -name results.jsonl | wc -l)
  nr=$(find "$d" -name results.jsonl -exec cat {} + 2>/dev/null | wc -l)
  hb=$(grep -ac 'heartbeat timeout' "runs/$OUT/$t.log" 2>/dev/null)
  say "  $t: $nr rollouts, $nf file(s), heartbeat_timeouts=$hb"
  [ "$nf" -eq 1 ] || { say "  VERIFY FAIL $t: $nf results files (orphan contamination)"; bad=1; }
  [ "$nr" -ge 700 ] || { say "  VERIFY FAIL $t: only $nr/800 rollouts"; bad=1; }
done
[ "$bad" -eq 0 ] || { say "VERIFY FAILED — not judging a broken run"; exit 1; }
say "EVAL_SFT_${L}_GEN_DONE -> runs/$OUT"
