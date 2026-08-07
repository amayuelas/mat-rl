#!/usr/bin/env bash
# Collect fresh multi-turn teacher rollouts on the MP-20 TRAIN split for SFT.
#
#   setsid bash scripts/collect_mt_sft.sh &    # log: runs/collect_mt_sft.log
#   bash scripts/collect_mt_sft.sh --stop
#
# TRAIN SPLIT ONLY. `eval_split: "train"` points vf-eval's evaluation split at
# the training rows — this is the documented idiom in redo_data_collection_r3.sh.
# The evaluation grids use mp20_val; mixing the two would train the student on
# the prompts we benchmark it against. Every produced rollout records
# info.split_source, and convert step below asserts it is mp20_train.
#
# Sizing: measured yield on the Jul-29 r3 collection was 193 usable SFT rows
# from 451 rollouts (43%) — dropped on stability (139), validity (79),
# submit (21), novelty (19). 1500 rollouts therefore targets ~640 rows, against
# the 477 used by the previous MT cold-start config.
#
# Protocol must match what the student will face at RL time:
#   max_turns 10 / max_evaluations 8   (r3 env shape)
#   reward relax 20 steps / fmax 0.1   (matrl.rubrics.stability defaults)
# The embedded tool results become training data, so a protocol mismatch here
# teaches the student to expect feedback it will never see.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/collect_mt_sft.log
PGID=$REPO/runs/.collect_mt_pgid
OUT=runs/distill-mt-gemini31-r4
N="${N:-1500}"
REWARD_PORT="${REWARD_PORT:-8332}"
say(){ echo "[collect-mt] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 3; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; echo stopped; }
  exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
export MATRL_MLIP_SCORE_URL=http://127.0.0.1:$REWARD_PORT/score
export MATRL_MLIP_RELAX_URL=http://127.0.0.1:$REWARD_PORT/relax
export MATRL_MLIP_EXPECT_BACKEND=equflashv2

# preflight: reward server must return a FINITE energy, not just HTTP 200
.venv/bin/python - "$REWARD_PORT" <<'PY' || { echo "FATAL reward server unhealthy"; exit 1; }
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
say "reward server :$REWARD_PORT canary OK"
say "relax protocol: $(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS} steps / fmax {RELAX_FMAX}")')"
[ -d "$OUT" ] && { say "FATAL $OUT exists — move it first"; exit 1; }

say "collecting $N multi-turn TRAIN rollouts from gemini-3.1-pro-preview"
setsid .venv/bin/vf-eval matrl-multiturn \
  -m gemini-3.1-pro-preview \
  -b https://generativelanguage.googleapis.com/v1beta/openai \
  -k GEMINI_API_KEY \
  -n "$N" -r 1 --max-tokens 16384 -c 32 \
  --save-results --disable-tui \
  --output-dir "$OUT" \
  -a "{\"eval_split\": \"train\", \"max_eval_rows\": $N, \"formula_frac\": 0.2, \"unconditional_frac\": 0.2, \"max_turns\": 10, \"max_evaluations\": 8}" \
  >> "$LOG" 2>&1 &
echo $! > "$PGID"
say "collection pgid $(cat $PGID)"
wait "$(cat $PGID)" 2>/dev/null
say "collection exited"

n=$(find "$OUT" -name results.jsonl -exec cat {} + 2>/dev/null | wc -l)
say "collected $n rollouts"
[ "$n" -ge 100 ] || { say "FATAL only $n rollouts — not converting"; exit 1; }

# assert train-split provenance before anything becomes training data
.venv/bin/python - "$OUT" <<'PY' || exit 1
import json, glob, sys
from collections import Counter
c = Counter()
for f in glob.glob(f"{sys.argv[1]}/evals/*/*/results.jsonl"):
    for l in open(f):
        if l.strip():
            c[(json.loads(l).get("info") or {}).get("split_source")] += 1
print(f"[collect-mt] split_source: {dict(c)}")
bad = {k: v for k, v in c.items() if k and k != "mp20_train"}
if bad:
    sys.exit(f"[collect-mt] FATAL non-train rows present: {bad}")
PY
say "split provenance verified: mp20_train only"
say "COLLECT_MT_DONE -> $OUT"
