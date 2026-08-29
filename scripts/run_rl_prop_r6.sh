#!/usr/bin/env bash
# Round-6 property-conditioned RL launcher.
#
#   setsid bash scripts/run_rl_prop_r6.sh &     # log: runs/rl_prop_r6.log
#   bash scripts/run_rl_prop_r6.sh --stop
#
# GPU split: 0-2 trainer, 3-6 inference, 7 reward + band-gap head co-located
# (the head is ~1 GB; it loads FIRST so equflashv2's capacity probe sizes its
# batcher around it).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
CFG=$REPO/configs/rl/qwen35_mt_prop_r6.toml
LOG=$REPO/runs/rl_prop_r6.log
PGID=$REPO/runs/.rl_prop_r6_pgid
cd "$REPO"
say(){ echo "[rl-prop-r6] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; }
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true
  say "stopped"; exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# --- preflight -------------------------------------------------------------
[ -f "$CFG" ] || fail "missing $CFG"
INIT=$(grep -m1 '^name = "/share' "$CFG" | sed 's/.*= *"//; s/"$//')
[ -d "$INIT" ] || fail "init checkpoint missing: $INIT"
[ -f "$INIT/preprocessor_config.json" ] || fail "init checkpoint lacks vLLM processor configs: $INIT"
# BOTH splits: the env builds a train dataset AND an eval dataset (eval_split
# defaults to "val"), and property modes apply to both. Checking only the
# train tables let the first launch get all the way through server startup
# before dying on mp20_val_bulk.parquet.
for t in mp20_train_bandgap mp20_train_bulk mp20_val_bandgap mp20_val_bulk; do
  [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet — property prompts need it (build with scripts/enrich_*.py --split ${t#mp20_} )"
done
proto=$(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS}/{RELAX_FMAX}")')
[ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1 (the SFT traces embed 20/0.1 tool results)"
say "preflight: init $(basename "$INIT"), reward $proto, target tables present"

# --- servers on GPU 7 ------------------------------------------------------
BASE_PORT=8300 bash scripts/run_reward_replicas.sh --replicas 1 --gpus 7 --with-bandgap 7 \
  || fail "reward/band-gap servers failed to start"
export MATRL_MLIP_PORT=8300
export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap
curl -sf --max-time 10 http://127.0.0.1:8306/health >/dev/null || fail "band-gap server unhealthy"
say "servers up: reward :8300, band-gap :8306 (both GPU 7)"

# canary: a FINITE relaxed energy, not merely HTTP 200
.venv/bin/python - <<'PY' || fail "reward server returned no finite energy"
import json, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:8300/relax", data=b, headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
raise SystemExit(0 if (e is not None and e == e) else 1)
PY
say "reward canary OK"

[ -d "runs/rl/qwen35_mt_prop_r6" ] && fail "runs/rl/qwen35_mt_prop_r6 exists — move it first"
say "launching: $(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9) steps, batch $(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9)"

setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
  HF_HOME=$HF_HOME PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  MATRL_MLIP_SCORE_URL=$MATRL_MLIP_SCORE_URL \
  MATRL_MLIP_RELAX_URL=$MATRL_MLIP_RELAX_URL \
  MATRL_MLIP_EXPECT_BACKEND=equflashv2 \
  MATRL_BAND_GAP_URL=$MATRL_BAND_GAP_URL \
  MP_API_KEY=$MP_API_KEY \
  $UV run --no-sync rl @ $CFG > $REPO/runs/rl_prop_r6_train.log 2>&1" &
echo $! > "$PGID"
say "RL launched (pgid $(cat $PGID)) -> runs/rl_prop_r6_train.log"

# prime-rl's RL trainer, like its SFT trainer, does not write the processor
# configs vLLM demands for Qwen3.5 — so every RL checkpoint is unservable
# until they are copied in, and the failure surfaces as a vLLM loader error
# about the model class rather than a missing file. Do it in the background as
# checkpoints appear, so the eval never has to.
setsid bash -c '
  SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
  [ -n "$SNAP" ] || exit 0
  while kill -0 '"$(cat $PGID)"' 2>/dev/null; do
    for W in '"$REPO"'/runs/rl/qwen35_mt_prop_r6/weights/step_*; do
      [ -d "$W" ] && [ ! -f "$W/preprocessor_config.json" ] &&         cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$W/" 2>/dev/null
    done
    sleep 300
  done' >/dev/null 2>&1 &
