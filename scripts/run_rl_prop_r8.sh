#!/usr/bin/env bash
# Round-8 property-conditioned RL launcher (r7 task definitions, r8 SFT init).
#
#   setsid bash scripts/run_rl_prop_r8.sh &     # log: runs/rl_prop_r8.log
#   bash scripts/run_rl_prop_r8.sh --stop
#
# Normally you do NOT run this directly — scripts/run_r8_chain.sh runs the r8
# SFT first, pins this config's init to whatever checkpoint that produced, and
# then calls this script. Run it standalone only to (re)start RL from an SFT
# checkpoint that already exists.
#
# GPU split (same as r6): 0-2 trainer, 3-6 inference, 7 reward + band-gap head
# co-located (the head is ~1 GB; it loads FIRST so equflashv2's capacity probe
# sizes its batcher around it).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
CFG=$REPO/configs/rl/qwen35_mt_prop_r8.toml
RUNDIR=$REPO/runs/rl/qwen35_mt_prop_r8
LOG=$REPO/runs/rl_prop_r8.log
PGID=$REPO/runs/.rl_prop_r8_pgid
cd "$REPO"
say(){ echo "[rl-prop-r8] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; }
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true
  say "stopped"; exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# The r8+ SFT corpora relocate ALL teacher reasoning into the native thinking
# channel (convert_rollouts_to_sft.py _relocate_reasoning): the student's
# visible content contains NO <reasoning> XML. The env's per-turn XML nudge
# (default on) would demand exactly the format the cold start trains the
# student NOT to emit — a train/rollout mismatch. Keep it off for this
# lineage; the student reasons in its <think> channel instead.
export MATRL_XML_REASONING=0

# --- preflight -------------------------------------------------------------
[ -f "$CFG" ] || fail "missing $CFG"
INIT=$(grep -m1 '^name = "/share' "$CFG" | sed 's/.*= *"//; s/"$//')
[ -d "$INIT" ] || fail "init checkpoint missing: $INIT (run the SFT first: scripts/run_sft_r8.sh)"
# vLLM needs processor configs prime-rl's SFT trainer does not write; the SFT
# script copies them in at the end. Missing = the SFT was killed before that.
[ -f "$INIT/preprocessor_config.json" ] || fail "init checkpoint lacks vLLM processor configs: $INIT"
# The r8 init trains the native thinking channel — the renderer must be told
# to keep those blocks across the tool cycle, or every turn drops them.
grep -q '^preserve_thinking_between_tool_calls = true' "$CFG" \
  || fail "$CFG must set preserve_thinking_between_tool_calls = true for an r8 init"
# BOTH splits: the env builds a train dataset AND an eval dataset (eval_split
# defaults to "val"), and property modes apply to both.
for t in mp20_train_bandgap mp20_train_bulk mp20_val_bandgap mp20_val_bulk; do
  [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet"
done
proto=$(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS}/{RELAX_FMAX}")')
[ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1 (the SFT traces embed 20/0.1 tool results)"
[ -d "$RUNDIR" ] && fail "$RUNDIR exists — move it first"
# Full-config validation without launching anything (docs: "Missing --dry-run
# before SLURM" pitfall — same idea here, catch config errors before the
# reward servers spend 5 minutes warming up).
(cd "$PRIME" && "$UV" run --no-sync rl @ "$CFG" --dry-run >/dev/null 2>&1) \
  || fail "config --dry-run failed: cd $PRIME && $UV run --no-sync rl @ $CFG --dry-run"
say "preflight: init $(basename "$INIT"), reward $proto, target tables present, --dry-run OK"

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

say "launching: $(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9) steps, batch $(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9), init $INIT"

setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
  HF_HOME=$HF_HOME PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  MATRL_MLIP_SCORE_URL=$MATRL_MLIP_SCORE_URL \
  MATRL_MLIP_RELAX_URL=$MATRL_MLIP_RELAX_URL \
  MATRL_MLIP_EXPECT_BACKEND=equflashv2 \
  MATRL_BAND_GAP_URL=$MATRL_BAND_GAP_URL \
  MATRL_XML_REASONING=0 \
  MP_API_KEY=$MP_API_KEY \
  $UV run --no-sync rl @ $CFG > $REPO/runs/rl_prop_r8_train.log 2>&1" &
echo $! > "$PGID"
say "RL launched (pgid $(cat $PGID)) -> runs/rl_prop_r8_train.log"

# prime-rl's RL trainer, like its SFT trainer, does not write the processor
# configs vLLM demands for Qwen3.5 — so every RL checkpoint is unservable
# until they are copied in, and the failure surfaces as a vLLM loader error
# about the model class rather than a missing file. Do it in the background as
# checkpoints appear, so the eval never has to.
setsid bash -c '
  SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
  [ -n "$SNAP" ] || exit 0
  while kill -0 '"$(cat $PGID)"' 2>/dev/null; do
    for W in '"$RUNDIR"'/weights/step_*; do
      [ -d "$W" ] && [ ! -f "$W/preprocessor_config.json" ] && \
        cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$W/" 2>/dev/null
    done
    sleep 300
  done' >/dev/null 2>&1 &

wait "$(cat $PGID)" 2>/dev/null
rc=$?
W=$(ls -d "$RUNDIR"/weights/step_* 2>/dev/null | sort -V | tail -1)
say "RL exited rc=$rc, last weights: ${W:-NONE}"
[ -n "$W" ] || { say "RL_PROP_R8_FAILED no weights"; exit 1; }
say "RL_PROP_R8_DONE last_weights=$W"
