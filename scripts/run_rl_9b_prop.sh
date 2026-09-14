#!/usr/bin/env bash
# 9B property-conditioned RL — the model-scale arm of the r9 RL recipe.
#
#   setsid bash scripts/run_rl_9b_prop.sh &     # log: runs/rl_9b_prop.log
#   bash scripts/run_rl_9b_prop.sh --stop
#   RL_SKIP_SMOKE=1 setsid bash scripts/run_rl_9b_prop.sh &   # skip the 4-step gate
#
# Same task definitions, reward and batch shape as run_rl_prop_r9.sh (4B); the
# init is the 9B cold start (runs/sft/qwen35_9b_mt/weights/step_420) and the
# trainer uses optimizer-only CPU offload at seq_len 24576. See
# configs/rl/qwen35_9b_mt_prop.toml for why both differ from the 4B run.
#
# GPU split (2026-09-06): 0-3 trainer (dp=1 x cp=4), 4-5 inference, 7 reward +
# band-gap head co-located. GPU 6 is held by another tenant and is excluded.
# (the head is ~1 GB and loads FIRST so equflashv2's capacity probe sizes its
# batcher around it).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
# RL_CFG (repo-relative) / RL_TAG select another arm, e.g. the v2 retrain:
#   RL_CFG=configs/rl/qwen35_9b_mt_prop_v2.toml RL_TAG=9b_prop_v2 setsid bash scripts/run_rl_9b_prop.sh &
# Defaults reproduce the original arm exactly (same config, run dir, log names).
RL_TAG="${RL_TAG:-9b_prop}"
CFG=$REPO/${RL_CFG:-configs/rl/qwen35_9b_mt_prop.toml}
# Run dir = the config's own output_dir, so a new config can never write into an old run.
RUNDIR=$(grep -m1 '^output_dir = ' "$CFG" 2>/dev/null | sed 's/.*= *"//; s/"$//')
LOG=$REPO/runs/rl_${RL_TAG}.log
PGID=$REPO/runs/.rl_${RL_TAG}_pgid
cd "$REPO"
say(){ echo "[rl-9b-prop] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; }
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true
  say "stopped"; exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# NCCL timeouts, raised deliberately. The 2026-09-06 crash was vLLM's
# data-parallel replicas idling ~35 min while the trainer caught up, long
# enough for a collective to time out and take ApiServer_2 down with it
# ("died with exit code None"). The cp=1/dp=5 rebalance should remove those
# idles, but this makes a slow step degrade into slowness instead of a dead
# run — the failure mode that has cost this arm two restarts.
export NCCL_TIMEOUT=3600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
export TORCH_NCCL_TRACE_BUFFER_SIZE=0
# The r8+ SFT corpora relocate ALL teacher reasoning into the native thinking
# channel (convert_rollouts_to_sft.py _relocate_reasoning): the student's
# visible content contains NO <reasoning> XML. The env's per-turn XML nudge
# (default on) would demand exactly the format the cold start trains the
# student NOT to emit — a train/rollout mismatch. Keep it off for this
# lineage; the student reasons in its <think> channel instead.
export MATRL_XML_REASONING=0
# ReferenceDB LRU: 32 keys (default 256 measured at 1-2.5 GB/worker of growth)
export MATRL_REFDB_CACHE_SIZE=32

# --- preflight -------------------------------------------------------------
[ -f "$CFG" ] || fail "missing $CFG"
[ -n "$RUNDIR" ] || fail "no output_dir in $CFG"
INIT=$(grep -m1 '^name = "/share' "$CFG" | sed 's/.*= *"//; s/"$//')
[ -d "$INIT" ] || fail "init checkpoint missing: $INIT (run the SFT first: scripts/run_sft_scale.sh 9b)"
# vLLM needs processor configs prime-rl's SFT trainer does not write; the SFT
# script copies them in at the end. Missing = the SFT was killed before that.
[ -f "$INIT/preprocessor_config.json" ] || fail "init checkpoint lacks vLLM processor configs: $INIT"
# The r8 init trains the native thinking channel — the renderer must be told
# to keep those blocks across the tool cycle, or every turn drops them.
grep -q '^preserve_thinking_between_tool_calls = true' "$CFG" \
  || fail "$CFG must set preserve_thinking_between_tool_calls = true for an r9 init"
# BOTH splits: the env builds a train dataset AND an eval dataset (eval_split
# defaults to "val"), and property modes apply to both.
for t in mp20_train_bandgap mp20_train_bulk mp20_val_bandgap mp20_val_bulk; do
  [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet"
done
proto=$(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS}/{RELAX_FMAX}")')
[ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1 (the SFT traces embed 20/0.1 tool results)"
# RESUME=<step> continues an existing run from a checkpoint instead of
# refusing on a dirty output dir. Used after the 2026-09-06 env-server death:
# the run had 35 good steps and a step_30 checkpoint, so restarting from
# scratch would have thrown away ~10h for nothing.
if [ -n "${RESUME:-}" ]; then
  [ -d "$RUNDIR/checkpoints/step_$RESUME" ] || fail "no checkpoint step_$RESUME in $RUNDIR"
  say "RESUMING from step $RESUME (skipping the clean-dir check)"
else
  [ -d "$RUNDIR" ] && fail "$RUNDIR exists — move it first"
fi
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

# Every reward component must actually COMPUTE, not merely answer /health.
# Both of this project's silent-reward failures (atomistics missing from the
# prime-rl venv; the band-gap head OOMing behind a healthy /health) would
# have been caught here in seconds instead of after a full run.
bash scripts/check_reward_components.sh | tee -a "$LOG"
if ! bash scripts/check_reward_components.sh --quiet; then
  fail "reward components degraded — see above; a run started now would train on a partial signal"
fi
say "all reward components verified computing"

# --- smoke test (RL_SKIP_SMOKE=1 to bypass) --------------------------------
# The r9 recipe changes a lot at once vs the last RL that actually ran (r6):
# batch 16->128 rollouts, group 8->16, pre-batch zero_advantage, ckpt
# retention, MATRL_XML_REASONING=0, an r9 SFT init that emits native <think>,
# and preserve_thinking_between_tool_calls at rollout time. Before committing
# to 200 steps, run the SAME config for 4 steps in a throwaway output dir and
# require it to write weights. Catches config rejects, OOM, env/reward
# wiring, and batch assembly — in ~1-2h instead of overnight.
if [ "${RL_SKIP_SMOKE:-0}" != "1" ]; then
  SMOKE_CFG=$REPO/configs/rl/.$(basename "$CFG" .toml)_smoke.generated.toml
  SMOKE_DIR=${RUNDIR}_smoke   # the generator below appends _smoke to output_dir
  .venv/bin/python - "$CFG" "$SMOKE_CFG" <<'PYEOF'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s, n1 = re.subn(r'(?m)^max_steps = \d+', 'max_steps = 4', s, count=1)
s, n2 = re.subn(r'(?m)^interval = \d+', 'interval = 2', s, count=1)
s, n3 = re.subn(r'(?m)^(output_dir = ".*?)(")', r'\1_smoke\2', s, count=1)
assert n1 == n2 == n3 == 1, (n1, n2, n3)
open(dst, "w").write("# GENERATED smoke config — do not edit; see run_rl_9b_prop.sh\n" + s)
PYEOF
  [ -s "$SMOKE_CFG" ] || fail "could not generate smoke config"
  rm -rf "$SMOKE_DIR"
  say "SMOKE: 4 steps -> $SMOKE_DIR (log runs/rl_${RL_TAG}_smoke.log)"
  ( cd $PRIME && timeout 10800 env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
      HF_HOME=$HF_HOME PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      MATRL_MLIP_SCORE_URL=$MATRL_MLIP_SCORE_URL \
      MATRL_MLIP_RELAX_URL=$MATRL_MLIP_RELAX_URL \
      MATRL_MLIP_EXPECT_BACKEND=equflashv2 \
      MATRL_BAND_GAP_URL=$MATRL_BAND_GAP_URL \
      MATRL_XML_REASONING=0 \
      MP_API_KEY=$MP_API_KEY \
      $UV run --no-sync rl @ "$SMOKE_CFG" > $REPO/runs/rl_${RL_TAG}_smoke.log 2>&1 )
  rc=$?
  SW=$(ls -d "$SMOKE_DIR"/weights/step_* 2>/dev/null | sort -V | tail -1)
  if [ -z "$SW" ]; then
    say "SMOKE FAILED rc=$rc — no weights written; inspect runs/rl_${RL_TAG}_smoke.log"
    say "smoke run dir kept for debugging: $SMOKE_DIR"
    exit 1
  fi
  say "SMOKE PASSED (rc=$rc, last weights $(basename "$SW")) — cleaning up and starting the full run"
  rm -rf "$SMOKE_DIR"
fi

say "launching: $(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9) steps, batch $(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9), init $INIT"

setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
  HF_HOME=$HF_HOME PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  MATRL_MLIP_SCORE_URL=$MATRL_MLIP_SCORE_URL \
  MATRL_MLIP_RELAX_URL=$MATRL_MLIP_RELAX_URL \
  MATRL_MLIP_EXPECT_BACKEND=equflashv2 \
  MATRL_BAND_GAP_URL=$MATRL_BAND_GAP_URL \
  MATRL_XML_REASONING=0 \
  MP_API_KEY=$MP_API_KEY \
  $UV run --no-sync rl @ $CFG > $REPO/runs/rl_${RL_TAG}_train.log 2>&1" &
echo $! > "$PGID"
say "RL launched (pgid $(cat $PGID)) -> runs/rl_${RL_TAG}_train.log"

# prime-rl's RL trainer, like its SFT trainer, does not write the processor
# configs vLLM demands for Qwen3.5 — so every RL checkpoint is unservable
# until they are copied in, and the failure surfaces as a vLLM loader error
# about the model class rather than a missing file. Do it in the background as
# checkpoints appear, so the eval never has to.
setsid bash -c '
  SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--Qwen3.5-9B/snapshots/*/ 2>/dev/null | head -1)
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
[ -n "$W" ] || { say "RL_PROP_R9_FAILED no weights"; exit 1; }
say "RL_PROP_R9_DONE last_weights=$W"
