#!/usr/bin/env bash
# Round-10 RL launcher: cross-group marginal diversity, on the r9 recipe.
#
#   setsid bash scripts/run_rl_prop_r10.sh &     # log: runs/rl_prop_r10.log
#   bash scripts/run_rl_prop_r10.sh --stop
#
# A copy of run_rl_prop_r9.sh with the r10 config and three env changes. Run it
# standalone -- there is no chain script, the SFT init already exists (r10 uses
# the SAME init as r9 so r10-vs-r9 isolates the reward change).
#
# WHAT THIS RUN CHANGES vs r9 (full rationale in the config header):
#   + global_diversity = 1.0   run-wide marginal credit 1/(1+k) for a structure
#   - novelty additive -> 0    saturated at 0.978; its stability GATE is kept
#   ~ MATRL_REP_MEMORY_GATE=0  cross-group repeats no longer ALSO gate stability
#                              (they were priced three times over)
# Net: 8 active reward terms, same as r9; stability stays dominant at 40% of
# total weight (r9: 42%), diversity 35% (r9: 26%).
#
# GPU split unchanged from r9/r6: 0-2 trainer, 3-6 inference, 7 reward +
# band-gap head co-located (the head is ~1 GB and loads FIRST so equflashv2's
# capacity probe sizes its batcher around it).
#
# RUNS ON A SIBLING HOST. Two things that are per-host and MUST NOT be shared:
#   * MLIP_RUN_DIR. runs/mlip-servers/*.pid lives on /share and is visible to
#     every sibling, so a --stop there kills ANOTHER host's reward servers.
#     Scoped by hostname below.
#   * MATRL_GLOBAL_DIV_DB. See the note at the export.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
CFG=$REPO/configs/rl/qwen35_mt_prop_r10.toml
RUNDIR=$REPO/runs/rl/qwen35_mt_prop_r10
LOG=$REPO/runs/rl_prop_r10.log
PGID=$REPO/runs/.rl_prop_r10_pgid
HOST=$(hostname -s)
cd "$REPO"
say(){ echo "[rl-prop-r10] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

# Per-host, so --stop here never touches a sibling's reward servers.
export MLIP_RUN_DIR=$REPO/runs/mlip-servers-$HOST

# The run-wide diversity registry. On TMPFS, deliberately:
#   * NOT /share: it is a SQLite file taking concurrent writes from 8 env-worker
#     processes, and SQLite's locking over a network filesystem (Ceph here) is
#     exactly the configuration its own docs warn about. /dev/shm has 189 G.
#   * NOT /local: CLAUDE.md -- chronically full and evicted.
#   * Per-host and per-run, so a sibling running r10 cannot silently share one
#     history with this host (which would corrupt both runs' reward signal).
# CONSEQUENCE, worth knowing: tmpfs does not survive a reboot, and the registry
# is not checkpointed. If the run crashes and resumes, global history restarts
# from empty, so structures already generated look fresh again and the term is
# temporarily weak. r9 restarted 0 times but the 9B lineage restarted 7, so this
# is a real scenario -- it degrades the signal, it does not corrupt it.
export MATRL_GLOBAL_DIV_DB=/dev/shm/matrl_global_div_r10_${HOST}.sqlite
# Cross-group repeats are priced ONCE, by global_diversity. The memory itself
# stays on so propose_structure's in-episode "this repeats a recent proposal"
# feedback (RepetitionMemory.peek, round 4) keeps working -- that is what makes
# duplicate-avoidance learnable rather than merely punished.
export MATRL_REP_MEMORY_GATE=0

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; }
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true
  say "stopped (registry left at $MATRL_GLOBAL_DIV_DB)"; exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# See run_rl_prop_r9.sh: the r8+ SFT corpora put ALL teacher reasoning in the
# native thinking channel, so the env's per-turn XML nudge would demand a format
# the cold start trains the student NOT to emit.
export MATRL_XML_REASONING=0

# --- preflight -------------------------------------------------------------
[ -f "$CFG" ] || fail "missing $CFG"
INIT=$(grep -m1 '^name = "/share' "$CFG" | sed 's/.*= *"//; s/"$//')
[ -d "$INIT" ] || fail "init checkpoint missing: $INIT"
[ -f "$INIT/preprocessor_config.json" ] || fail "init checkpoint lacks vLLM processor configs: $INIT"
grep -q '^preserve_thinking_between_tool_calls = true' "$CFG" \
  || fail "$CFG must set preserve_thinking_between_tool_calls = true for this init"
# Same init as r9: that is the whole point of the comparison, so assert it.
R9_INIT=$(grep -m1 '^name = "/share' "$REPO/configs/rl/qwen35_mt_prop_r9.toml" | sed 's/.*= *"//; s/"$//')
[ "$INIT" = "$R9_INIT" ] || fail "init differs from r9 ($INIT vs $R9_INIT) — r10-vs-r9 would not isolate the reward change"
for t in mp20_train_bandgap mp20_train_bulk mp20_val_bandgap mp20_val_bulk; do
  [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet"
done
proto=$(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS}/{RELAX_FMAX}")')
[ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1 (the SFT traces embed 20/0.1 tool results)"
[ -d "$RUNDIR" ] && fail "$RUNDIR exists — move it first"

# The r10 config passes global_diversity, which build_rubric rejects with
# ValueError if the code predates it. Check the weight is KNOWN before spending
# five minutes warming reward servers.
.venv/bin/python - <<'PY' || fail "this checkout predates the r10 reward terms (matrl/rubrics/global_diversity.py)"
from matrl.rubrics.builder import PHASE1_WEIGHTS
import sys
sys.exit(0 if "global_diversity" in PHASE1_WEIGHTS else 1)
PY

# Registry canary. The whole point of the SQLite store is that it is shared
# ACROSS PROCESSES -- num_workers = 8 is what fragmented RepetitionMemory. A
# per-process fallback still returns plausible numbers, so this must be checked
# by actually forking, exactly as the reward canary checks for a finite energy
# rather than HTTP 200.
rm -f "$MATRL_GLOBAL_DIV_DB" "$MATRL_GLOBAL_DIV_DB"-wal "$MATRL_GLOBAL_DIV_DB"-shm
CANARY=$(.venv/bin/python - <<'PY'
import asyncio, os, subprocess, sys
prog = (
    "import asyncio,sys,json;"
    "sys.path.insert(0,'/share/edc/home/aamayuelasfernandez/mat-rl');"
    "from pymatgen.core import Lattice, Structure;"
    "import matrl.rubrics.global_diversity as gd;"
    "s=Structure(Lattice.cubic(4.2),['Na','Cl'],[[0,0,0],[0.5,0.5,0.5]]);"
    "print(asyncio.run(gd.global_diversity_reward([{'structure':s}]))[0])"
)
exe = "/share/edc/home/aamayuelasfernandez/mat-rl/.venv/bin/python"
out = []
for _ in range(2):
    r = subprocess.run([exe, "-c", prog], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        print("ERR", r.stderr[-300:].replace("\n", " ")); sys.exit(1)
    out.append(float(r.stdout.strip().splitlines()[-1]))
print(f"{out[0]:.3f} {out[1]:.3f}")
PY
) || fail "registry canary crashed"
set -- $CANARY
[ "${1:-}" = "1.000" ] && [ "${2:-}" = "0.500" ] \
  || fail "registry is NOT shared across processes (got '$CANARY', expected '1.000 0.500') — MATRL_GLOBAL_DIV_DB=$MATRL_GLOBAL_DIV_DB unusable; the diversity term would fragment 8 ways"
rm -f "$MATRL_GLOBAL_DIV_DB" "$MATRL_GLOBAL_DIV_DB"-wal "$MATRL_GLOBAL_DIV_DB"-shm
say "registry canary OK (fresh 1.000, repeat 0.500 across processes)"

(cd "$PRIME" && "$UV" run --no-sync rl @ "$CFG" --dry-run >/dev/null 2>&1) \
  || fail "config --dry-run failed: cd $PRIME && $UV run --no-sync rl @ $CFG --dry-run"
say "preflight: init $(basename "$INIT") (same as r9), reward $proto, --dry-run OK, registry $MATRL_GLOBAL_DIV_DB"

# --- servers on GPU 7 ------------------------------------------------------
BASE_PORT=8300 bash scripts/run_reward_replicas.sh --replicas 1 --gpus 7 --with-bandgap 7 \
  || fail "reward/band-gap servers failed to start"
export MATRL_MLIP_PORT=8300
export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap
curl -sf --max-time 10 http://127.0.0.1:8306/health >/dev/null || fail "band-gap server unhealthy"
say "servers up: reward :8300, band-gap :8306 (both GPU 7), pidfiles in $MLIP_RUN_DIR"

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

# EVERY env var the rollout workers need, in ONE place. Both the smoke run and
# the full run source this: an env var added to one and not the other is the
# classic way a reward change silently does not take effect in the real run.
# MATRL_GLOBAL_DIV_DB and MATRL_REP_MEMORY_GATE are the r10 additions.
rl_env() {
  echo "HF_HOME=$HF_HOME \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
MATRL_MLIP_SCORE_URL=$MATRL_MLIP_SCORE_URL \
MATRL_MLIP_RELAX_URL=$MATRL_MLIP_RELAX_URL \
MATRL_MLIP_EXPECT_BACKEND=equflashv2 \
MATRL_BAND_GAP_URL=$MATRL_BAND_GAP_URL \
MATRL_XML_REASONING=0 \
MATRL_GLOBAL_DIV_DB=$MATRL_GLOBAL_DIV_DB \
MATRL_REP_MEMORY_GATE=$MATRL_REP_MEMORY_GATE \
MP_API_KEY=$MP_API_KEY"
}

# --- smoke test (RL_SKIP_SMOKE=1 to bypass) --------------------------------
# r10 changes the reward, which is the part a --dry-run cannot exercise: the
# rubric is only assembled once an env worker scores a real group. 4 steps in a
# throwaway dir proves global_diversity is registered, the registry takes
# concurrent writes from 8 workers under load, and rewards still move.
if [ "${RL_SKIP_SMOKE:-0}" != "1" ]; then
  SMOKE_CFG=$REPO/configs/rl/.qwen35_mt_prop_r10_smoke.generated.toml
  SMOKE_DIR=$REPO/runs/rl/qwen35_mt_prop_r10_smoke
  SMOKE_DB=/dev/shm/matrl_global_div_r10_${HOST}_smoke.sqlite
  .venv/bin/python - "$CFG" "$SMOKE_CFG" <<'PYEOF'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s, n1 = re.subn(r'(?m)^max_steps = \d+', 'max_steps = 4', s, count=1)
s, n2 = re.subn(r'(?m)^interval = \d+', 'interval = 2', s, count=1)
s, n3 = re.subn(r'(?m)^(output_dir = ".*?)(")', r'\1_smoke\2', s, count=1)
assert n1 == n2 == n3 == 1, (n1, n2, n3)
open(dst, "w").write("# GENERATED smoke config — do not edit; see run_rl_prop_r10.sh\n" + s)
PYEOF
  [ -s "$SMOKE_CFG" ] || fail "could not generate smoke config"
  rm -rf "$SMOKE_DIR"; rm -f "$SMOKE_DB" "$SMOKE_DB"-wal "$SMOKE_DB"-shm
  say "SMOKE: 4 steps -> $SMOKE_DIR (log runs/rl_prop_r10_smoke.log)"
  ( cd $PRIME && timeout 10800 env CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
      $(rl_env | sed "s|MATRL_GLOBAL_DIV_DB=[^ ]*|MATRL_GLOBAL_DIV_DB=$SMOKE_DB|") \
      $UV run --no-sync rl @ "$SMOKE_CFG" > $REPO/runs/rl_prop_r10_smoke.log 2>&1 )
  rc=$?
  SW=$(ls -d "$SMOKE_DIR"/weights/step_* 2>/dev/null | sort -V | tail -1)
  if [ -z "$SW" ]; then
    say "SMOKE FAILED rc=$rc — no weights written; inspect runs/rl_prop_r10_smoke.log"
    say "smoke run dir kept for debugging: $SMOKE_DIR"
    exit 1
  fi
  # The smoke run must have EXERCISED the new term, not merely survived it. If
  # the registry stayed empty the term was never called and the full run would
  # train r9's reward under r10's name.
  ROWS=$(.venv/bin/python - "$SMOKE_DB" <<'PY'
import sqlite3, sys
try:
    c = sqlite3.connect(sys.argv[1])
    print(c.execute("SELECT COUNT(*), COALESCE(SUM(n),0) FROM seen_structures").fetchone()[0])
except Exception:
    print(0)
PY
)
  [ "${ROWS:-0}" -gt 0 ] || fail "SMOKE: registry $SMOKE_DB is EMPTY after 4 steps — global_diversity never scored anything; do not start the full run"
  say "SMOKE PASSED (rc=$rc, last weights $(basename "$SW"), registry rows $ROWS) — starting the full run"
  rm -rf "$SMOKE_DIR"; rm -f "$SMOKE_DB" "$SMOKE_DB"-wal "$SMOKE_DB"-shm
fi

say "launching: $(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9) steps, batch $(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9), init $INIT"
say "reward: +global_diversity 1.0, novelty additive 0, REP_MEMORY_GATE=0"

setsid bash -c "cd $PRIME && CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 \
  $(rl_env) \
  $UV run --no-sync rl @ $CFG > $REPO/runs/rl_prop_r10_train.log 2>&1" &
echo $! > "$PGID"
say "RL launched (pgid $(cat $PGID)) -> runs/rl_prop_r10_train.log"

# prime-rl's RL trainer does not write the processor configs vLLM demands for
# Qwen3.5, so every checkpoint is unservable until they are copied in, and the
# failure surfaces as a vLLM loader error about the model class rather than a
# missing file. Do it as checkpoints appear so the eval never has to.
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
# Snapshot the registry next to the run: it is the record of what the diversity
# term actually saw, and it lives on tmpfs.
if [ -f "$MATRL_GLOBAL_DIV_DB" ] && [ -d "$RUNDIR" ]; then
  cp "$MATRL_GLOBAL_DIV_DB" "$RUNDIR/global_diversity.sqlite" 2>/dev/null \
    && say "registry snapshot -> $RUNDIR/global_diversity.sqlite"
fi
[ -n "$W" ] || { say "RL_PROP_R10_FAILED no weights"; exit 1; }
say "RL_PROP_R10_DONE last_weights=$W"
