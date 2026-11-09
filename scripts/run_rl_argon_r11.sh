#!/usr/bin/env bash
# Round-11 RL launcher: Gemini-4-Argon cold start -> property RL, 4B or 9B arm.
#
#   bash scripts/run_rl_argon_r11.sh 4b          # configs/rl/qwen35_mt_argon_prop_r11.toml
#   bash scripts/run_rl_argon_r11.sh 9b          # configs/rl/qwen35_9b_mt_argon_prop_r11.toml
#   bash scripts/run_rl_argon_r11.sh 4b-plain    # ablation: r11 4B minus history / shared-discovery
#                                                # feedback / group diversity (qwen35_mt_argon_prop_r11_plain.toml)
#   bash scripts/run_rl_argon_r11.sh <arm> --stop
#   RL_SKIP_SMOKE=1 ...                           # skip the 4-step smoke
#   RL_PREFLIGHT_LAX=1 ...                        # warn instead of fail on disk/RAM
#
# Descends from scripts/run_rl_9b_prop.sh (preflight, reward fleet, canaries,
# component check, smoke, pgid, processor-config copier) with the round-11 adds:
#
#   * orb-mpa SECOND OPINION on GPU 7 (port 8301), started FIRST so equflashv2's
#     startup capacity probe sizes its batcher around it and the band-gap head.
#     Exported as MATRL_MLIP2_SCORE_URL; the stability reward then uses the
#     worse of the two hull energies (matrl/rubrics/stability.py, round 11).
#   * MATRL_SUN_TIER=1: S.U.N. bonuses pay 1.0 at e<=0, 0.5 at 0<e<0.1.
#   * scripts/rl_memguard.sh is STARTED (r10 and 9B v2 were both killed by the
#     host OOM killer with the guard unwired).
#   * band-gap head runs under run_reward_replicas.sh's restart-on-poison wrapper.
#
# GPUs: 0-6 RL (4 train + 3 infer per the config), 7 reward fleet.
# Logs: runs/rl_<TAG>.log (this script), _smoke.log, _train.log; TAG = argon_r11_<arm>.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
ARM="${1:?arm: 4b | 9b}"; shift || true
case "$ARM" in
  4b) CFG=$REPO/configs/rl/qwen35_mt_argon_prop_r11.toml;    HF_MODEL=Qwen3.5-4B ;;
  9b) CFG=$REPO/configs/rl/qwen35_9b_mt_argon_prop_r11.toml; HF_MODEL=Qwen3.5-9B ;;
  4b-plain) CFG=$REPO/configs/rl/qwen35_mt_argon_prop_r11_plain.toml; HF_MODEL=Qwen3.5-4B ;;
  *) echo "unknown arm '$ARM' (want 4b | 9b | 4b-plain)" >&2; exit 1 ;;
esac
# Plain-RL ablation: switch off the three RL additions (see the config header).
# Defaults (=1) reproduce r11 exactly for the 4b / 9b arms.
if [ "$ARM" = 4b-plain ]; then PLAIN=0; else PLAIN=1; fi
export MATRL_REP_MEMORY=$PLAIN MATRL_DUP_FEEDBACK=$PLAIN MATRL_GROUP_DEDUP=$PLAIN
RL_TAG="argon_r11_${ARM}"
RUNDIR=$(grep -m1 '^output_dir = ' "$CFG" | sed 's/.*= *"//; s/"$//')
LOG=$REPO/runs/rl_${RL_TAG}.log
PGID=$REPO/runs/.rl_${RL_TAG}_pgid
RL_GPUS=0,1,2,3,4,5,6
REWARD_GPU=7
MLIP2_PORT=8301     # run_mlip_servers.sh's canonical orb-mpa port
cd "$REPO"
say(){ echo "[rl-argon-r11-$ARM] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

stop_fleet(){
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true   # also pkills every local_mlip_server (incl. orb-mpa)
  bash scripts/run_mlip_servers.sh --stop >/dev/null 2>&1 || true
}
if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 5; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; }
  pkill -f "rl_memguard.sh $RL_TAG" 2>/dev/null || true
  stop_fleet
  say "stopped"; exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_TIMEOUT=3600
export TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=3600
export TORCH_NCCL_TRACE_BUFFER_SIZE=0
export MATRL_XML_REASONING=0
export MATRL_REFDB_CACHE_SIZE=32
# ---- round-11 reward flags (see matrl/rubrics/stability.py) -------------------
export MATRL_SUN_TIER=1
export MATRL_MLIP2_SCORE_URL=http://127.0.0.1:$MLIP2_PORT/score
export MATRL_MLIP2_EXPECT_BACKEND=orb-mpa

# ---- preflight ----------------------------------------------------------------
[ -f "$CFG" ] || fail "missing $CFG"
[ -n "$RUNDIR" ] || fail "no output_dir in $CFG"
INIT=$(grep -m1 '^name = "/share' "$CFG" | sed 's/.*= *"//; s/"$//')
[ -d "$INIT" ] || fail "init checkpoint missing: $INIT (SFT not finished? see runs/sft_scale_argon-${ARM}.log)"
[ -f "$INIT/preprocessor_config.json" ] || fail "init checkpoint lacks vLLM processor configs: $INIT"
grep -q '^preserve_thinking_between_tool_calls = true' "$CFG" \
  || fail "$CFG must set preserve_thinking_between_tool_calls = true for an Argon init"
grep -q '^max_completion_tokens = 4096' "$CFG" && grep -q '^seq_len = 40960' "$CFG" \
  || fail "$CFG must keep max_completion_tokens 4096 / seq_len 40960 (Argon episodes: p99 turn 2911, p99 episode 29.6k tokens)"
for t in mp20_train_bandgap mp20_train_bulk mp20_val_bandgap mp20_val_bulk; do
  [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet"
done
proto=$(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS}/{RELAX_FMAX}")')
[ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1 (the SFT traces embed 20/0.1 tool results)"
.venv/bin/python - <<'PY' || fail "matrl.rubrics.stability lacks the round-11 hooks (_sun_tier / _second_opinion)"
import os
os.environ["MATRL_SUN_TIER"] = "1"
from matrl.rubrics import stability as s
assert s._sun_tier(0.0) == 1.0 and s._sun_tier(0.05) == 0.5 and s._sun_tier(0.1) == 0.0
assert callable(s._second_opinion)
PY
if [ "$ARM" = 4b-plain ]; then
  grep -q 'group_diversity = 0.0' "$CFG" || fail "$CFG must set group_diversity = 0.0 for the plain arm"
  .venv/bin/python - <<'PY' || fail "plain-RL flags not honoured by matrl (MATRL_REP_MEMORY / MATRL_GROUP_DEDUP)"
from matrl.rubrics import stability as s
assert s._repetition_memory() is None and not s._group_dedup_on()
PY
fi
[ -d "$RUNDIR" ] && fail "$RUNDIR exists — move it first"
(cd "$PRIME" && "$UV" run --no-sync rl @ "$CFG" --dry-run >/dev/null 2>&1) \
  || fail "config --dry-run failed: cd $PRIME && $UV run --no-sync rl @ $CFG --dry-run"
disk_free_gb=$(df -BG --output=avail /share/edc | tail -1 | tr -dc 0-9)
ram_avail_gb=$(free -g | awk '/^Mem:/{print $7}')
need_ram=$([ "$ARM" = 9b ] && echo 240 || echo 150)
if [ "$disk_free_gb" -lt 1000 ] || [ "$ram_avail_gb" -lt "$need_ram" ]; then
  msg="resources: /share/edc ${disk_free_gb}G free (need 1000), host RAM ${ram_avail_gb}G available (need $need_ram)"
  [ "${RL_PREFLIGHT_LAX:-0}" = 1 ] && say "WARN $msg" || fail "$msg"
fi
busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2>=2000{printf "%s ", $1}')
[ -z "$busy" ] || fail "GPUs busy: [$busy] — this run needs all 8"
say "preflight OK: arm $ARM, init $(basename "$INIT"), reward $proto, round-11 hooks present, --dry-run OK, disk ${disk_free_gb}G, RAM ${ram_avail_gb}G"

# ---- reward fleet on GPU 7: orb-mpa FIRST, then band-gap + equflashv2 ------------
stop_fleet
bash scripts/run_mlip_servers.sh --backends orb-mpa --gpus $REWARD_GPU >> "$LOG" 2>&1 \
  || fail "orb-mpa second-opinion server failed to start (runs/mlip-servers/orb-mpa.log)"
BASE_PORT=8300 bash scripts/run_reward_replicas.sh --replicas 1 --gpus $REWARD_GPU --with-bandgap $REWARD_GPU >> "$LOG" 2>&1 \
  || fail "reward/band-gap servers failed to start"
export MATRL_MLIP_PORT=8300
export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap
curl -sf --max-time 10 http://127.0.0.1:8306/health >/dev/null || fail "band-gap server unhealthy"
curl -sf --max-time 10 http://127.0.0.1:$MLIP2_PORT/health >/dev/null || fail "orb-mpa server unhealthy"
say "servers up on GPU $REWARD_GPU: equflashv2 :8300, orb-mpa :$MLIP2_PORT, band-gap :8306"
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
bash scripts/check_reward_components.sh | tee -a "$LOG"
bash scripts/check_reward_components.sh --quiet \
  || fail "reward components degraded (includes the orb-mpa second opinion) — a run started now would train on a partial signal"
say "all reward components verified computing"

# ---- host-RAM guard --------------------------------------------------------------
pkill -f "rl_memguard.sh $RL_TAG" 2>/dev/null || true
MEMGUARD_LAUNCHER=scripts/run_rl_argon_r11.sh setsid nohup bash scripts/rl_memguard.sh "$RL_TAG" >/dev/null 2>&1 &
say "memguard started (runs/memguard_${RL_TAG}.log)"

RL_ENV="CUDA_VISIBLE_DEVICES=$RL_GPUS HF_HOME=$HF_HOME PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  NCCL_TIMEOUT=$NCCL_TIMEOUT TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC=$TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC TORCH_NCCL_TRACE_BUFFER_SIZE=0 \
  MATRL_MLIP_PORT=$MATRL_MLIP_PORT MATRL_MLIP_SCORE_URL=$MATRL_MLIP_SCORE_URL MATRL_MLIP_RELAX_URL=$MATRL_MLIP_RELAX_URL \
  MATRL_MLIP_EXPECT_BACKEND=equflashv2 MATRL_BAND_GAP_URL=$MATRL_BAND_GAP_URL \
  MATRL_MLIP2_SCORE_URL=$MATRL_MLIP2_SCORE_URL MATRL_MLIP2_EXPECT_BACKEND=$MATRL_MLIP2_EXPECT_BACKEND MATRL_SUN_TIER=1 \
  MATRL_REP_MEMORY=$MATRL_REP_MEMORY MATRL_DUP_FEEDBACK=$MATRL_DUP_FEEDBACK MATRL_GROUP_DEDUP=$MATRL_GROUP_DEDUP \
  MATRL_XML_REASONING=0 MATRL_REFDB_CACHE_SIZE=$MATRL_REFDB_CACHE_SIZE MP_API_KEY=$MP_API_KEY"

# ---- smoke: 4 steps into a throwaway dir -------------------------------------------
if [ "${RL_SKIP_SMOKE:-0}" != "1" ]; then
  SMOKE_CFG=$REPO/configs/rl/.$(basename "$CFG" .toml)_smoke.generated.toml
  SMOKE_DIR=${RUNDIR}_smoke
  .venv/bin/python - "$CFG" "$SMOKE_CFG" <<'PYEOF'
import re, sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s, n1 = re.subn(r'(?m)^max_steps = \d+', 'max_steps = 4', s, count=1)
s, n2 = re.subn(r'(?m)^interval = \d+', 'interval = 2', s, count=1)
s, n3 = re.subn(r'(?m)^(output_dir = ".*?)(")', r'\1_smoke\2', s, count=1)
assert n1 == n2 == n3 == 1, (n1, n2, n3)
open(dst, "w").write("# GENERATED smoke config — do not edit; see run_rl_argon_r11.sh\n" + s)
PYEOF
  [ -s "$SMOKE_CFG" ] || fail "could not generate smoke config"
  rm -rf "$SMOKE_DIR"
  say "SMOKE: 4 steps -> $SMOKE_DIR (log runs/rl_${RL_TAG}_smoke.log)"
  ( cd $PRIME && timeout 14400 env $RL_ENV $UV run --no-sync rl @ "$SMOKE_CFG" > $REPO/runs/rl_${RL_TAG}_smoke.log 2>&1 )
  rc=$?
  SW=$(ls -d "$SMOKE_DIR"/weights/step_* 2>/dev/null | sort -V | tail -1)
  if [ -z "$SW" ]; then
    say "SMOKE FAILED rc=$rc — no weights written; inspect runs/rl_${RL_TAG}_smoke.log (kept: $SMOKE_DIR)"
    grep -m3 -iE "out of memory|Traceback|Error" $REPO/runs/rl_${RL_TAG}_smoke.log | tee -a "$LOG"
    pkill -f "rl_memguard.sh $RL_TAG" 2>/dev/null || true
    exit 1
  fi
  smoke_trunc=$(grep -oE "Truncation [0-9.]+%" $REPO/runs/rl_${RL_TAG}_smoke.log | tail -1)
  smoke_mem=$(grep -oE "Peak Mem\. [0-9.]+ GiB" $REPO/runs/rl_${RL_TAG}_smoke.log | tail -1)
  say "SMOKE PASSED (rc=$rc, last weights $(basename "$SW"), ${smoke_trunc:-trunc ?}, ${smoke_mem:-mem ?}) — cleaning up and starting the full run"
  rm -rf "$SMOKE_DIR"
fi

# ---- full run --------------------------------------------------------------------
say "launching: $(grep -m1 '^max_steps' "$CFG" | tr -dc 0-9) steps, batch $(grep -m1 '^batch_size' "$CFG" | tr -dc 0-9), init $INIT"
setsid bash -c "cd $PRIME && env $RL_ENV $UV run --no-sync rl @ $CFG > $REPO/runs/rl_${RL_TAG}_train.log 2>&1" &
echo $! > "$PGID"
say "RL launched (pgid $(cat $PGID)) -> runs/rl_${RL_TAG}_train.log"
# Copy vLLM processor configs into each new weights dir so checkpoints are
# servable for eval without a manual step.
setsid bash -c '
  SNAP=$(ls -d /share/edc/home/aamayuelasfernandez/HUGGINGFACE/hub/models--Qwen--'"$HF_MODEL"'/snapshots/*/ 2>/dev/null | head -1)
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
pkill -f "rl_memguard.sh $RL_TAG" 2>/dev/null || true
[ -n "$W" ] || { say "RL_ARGON_R11_${ARM}_FAILED no weights"; exit 1; }
say "RL_ARGON_R11_${ARM}_DONE last_weights=$W"
