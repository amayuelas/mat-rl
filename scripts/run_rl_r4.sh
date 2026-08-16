#!/usr/bin/env bash
# Round-4 RL: wait for the box to clear, then train ST and MT in sequence.
#
#   setsid bash scripts/run_rl_r4.sh &      # log: runs/rl_r4.log
#   bash scripts/run_rl_r4.sh --status
#   bash scripts/run_rl_r4.sh --stop
#
# Sequential, not parallel: each lineage wants num_train_gpus 3 + num_infer_gpus
# 4 = 7 GPUs, and the equflashv2 reward server needs the 8th to itself. The r3
# header is explicit that co-locating vLLM with the reward server OOMs the
# REWARD server, which corrupts whatever it is scoring rather than just failing.
#
# GPU 7 is reward-only. ST/MT take 0-6.
#
# THROUGHPUT: one reward server suffices now. Batched relax measured 2026-08-07
# at ~245 structures/min end-to-end (was 21/min serialized), so an ST step of
# 512 rollouts x ~1 relax costs ~2 min rather than ~24. Do NOT pin
# MATRL_EQUFLASHV2_MAX_MEMORY_SCALER on other hardware — the probe sizes the
# batch, and our 55164.5 caps it at 39 structures on a 40GB A100.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
UV=/share/edc/home/aamayuelasfernandez/.uv-latest/uv
LOG=$REPO/runs/rl_r4.log
PGIDS=$REPO/runs/.rl_r4_pgids
cd "$REPO"
say(){ echo "[rl-r4] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGIDS" ] || { echo "nothing recorded"; exit 0; }
  while read -r pg l; do kill -- "-$pg" 2>/dev/null && echo "stopped $l"; done < "$PGIDS"
  sleep 5; while read -r pg l; do kill -9 -- "-$pg" 2>/dev/null; done < "$PGIDS"
  rm -f "$PGIDS"; exit 0
fi
if [ "${1:-}" = "--status" ]; then
  for L in st mt; do
    f=runs/rl_r4_${L}.log
    [ -f "$f" ] && echo "  $L: $(tr '\r' '\n' < "$f" | grep -aoE 'Step [0-9]+[^|]*\| Loss [0-9.-]+' | tail -1)" || echo "  $L: not started"
  done
  exit 0
fi

# ---- preflight -------------------------------------------------------------
fail(){ say "PREFLIGHT FAIL: $*"; exit 1; }
say "=== preflight ==="
hb=$(.venv/bin/python -c "
from verifiers.serve.server.env_router import EnvRouter
r=EnvRouter.__new__(EnvRouter); EnvRouter.__init__(r,'x'); print(int(r.worker_heartbeat_timeout))" 2>/dev/null)
[ "${hb:-0}" -ge 300 ] || fail "verifiers worker_heartbeat_timeout=${hb:-?}s — MT rollouts will be killed mid-episode, silently"
proto=$(.venv/bin/python -c "from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f'{RELAX_STEPS}/{RELAX_FMAX}')")
[ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1 — the SFT traces embed 20/0.1 tool results"
[ -f data/2023-02-07-ppd-mp.pkl.gz ] || fail "missing frozen MP phase diagram"
for L in st mt; do
  W=$(ls -d runs/sft/qwen35_${L}_r4/weights/step_* 2>/dev/null | awk -F'step_' '{print $2"\t"$0}'|sort -n|tail -1|cut -f2)
  [ -f "$W/config.json" ] || fail "no usable $L checkpoint"
done
say "  heartbeat ${hb}s, reward $proto, checkpoints present"

# ---- wait for the box to clear --------------------------------------------
say "waiting for GPUs 0-6 to clear (gurusha's ray workers hold 2,3)"
while :; do
  busy=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits \
         | awk -F', ' '$1 < 7 && $2 > 2000 {print $1}' | tr '\n' ',' | sed 's/,$//')
  [ -z "$busy" ] && break
  sleep 300
done
say "GPUs 0-6 clear"

# ---- reward server on GPU 7 -----------------------------------------------
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt
export MATRL_MLIP_SERVER_RELAX_MAX_BATCH="${MATRL_MLIP_SERVER_RELAX_MAX_BATCH:-512}"
export MATRL_MLIP_SERVER_RELAX_QUEUE_CAPACITY="${MATRL_MLIP_SERVER_RELAX_QUEUE_CAPACITY:-512}"
if ! curl -sf --max-time 5 http://127.0.0.1:8300/health >/dev/null 2>&1; then
  say "starting equflashv2 reward server on GPU 7"
  CUDA_VISIBLE_DEVICES=7 setsid nohup .mlip-envs/equflashv2/bin/python \
    scripts/local_mlip_server.py --backend equflashv2 --port 8300 --host 127.0.0.1 --device cuda \
    > runs/mlip-servers/equflashv2-rl.log 2>&1 &
  deadline=$((SECONDS+900))
  until curl -sf --max-time 10 http://127.0.0.1:8300/health >/dev/null 2>&1; do
    [ "$SECONDS" -lt "$deadline" ] || fail "reward server not healthy in 900s"
    sleep 10
  done
fi
# finite energy, not merely HTTP 200 — a poisoned server returns 200 with nulls
.venv/bin/python - <<'PY' || fail "reward server canary failed (poisoned?)"
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b=json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
r=json.load(urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:8300/relax",data=b,headers={"Content-Type":"application/json"}),timeout=300))
e=(r.get("energies_ev") or [None])[0]
sys.exit(0 if (e is not None and e==e) else 1)
PY
say "reward server canary OK"
source scripts/r3_reward_env.sh
export MATRL_MLIP_RELAX_INFLIGHT="${MATRL_MLIP_RELAX_INFLIGHT:-4}"
say "relax in-flight per replica: $MATRL_MLIP_RELAX_INFLIGHT"

# guard the reward server for the whole run: a CUDA device-side assert poisons
# the process while still answering 200, which would train on garbage rewards
# Match the SCRIPT INVOCATION, not the bare word: `pgrep -f poison_guard`
# also matches any monitor/tail whose command line mentions poison_guard.log,
# which would silently skip starting the guard and train unprotected.
if pgrep -f 'bash scripts/poison_guard\.sh' >/dev/null 2>&1; then
  say "poison guard already running"
else
  setsid bash scripts/poison_guard.sh > /dev/null 2>&1 &
  sleep 3
  if pgrep -f 'bash scripts/poison_guard\.sh' >/dev/null 2>&1; then
    say "poison guard started (reward :8300 -> GPU 7 on restart)"
  else
    say "WARNING poison guard failed to start — reward corruption will be silent"
  fi
fi

: > "$PGIDS"
setsid bash -c "cd $REPO && source scripts/r3_reward_env.sh && \
  MATRL_MLIP_RELAX_INFLIGHT=$MATRL_MLIP_RELAX_INFLIGHT \
  bash scripts/_rl_train_one.sh st && \
  MATRL_MLIP_RELAX_INFLIGHT=$MATRL_MLIP_RELAX_INFLIGHT \
  bash scripts/_rl_train_one.sh mt" >> "$LOG" 2>&1 &
echo "$! rl-chain" >> "$PGIDS"
say "ST then MT queued (pgid $!)"
wait
say "RL_R4_DONE"
