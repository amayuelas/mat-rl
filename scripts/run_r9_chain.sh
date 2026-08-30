#!/usr/bin/env bash
# Round-8 chain: MT cold-start SFT -> property-conditioned RL from that SFT.
#
#   setsid bash scripts/run_r9_chain.sh &        # log: runs/r9_chain.log
#   bash scripts/run_r9_chain.sh --check         # preflight only, launch nothing
#   bash scripts/run_r9_chain.sh --stop          # stop whichever stage is live
#
# STAGES (override to resume mid-chain, e.g. STAGES=rl to skip a finished SFT):
#   STAGES="sft rl"
#
# Stage 1  scripts/run_sft_r9.sh        8 GPUs, ~561 steps, log runs/sft_r9_mt.log
# Stage 2  scripts/run_rl_prop_r9.sh    GPU 0-6 train/infer + 7 reward,
#                                       log runs/rl_prop_r9_train.log
#
# Between them this script rewrites configs/rl/qwen35_mt_prop_r9.toml's
# [model].name to the LAST checkpoint the SFT actually wrote — so a
# plateau-killed SFT still chains from its newest weights rather than from a
# step_561 that never existed.
#
# PROCESS ISOLATION: both stage scripts setsid their trainers, so killing THIS
# wrapper does not kill a running SFT or RL (that is what --stop is for). Do
# not run it in the foreground of something that may be interrupted.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
SFT_CFG=$REPO/configs/sft/qwen35_mt_r9_cold_start.toml
RL_CFG=$REPO/configs/rl/qwen35_mt_prop_r9.toml
SFT_RUN=$REPO/runs/sft/qwen35_mt_r9
RL_RUN=$REPO/runs/rl/qwen35_mt_prop_r9
DATASET=$REPO/datasets/matrl_sft_mt_r9/train.jsonl
LOG=$REPO/runs/r9_chain.log
HF_HOME_DIR=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
cd "$REPO"
say(){ echo "[r9-chain] $(date '+%F %T') $*" | tee -a "$LOG"; }
fail(){ say "FATAL $*"; exit 1; }

if [ "${1:-}" = "--stop" ]; then
  bash scripts/run_rl_prop_r9.sh --stop >/dev/null 2>&1 || true
  bash scripts/run_sft_r9.sh --stop     >/dev/null 2>&1 || true
  say "stopped both stages"; exit 0
fi

last_weights(){ ls -d "$1"/weights/step_* 2>/dev/null | sort -V | tail -1; }

# --- joint preflight: fail before burning ~hours of SFT on a broken RL leg ---
preflight(){
  [ -s "$DATASET" ] || fail "missing $DATASET — run: bash scripts/run_sft_r9.sh --prepare"
  rows=$(wc -l < "$DATASET")
  want=$(( ( (rows + 7) / 8 ) * 3 ))
  have=$(grep -m1 '^max_steps' "$SFT_CFG" | tr -dc 0-9)
  [ "$want" = "$have" ] || fail "SFT max_steps=$have but $rows rows need $want — rerun --prepare"
  [ -f "$RL_CFG" ] || fail "missing $RL_CFG"
  grep -q '^preserve_thinking_between_tool_calls = true' "$RL_CFG" \
    || fail "$RL_CFG must keep the native thinking channel across tool calls"
  grep -q "$SFT_RUN" "$RL_CFG" \
    || fail "$RL_CFG init does not point into $SFT_RUN — the chain would train RL off the wrong SFT"
  for t in mp20_train_bandgap mp20_train_bulk mp20_val_bandgap mp20_val_bulk; do
    [ -f "data/property_targets/$t.parquet" ] || fail "missing data/property_targets/$t.parquet (RL stage needs it)"
  done
  proto=$(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS}/{RELAX_FMAX}")') \
    || fail "could not import matrl.rubrics.stability"
  [ "$proto" = "20/0.1" ] || fail "reward protocol is $proto, expected 20/0.1"
  [ -n "$(ls -d "$HF_HOME_DIR"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)" ] \
    || fail "no Qwen3.5-4B snapshot under $HF_HOME_DIR/hub — vLLM processor configs come from it"
  say "preflight OK: $rows rows / $have SFT steps, RL cfg + property tables + reward protocol $proto"
}
preflight
[ "${1:-}" = "--check" ] && { say "--check only, nothing launched"; exit 0; }

wait_gpus_free(){  # $1 = how many must be under 2 GiB, $2 = timeout seconds, $3 = optional GPU list to restrict to
  local need=$1 deadline=$((SECONDS+$2)) sel="${3:-}" free
  while :; do
    if [ -n "$sel" ]; then
      free=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$sel" | awk '$1 < 2000' | wc -l)
    else
      free=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 < 2000' | wc -l)
    fi
    [ "$free" -ge "$need" ] && { say "$free GPUs free${sel:+ among [$sel]}"; return 0; }
    [ "$SECONDS" -lt "$deadline" ] || { say "only $free/$need GPUs free${sel:+ among [$sel]} after $2s"; return 1; }
    sleep 30
  done
}
SFT_GPUS="${SFT_GPUS:-0,1,2,3}"
export SFT_GPUS

STAGES="${STAGES:-sft rl}"
say "chain starting, stages: $STAGES"

for stage in $STAGES; do
case "$stage" in

sft)
  [ -d "$SFT_RUN" ] && fail "$SFT_RUN exists — move it first or run with STAGES=rl"
  # The SFT wants all 8 GPUs; a reward server left over from an earlier run
  # squats GPU 7 and fails its preflight.
  bash scripts/run_reward_replicas.sh --stop >/dev/null 2>&1 || true
  wait_gpus_free 4 3600 "$SFT_GPUS" || fail "SFT needs GPUs [$SFT_GPUS] free (waited 1h after stopping the reward servers)"
  say "stage 1/2: SFT -> runs/sft_r9_mt.log"
  bash scripts/run_sft_r9.sh
  W=$(last_weights "$SFT_RUN")
  [ -n "$W" ] || fail "SFT left no weights under $SFT_RUN — chain aborted (see runs/sft_r9_mt.log)"
  say "SFT done, last weights: $W"
  ;;

rl)
  W=$(last_weights "$SFT_RUN")
  [ -n "$W" ] || fail "no SFT weights under $SFT_RUN to start RL from"
  # prime-rl's SFT trainer does not write the processor configs vLLM needs for
  # Qwen3.5; run_sft_r9.sh copies them in on exit, but a killed run may not
  # have. Do it here too — RL's preflight hard-fails without them.
  SNAP=$(ls -d "$HF_HOME_DIR"/hub/models--Qwen--Qwen3.5-4B/snapshots/*/ 2>/dev/null | head -1)
  [ -f "$W/preprocessor_config.json" ] || {
    cp "$SNAP"preprocessor_config.json "$SNAP"video_preprocessor_config.json "$W/" 2>/dev/null \
      && say "copied vLLM processor configs into $W" \
      || fail "could not write vLLM processor configs into $W"
  }
  # Pin the RL init to what the SFT actually produced.
  .venv/bin/python - "$RL_CFG" "$W" <<'PY' | tee -a "$LOG"
import re, sys
cfg, w = sys.argv[1], sys.argv[2]
s = open(cfg).read()
s2, n = re.subn(r'(\[model\]\n(?:#[^\n]*\n)*name = ")[^"]*(")',
                lambda m: m.group(1) + w + m.group(2), s, count=1)
if n == 0:
    sys.exit(f"no [model].name match in {cfg}")
open(cfg, "w").write(s2)
print(f"[r9-chain] {cfg}: model.name -> {w}")
PY
  [ "${PIPESTATUS[0]}" = "0" ] || fail "could not pin RL init"
  [ -d "$RL_RUN" ] && fail "$RL_RUN exists — move it first"
  # SFT teardown releases 8 GPUs; RL needs 7 for train/infer + 1 for reward.
  # RL still needs 8 (3 train + 4 infer + 1 reward); the other tenant holds
  # 4-7 — wait up to 24h rather than abort a finished SFT.
  wait_gpus_free 8 86400 || fail "RL needs 8 free GPUs (waited 24h)"
  say "stage 2/2: RL from $W -> runs/rl_prop_r9_train.log"
  bash scripts/run_rl_prop_r9.sh
  R=$(last_weights "$RL_RUN")
  [ -n "$R" ] || fail "RL left no weights under $RL_RUN"
  say "RL done, last weights: $R"
  ;;

*) fail "unknown stage: $stage" ;;
esac
done
say "R9_CHAIN_DONE"
