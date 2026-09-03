#!/usr/bin/env bash
# Wait for an arm's smoke run to finish, decide from its numbers, and launch
# the full run only if it passed.
#
#   setsid bash scripts/gate_sft_scale.sh 9b &
#
# Pass criteria — all three, checked against the smoke log:
#   1. no "CUDA out of memory" and no traceback
#   2. all 3 smoke steps completed
#   3. peak memory <= MAX_PCT (default 92%) of the card
# r9 sustained 84.5% for a full 423-step run, so 92% is the "it fits but has
# no room for a long-tail sequence" line, not a comfort threshold.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
ARM="${1:?usage: gate_sft_scale.sh <9b|27b>}"
MAX_PCT="${MAX_PCT:-92}"
SMOKE=$REPO/runs/sft_scale_${ARM}_smoke.log
GATE=$REPO/runs/sft_scale_${ARM}_gate.log
say(){ echo "[gate-$ARM] $(date '+%F %T') $*" | tee -a "$GATE"; }

# Watch for BOTH outcomes, and for the process simply being gone. On
# 2026-09-03 the 27B smoke died with "Trainer failed with exit code 1", which
# matched none of the original patterns, so this loop span for three hours
# while the run had already failed. Belt and braces now: match the failure
# strings, and independently give up once no trainer process is alive and the
# log has stopped growing.
say "waiting for smoke to finish: $SMOKE"
stale=0; last_size=-1
while true; do
  if grep -qaE "trainer finished|CUDA out of memory|Traceback|Error executing job|Trainer failed|ChildFailedError|FATAL" "$SMOKE" 2>/dev/null; then
    break
  fi
  size=$(stat -c %s "$SMOKE" 2>/dev/null || echo 0)
  if ! pgrep -f "prime_rl.trainer.sft" > /dev/null 2>&1 && [ "$size" = "$last_size" ]; then
    stale=$((stale + 1))
    if [ "$stale" -ge 3 ]; then
      say "FAIL: no trainer process alive and $SMOKE stopped growing — smoke died without a recognized marker. Last lines:"
      tail -30 "$SMOKE" | sed 's/\x1b\[[0-9;]*m//g' | tee -a "$GATE"
      exit 1
    fi
  else
    stale=0
  fi
  last_size=$size
  sleep 30
done

clean(){ sed 's/\x1b\[[0-9;]*m//g' "$SMOKE"; }

if clean | grep -qa "CUDA out of memory"; then
  say "FAIL: smoke OOMed. Lower max_inflight_activations to 1, or raise cp, before retrying."
  exit 1
fi
if clean | grep -qaE "Traceback|Trainer failed|ChildFailedError"; then
  say "FAIL: smoke raised. Last lines:"; clean | tail -25 | tee -a "$GATE"
  # torchrun tees only rank 0; the rank that actually died logs elsewhere.
  # Surface it, or the real error stays invisible (this is how the renderer
  # ValueError hid on 2026-09-03 — rank 6 raised, rank 0 said nothing).
  for f in $(find "$REPO/runs/sft/.smoke_"* -path "*attempt_0*" -name "stdout.log" 2>/dev/null); do
    if grep -qaE "Error|Exception" "$f"; then
      say "  root cause in $f:"
      grep -aE "Error|Exception|raise " "$f" | tail -5 | cut -c1-300 | tee -a "$GATE"
      break
    fi
  done
  exit 1
fi
steps=$(clean | grep -caE "Step [0-9]+ \|")
if [ "$steps" -lt 3 ]; then
  say "FAIL: only $steps/3 smoke steps completed. Last lines:"; clean | tail -25 | tee -a "$GATE"
  exit 1
fi

# "Peak Mem. 33.4/39.5 GiB (84.5%)" -> 84.5
pct=$(clean | grep -oaE "Peak Mem\. [0-9.]+/[0-9.]+ GiB \([0-9.]+%\)" | tail -1 \
        | grep -oE "\([0-9.]+%\)" | tr -dc '0-9.')
say "smoke passed $steps/3 steps, peak memory ${pct:-unknown}% (limit ${MAX_PCT}%)"
clean | grep -aE "Step [0-9]+ \|" | cut -c1-210 | tail -4 | tee -a "$GATE"

if [ -n "$pct" ] && awk -v p="$pct" -v m="$MAX_PCT" 'BEGIN{exit !(p > m)}'; then
  say "FAIL: peak ${pct}% exceeds ${MAX_PCT}% — not launching. Raise cp or shallow the offload pipeline."
  exit 1
fi

# The smoke's "trainer finished" line lands BEFORE its torchrun exits — the
# final weight checkpoint (a full gather of the model to /share) takes tens of
# seconds, and the ranks hold their GPU memory throughout. Launching straight
# away makes run_sft_scale.sh's preflight see 8 busy GPUs and refuse, which is
# exactly what happened on the first attempt (2026-09-03 04:31:30). Wait for
# the cards to actually come back before handing off.
say "smoke done — waiting for the smoke's GPUs to be released"
for _ in $(seq 1 120); do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
          | awk '$1 >= 2000' | wc -l)
  [ "$busy" -eq 0 ] && break
  sleep 10
done
if [ "${busy:-1}" -ne 0 ]; then
  say "FAIL: smoke GPUs still busy after 20 min — not launching"
  exit 1
fi
say "GPUs free"

say "GATE PASSED — launching full run"
exec bash "$REPO/scripts/run_sft_scale.sh" "$ARM"
