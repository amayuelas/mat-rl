#!/usr/bin/env bash
# Overnight teacher eval: gemini-3.1-pro-preview, ST + MT x id/ood/uncond.
#
#   setsid bash scripts/run_gemini_overnight.sh &   # log: runs/gemini_overnight.log
#   bash scripts/run_gemini_overnight.sh --stop     # kill every group it started
#
# Chained AFTER the base eval finishes (generation AND judging), because both
# use the same equflashv2 reward servers — Gemini moves generation to the API
# but the reward path is still local and still relaxes one structure at a time.
#
# Settings match the previous full teacher runs (run_baseline_evals_r3.sh:27,
# verified against runs/eval-r3-teacher-800 metadata): n=100 r=8, MAXTOK=16384.
# The 16384 matters: reasoning tokens count against the completion cap, and a
# measured single-turn prompt burned 10,088 thinking tokens against 381 visible
# ones. The 2026-07-11 run used 4096 for MT and silently truncated.
#
# MAXCONC caps in-flight rollouts. For an API model a rate-limited rollout is a
# LOST rollout, not a slow one, so this is set conservatively.
#
# Process groups (setsid) so --stop kills whole trees: killing a bash wrapper
# leaves vf-eval + its ~9GB EnvWorkers alive, and they keep writing into the
# output tree. That cost hours on 2026-08-03.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/gemini_overnight.log
PGIDS=$REPO/runs/.gemini_pgids
MODEL=gemini-3.1-pro-preview
OUT=eval-teacher-full-800
say() { echo "[gemini] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGIDS" ] || { echo "nothing recorded"; exit 0; }
  while read -r pgid label; do kill -- "-$pgid" 2>/dev/null && echo "stopped $label"; done < "$PGIDS"
  sleep 5
  while read -r pgid label; do kill -9 -- "-$pgid" 2>/dev/null; done < "$PGIDS"
  rm -f "$PGIDS"; exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a          # GEMINI_API_KEY (run_eval_grid.sh does not source .env)
: > "$PGIDS"

# Base judging (:8300/:8301/:8302) and this run (:8310/:8311/:8312) use
# disjoint reward replicas, so no wait is needed — they run concurrently.
say "starting teacher eval (concurrent with base judging; disjoint reward servers)"

# --- cost telemetry: real billed tokens for one ST and one MT rollout --------
# Informational only (user authorized uncapped spend), but it turns "I estimate"
# into a number in the log for tomorrow morning.
.venv/bin/python - >> "$LOG" 2>&1 <<'PY' || true
import json, os, urllib.request
key = os.environ.get("GEMINI_API_KEY", "")
url = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
msg = [{"role": "user", "content": "Propose one novel stable inorganic crystal structure as a CIF."}]
body = json.dumps({"model": "gemini-3.1-pro-preview", "messages": msg, "max_tokens": 16384}).encode()
req = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {key}",
                                                      "Content-Type": "application/json"})
try:
    u = json.load(urllib.request.urlopen(req, timeout=600))["usage"]
    think = u["total_tokens"] - u["prompt_tokens"] - u["completion_tokens"]
    billed_out = u["completion_tokens"] + think
    cost = u["prompt_tokens"] / 1e6 * 2.00 + billed_out / 1e6 * 12.00
    print(f"[gemini] COST PROBE: prompt={u['prompt_tokens']} completion={u['completion_tokens']} "
          f"thinking={think} billed_out={billed_out} -> ${cost:.4f}/single-turn-rollout "
          f"(~${cost*800:.0f} per ST track of 800)")
except Exception as e:
    print(f"[gemini] cost probe failed (non-fatal): {e}")
PY

launch() {  # <label> <tracks> <reward-port>
  local label="$1" tracks="$2" rport="$3"
  setsid env N=100 R=8 MAXTOK=16384 MAXCONC=32 MATRL_MLIP_PORT="$rport" TRACKS="$tracks" \
    bash scripts/run_eval_grid.sh "$MODEL" "$OUT" gemini >> "$LOG" 2>&1 &
  echo "$! $label" >> "$PGIDS"
  say "$label -> reward :$rport (pgid $!)"
}

# One track per reward replica; Gemini needs no GPU for generation, so the
# equflashv2 servers are the only shared resource.
launch st      "st_id st_ood st_uncond" 8310
launch mt_id   "mt_id"                  8311
launch mt_ood  "mt_ood"                 8312

# mt_uncond reuses the ST replica once the ST group is done.
setsid bash -c '
  REPO=/share/edc/home/aamayuelasfernandez/mat-rl; cd "$REPO"
  set -a; . ./.env; set +a
  ST=$(awk "/ st\$/{print \$1}" runs/.gemini_pgids)
  while kill -0 -- "-$ST" 2>/dev/null; do sleep 60; done
  echo "[gemini] $(date "+%F %T") ST done — starting mt_uncond" >> runs/gemini_overnight.log
  env N=100 R=8 MAXTOK=16384 MAXCONC=32 MATRL_MLIP_PORT=8310 TRACKS=mt_uncond \
    bash scripts/run_eval_grid.sh gemini-3.1-pro-preview eval-teacher-full-800 gemini \
    >> runs/gemini_overnight.log 2>&1
' >> "$LOG" 2>&1 &
echo "$! mt_uncond" >> "$PGIDS"
say "mt_uncond queued (pgid $!)"

# --- wait for all groups, then judge ---------------------------------------
while :; do
  alive=0
  while read -r pgid label; do kill -0 -- "-$pgid" 2>/dev/null && alive=$((alive+1)); done < "$PGIDS"
  [ "$alive" -eq 0 ] && break
  sleep 120
done
say "all teacher groups exited"

for t in st_id st_ood st_uncond mt_id mt_ood mt_uncond; do
  if [ -d "runs/$OUT/$t/evals" ]; then
    say "  $t: $(find runs/$OUT/$t/evals -name results.jsonl -exec cat {} + 2>/dev/null | wc -l) rollouts"
  else
    say "  $t: MISSING"
  fi
done

say "judging teacher (reference=equflashv2, held-out=orb-mpa+eqv3)"
bash scripts/judge_eval_run.sh teacher "$OUT" >> "$LOG" 2>&1
say "GEMINI_OVERNIGHT_DONE exit=$? — see results/RESULTS.md"
