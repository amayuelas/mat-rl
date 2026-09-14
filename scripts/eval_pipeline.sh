#!/usr/bin/env bash
# LEGACY (200-step judge protocol, id/ood/uncond only). Superseded by evals/:
#   .venv/bin/python evals/run.py generate <name> --model ... --tracks ...
# Kept to reproduce results/RESULTS-legacy-200steps.md; do not use for new evals.
#
# Model-evaluation pipeline.
#
#   bash scripts/eval_pipeline.sh <model-dir> <model-id> <local|gemini|api> [gpu-list]
#   bash scripts/eval_pipeline.sh base    Qwen/Qwen3.5-4B          local 0,1,3
#   bash scripts/eval_pipeline.sh teacher gemini-3.1-pro-preview   gemini
#   bash scripts/eval_pipeline.sh <...> --stop      # atomic teardown
#   bash scripts/eval_pipeline.sh <...> --status    # where is it
#
# Stages: preflight -> generate -> verify -> judge (parallel) -> tables.
# Every stage fails LOUDLY. The recurring lesson from 2026-08-03/04 is that
# every failure mode here is silent by default: a killed worker, a failed
# track, and a judge that reconstructs nothing all look exactly like "still
# running" or "the model scored zero".
#
# ---------------------------------------------------------------------------
# PREFLIGHT — each check maps to a specific incident:
#   * phase diagram present     env load fails, grid still exits 0 (2026-08-03)
#   * heartbeat patch >= 300s   30s default kills MT workers mid-rollout,
#                               silently, forever (see memory:
#                               verifiers-heartbeat-kills-mt-workers)
#   * no orphan processes       orphans keep GPUs and WRITE INTO the output
#                               tree, producing duplicate results.jsonl
#   * clean output dir          contamination across protocol changes
#   * relax protocol stamped    500/0.02 vs 20/0.1 silently changes results
#   * MLIP servers healthy      a down judge renders as a column of real zeros
# ---------------------------------------------------------------------------
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"

MODEL_DIR="${1:?usage: eval_pipeline.sh <model-dir> <model-id> <mode> [gpus]}"
MODEL_ID="${2:-}"
MODE="${3:-local}"
GPUS="${4:-0,1,3}"
OUT="eval-${MODEL_DIR}-full-800"
LOG=$REPO/runs/pipeline_${MODEL_DIR}.log
PGIDS=$REPO/runs/.pipeline_${MODEL_DIR}_pgids
TRACKS_ST="st_id st_ood st_uncond"
TRACKS_MT="mt_id mt_ood mt_uncond"
# LINEAGE=st|mt|both. RL checkpoints are lineage-specific -- the ST-RL model has
# never seen a multi-turn episode -- so evaluating it on MT tracks measures
# nothing. Default stays "both" so base/teacher runs are unchanged.
LINEAGE="${LINEAGE:-both}"
case "$LINEAGE" in
  st)   TRACKS_MT="" ;;
  mt)   TRACKS_ST="" ;;
  both) ;;
  *)    echo "LINEAGE must be st|mt|both (got '$LINEAGE')" >&2; exit 2 ;;
esac
say() { echo "[pipe:$MODEL_DIR] $(date '+%F %T') $*" | tee -a "$LOG"; }

# ---- teardown / status -----------------------------------------------------
if [ "$MODEL_ID" = "--stop" ] || [ "${2:-}" = "--stop" ]; then
  [ -f "$PGIDS" ] || { echo "nothing recorded"; exit 0; }
  while read -r pgid label; do kill -- "-$pgid" 2>/dev/null && echo "stopped $label"; done < "$PGIDS"
  sleep 5
  while read -r pgid label; do kill -9 -- "-$pgid" 2>/dev/null; done < "$PGIDS"
  rm -f "$PGIDS"; echo "teardown complete"; exit 0
fi
if [ "$MODEL_ID" = "--status" ] || [ "${2:-}" = "--status" ]; then
  echo "== groups =="
  [ -f "$PGIDS" ] && while read -r pgid label; do
    kill -0 -- "-$pgid" 2>/dev/null && echo "  $label ALIVE" || echo "  $label done"; done < "$PGIDS"
  echo "== tracks =="
  for t in $TRACKS_ST $TRACKS_MT; do
    f="runs/$OUT/$t.log"
    if [ -f "$f" ]; then
      printf "  %-11s hb=%s  %s\n" "$t" "$(grep -ac 'heartbeat timeout' "$f" 2>/dev/null)" \
        "$(tr '\r' '\n' < "$f" | grep -aoE 'Processing [0-9]+ groups[^]]*\]' | tail -1 | cut -c1-58)"
    else printf "  %-11s queued\n" "$t"; fi
  done
  exit 0
fi

# ---- preflight -------------------------------------------------------------
fail() { say "PREFLIGHT FAIL: $*"; exit 1; }
say "=== preflight ==="

[ -f data/2023-02-07-ppd-mp.pkl.gz ] || fail "missing frozen MP phase diagram (scripts/download_mp_phase_diagram.py)"

hb=$(.venv/bin/python -c "
from verifiers.serve.server.env_router import EnvRouter
r=EnvRouter.__new__(EnvRouter); EnvRouter.__init__(r,'x'); print(int(r.worker_heartbeat_timeout))" 2>/dev/null)
[ "${hb:-0}" -ge 300 ] || fail "verifiers worker_heartbeat_timeout=${hb:-?}s (<300). MT workers will be killed mid-rollout, silently. Patch env_router.py and env_server.py."
say "  heartbeat timeout ${hb}s OK"

orph=$(for p in $(ls /proc | grep -E '^[0-9]+$'); do c=$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null)
  case "$c" in *snapshot*) ;; *"vf-eval"*|*EnvWorker*) echo x;; esac; done 2>/dev/null | wc -l)
[ "$orph" -eq 0 ] || fail "$orph orphaned vf-eval/EnvWorker processes alive. They will steal CPU/GPU and write into the output tree. Kill them first."
say "  no orphan processes OK"

[ -d "runs/$OUT" ] && fail "runs/$OUT already exists — move or delete it (mixing protocols/runs corrupts results)"

PROTO=$(.venv/bin/python -c "from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f'{RELAX_STEPS}/{RELAX_FMAX}')" 2>/dev/null)
say "  relax protocol ${PROTO} (reward path)"

# 8300 equflashv2 (reference), 8301 orb-mpa, 8302 eqv3 (held-out judges).
# 8310/8311 are the extra equflashv2 REPLICAS the MT tracks send rollouts to.
# Preflight used to skip those two: MT would then pass preflight and generate
# two entire tracks whose evaluations all failed, which looks exactly like a
# model that scored zero. Only require them when MT tracks will actually run.
NEED_PORTS="8300 8301 8302"
[ -n "$TRACKS_MT" ] && NEED_PORTS="$NEED_PORTS 8310 8311"
for p in $NEED_PORTS; do
  curl -sf --max-time 10 "http://127.0.0.1:$p/health" >/dev/null 2>&1 || fail "no MLIP server on :$p (run scripts/run_mlip_servers.sh; MT also needs equflashv2 replicas on 8310/8311)"
done
say "  reward/judge ports checked: $NEED_PORTS"
say "  MLIP fleet healthy OK"
[ "$MODE" = "gemini" ] && { grep -q GEMINI_API_KEY .env || fail "GEMINI_API_KEY missing from .env"; }

# ---- generate --------------------------------------------------------------
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
[ "$MODE" != "local" ] && { set -a; . ./.env; set +a; }
: > "$PGIDS"
mkdir -p "runs/$OUT"
read -r -a GA <<< "${GPUS//,/ }"

launch() {  # <label> <tracks> <vllm-gpu> <vllm-port> <reward-port>
  local label="$1" tracks="$2" gpu="$3" vport="$4" rport="$5" extra=()
  [ "$MODE" = "gemini" ] && extra=(MAXTOK=16384 MAXCONC=32)
  setsid env N=100 R=8 GPU_MEM_UTIL=0.85 MATRL_MLIP_PORT="$rport" TRACKS="$tracks" "${extra[@]}" \
    bash scripts/run_eval_grid.sh "$MODEL_ID" "$OUT" "$MODE" "$gpu" "$vport" >> "$LOG" 2>&1 &
  echo "$! $label" >> "$PGIDS"; say "  $label (pgid $!)"
}

say "=== generate: ST + MT x id/ood/uncond, n=100 r=8 ==="
[ -n "$TRACKS_ST" ] && launch st "$TRACKS_ST" "${GA[0]:-0}" 8313 8300
if [ -n "$TRACKS_MT" ] && [ -z "$TRACKS_ST" ]; then
  # No ST in this run, so nothing is holding GA[0]/:8300 -- run mt_uncond now
  # instead of blocking on an ST pgid that will never exist.
  launch mt_a "mt_id"     "${GA[1]:-1}" 8314 8310
  launch mt_b "mt_ood"    "${GA[2]:-3}" 8315 8311
  launch mt_c "mt_uncond" "${GA[0]:-0}" 8316 8300
elif [ -n "$TRACKS_MT" ]; then
launch mt_a  "mt_id"      "${GA[1]:-1}" 8314 8310
launch mt_b  "mt_ood"     "${GA[2]:-3}" 8315 8311
setsid bash -c "
  cd $REPO; ST=\$(awk '/ st\$/{print \$1}' $PGIDS)
  while kill -0 -- -\$ST 2>/dev/null; do sleep 60; done
  env N=100 R=8 GPU_MEM_UTIL=0.85 MATRL_MLIP_PORT=8300 TRACKS=mt_uncond \
    $([ "$MODE" = "gemini" ] && echo 'MAXTOK=16384 MAXCONC=32') \
    bash scripts/run_eval_grid.sh '$MODEL_ID' '$OUT' '$MODE' ${GA[0]:-0} 8316 >> $LOG 2>&1
" >> "$LOG" 2>&1 &
echo "$! mt_uncond" >> "$PGIDS"; say "  mt_uncond queued (pgid $!)"
fi

while :; do
  n=0; while read -r pgid l; do kill -0 -- "-$pgid" 2>/dev/null && n=$((n+1)); done < "$PGIDS"
  [ "$n" -eq 0 ] && break; sleep 120
done
say "=== generation complete ==="

# ---- verify ----------------------------------------------------------------
bad=0
for t in $TRACKS_ST $TRACKS_MT; do
  d="runs/$OUT/$t"
  if [ ! -d "$d/evals" ]; then say "  VERIFY FAIL $t: no evals/"; bad=1; continue; fi
  nfiles=$(find "$d" -name results.jsonl | wc -l)
  nroll=$(find "$d" -name results.jsonl -exec cat {} + 2>/dev/null | wc -l)
  hb=$(grep -ac 'heartbeat timeout' "runs/$OUT/$t.log" 2>/dev/null)
  say "  $t: $nroll rollouts, $nfiles results file(s), heartbeat_timeouts=$hb"
  [ "$nfiles" -eq 1 ] || { say "  VERIFY FAIL $t: expected 1 results.jsonl, found $nfiles (orphan contamination)"; bad=1; }
  [ "$nroll" -ge 700 ] || { say "  VERIFY FAIL $t: only $nroll/800 rollouts"; bad=1; }
  [ "${hb:-0}" -eq 0 ] || say "  WARNING $t: $hb heartbeat timeouts — rollouts were discarded and retried"
done
[ "$bad" -eq 0 ] || { say "VERIFY FAILED — not judging a broken run"; exit 1; }

# ---- provenance ------------------------------------------------------------
mkdir -p "results/$MODEL_DIR"
cat > "results/$MODEL_DIR/PROVENANCE.md" <<EOF
**Model:** \`$MODEL_ID\` · **Run:** \`runs/$OUT\` · **Date:** $(date '+%Y-%m-%d') ·
**Mode:** $MODE · **n=100 × r=8 = 800 per track** · tracks: id / ood / uncond
(single-turn and multi-turn; application tracks not run).

**Reward-path relaxation:** ${PROTO} (steps/fmax). Judge protocol is independent
(sun_from_eval: 200 steps, fmax 0.02) so SUN stays comparable across runs.
EOF

# ---- judge (parallel) ------------------------------------------------------
say "=== judging (parallel streams) ==="
bash scripts/judge_parallel_generic.sh "$MODEL_DIR" "$OUT" >> "$LOG" 2>&1
say "PIPELINE_DONE — see results/RESULTS.md"
