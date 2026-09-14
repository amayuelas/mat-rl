#!/usr/bin/env bash
# LEGACY judge driver (200 steps, orb-mpa + eqv3) — superseded by evals/judge.py.
# Kept for reproducing results/RESULTS-legacy-200steps.md.
#
# Judge every track of a run, in parallel streams, and rebuild the tables.
#
#   bash scripts/judge_parallel_generic.sh <model-dir> <run-name>
#
# Parallelism is by eqv3 replica, because eqv3 gates every held-out pass:
# measured p50 ~10-18s/structure vs orb-mpa ~2.5s, and relax is served ONE
# structure at a time. Serial judging of a 6-track run takes ~24h; two held-out
# streams plus a reference stream bring it to ~4h.
#
# Reference and held-out are SEPARATE passes on purpose: the consensus must be
# computed over the held-out judges only. Folding the training reward
# (equflashv2) into it destroys the reward-vs-held-out gap the report exists to
# show.
#
# MT tracks are judged twice more: strict (submit required) and --submit-fallback
# (last proposed). Strict is the headline — it holds the agent to committing
# within its turn budget. Fallback answers "was what it built any good?", which
# matters because a weak agent can score ~0 strict purely by never submitting
# (Qwen3.5-4B base: 2 submits in 800 mt_id rollouts, 781 proposals).
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
MODEL_DIR="${1:?usage: judge_parallel_generic.sh <model-dir> <run-name>}"
RUN="${2:?usage: judge_parallel_generic.sh <model-dir> <run-name>}"
RAW="$REPO/results/$MODEL_DIR/raw"
LOG="$REPO/runs/judge_${MODEL_DIR}.log"
mkdir -p "$RAW"
say() { echo "[judge:$MODEL_DIR] $(date '+%F %T') $*" | tee -a "$LOG"; }
unset MATRL_FALLBACK_BEST_EVALUATED   # last-proposed; best-evaluated selects on the judged quantity

# Discover which replicas exist so this adapts to whatever fleet is up.
REF=""; declare -a HELDOUT=()
for p in 8300 8310 8312; do
  curl -sf --max-time 5 "http://127.0.0.1:$p/health" 2>/dev/null | grep -q equflashv2 && { REF="equflashv2@http://127.0.0.1:$p"; break; }
done
# Shard BOTH judges. Selecting a single orb-mpa for every stream (the earlier
# behaviour) made it the bottleneck: on 2026-08-06 all held-out passes queued
# behind one replica at 1.8 structures/min while a second orb-mpa sat with zero
# requests and every eqv3 idled waiting on it — a 15h projection for work that
# takes ~2h when distributed. Each structure needs BOTH judges, so the slower
# of the pair gates the pass.
declare -a ORBS=()
for p in 8301 8321 8323; do
  curl -sf --max-time 5 "http://127.0.0.1:$p/health" 2>/dev/null | grep -q orb-mpa && ORBS+=("orb-mpa@http://127.0.0.1:$p")
done
declare -a EQV=()
for p in 8302 8322 8324 8325 8326; do
  curl -sf --max-time 5 "http://127.0.0.1:$p/health" 2>/dev/null | grep -q eqv3 && EQV+=("eqv3@http://127.0.0.1:$p")
done
[ "${#ORBS[@]}" -gt 0 ] && [ "${#EQV[@]}" -gt 0 ] && {
  n=${#EQV[@]}
  for i in $(seq 0 $((n-1))); do
    HELDOUT+=("${ORBS[$((i % ${#ORBS[@]}))]},${EQV[$i]}")
  done
}
ORB="${ORBS[0]:-}"
[ -n "$REF" ] || { say "FATAL no equflashv2 replica"; exit 1; }
[ -n "$ORB" ] || { say "FATAL no orb-mpa replica"; exit 1; }
[ "${#HELDOUT[@]}" -gt 0 ] || { say "FATAL no eqv3 replica"; exit 1; }
say "reference=$REF  held-out streams=${#HELDOUT[@]}"
say "judge relax: $(.venv/bin/python -c 'import sys; sys.path.insert(0,"scripts"); import sun_from_eval as s; print(f"{s.RELAX_STEPS} steps / fmax {s.RELAX_FMAX}")' 2>/dev/null)"

extract() {
  .venv/bin/python - "$1" "$2" <<'PY'
import json, sys
t=open(sys.argv[1]).read()
if "=== FINAL ===" not in t: sys.exit("no FINAL block")
b=t.split("=== FINAL ===")[-1].strip(); json.loads(b); open(sys.argv[2],"w").write(b)
PY
}

run_pass() {  # <spec> <out> <judges> [extra]
  local spec="$1" out="$2" judges="$3" extra="${4:-}"
  local log="${out%.json}_stdout.log"
  [ -s "$out" ] && { say "SKIP $(basename "$out") (already present)"; return 0; }
  say "START $(basename "$out")"
  if .venv/bin/python scripts/sun_from_eval.py "$spec" --judges "$judges" $extra \
       > "$log" 2>"${log%.log}.stderr"; then
    if extract "$log" "$out"; then
      # A judge that reconstructs almost nothing is a pipeline failure, not a
      # model result — surface it rather than reporting a plausible zero.
      .venv/bin/python - "$out" "$(basename "$out")" <<'PY'
import json, sys
d=json.load(open(sys.argv[1]))
for k,v in d.items():
    if isinstance(v,dict) and "reconstructed" in v:
        n,r = v.get("n") or 0, v.get("reconstructed") or 0
        if n and r/n < 0.05:
            print(f"  WARNING {sys.argv[2]}: reconstructed only {r}/{n} "
                  f"({100*r/n:.1f}%) — check submit-rate / replay, not just SUN")
        break
PY
      say "OK $(basename "$out")"
    else say "PARSE-FAILED $(basename "$out")"; fi
  else say "FAILED $(basename "$out")"; fi
}

# Build the work list: held-out passes (the slow ones) sharded across streams.
declare -a WORK=()
for t in st_id st_ood st_uncond; do
  [ -d "runs/$RUN/$t/evals" ] && WORK+=("st:runs/$RUN/$t|$RAW/heldout_$t.json|")
done
# The --submit-fallback pass only earns its cost when the agent rarely submits
# (base: 2/800). Skip it when the run's own submit rate is high — SFT-MT submits
# 798/800, so strict reconstruction already IS the structure-quality number and
# the fallback pass is ~1/3 of total judging work for nothing.
# MATRL_FORCE_FALLBACK=1 re-enables it unconditionally.
for t in mt_id mt_ood mt_uncond; do
  [ -d "runs/$RUN/$t/evals" ] || continue
  WORK+=("mt:runs/$RUN/$t|$RAW/heldout_$t.json|")
  need_fb=$(.venv/bin/python - "runs/$RUN/$t" <<'PY2'
import json, glob, sys
fs = glob.glob(f"{sys.argv[1]}/evals/*/*/results.jsonl")
tot = sub = 0
for f in fs:
    for l in open(f):
        if not l.strip(): continue
        r = json.loads(l); tot += 1
        v = r.get("submit_calls")
        if v is None: v = (r.get("metrics") or {}).get("submit_calls")
        if isinstance(v, (int, float)) and v > 0: sub += 1
# fallback is only informative when strict reconstruction is starved
print(1 if (tot and sub / tot < 0.5) else 0)
PY2
)
  if [ "${MATRL_FORCE_FALLBACK:-0}" = "1" ] || [ "$need_fb" = "1" ]; then
    WORK+=("mt:runs/$RUN/$t|$RAW/heldout_${t}_fb.json|--submit-fallback")
  else
    say "skipping $t fallback pass (submit rate high — strict is the real number)"
  fi
done

stream() {  # <index>
  local idx="$1" n="${#HELDOUT[@]}" i=0
  for w in "${WORK[@]}"; do
    if [ $((i % n)) -eq "$idx" ]; then
      IFS='|' read -r spec out extra <<< "$w"
      run_pass "$spec" "$out" "${HELDOUT[$idx]}" "$extra"
    fi
    i=$((i+1))
  done
}

# equflashv2 reference passes are ~4x faster; one stream covers them all.
refstream() {
  for t in st_id st_ood st_uncond; do
    [ -d "runs/$RUN/$t/evals" ] && run_pass "st:runs/$RUN/$t" "$RAW/reference_$t.json" "$REF"
  done
  for t in mt_id mt_ood mt_uncond; do
    [ -d "runs/$RUN/$t/evals" ] || continue
    run_pass "mt:runs/$RUN/$t" "$RAW/reference_$t.json"        "$REF"
    # same submit-rate gate as the held-out side: the fallback reference pass is
    # only informative when strict reconstruction is starved. Skipping it here
    # was overlooked when the held-out gate was added.
    if [ "${MATRL_FORCE_FALLBACK:-0}" = "1" ] || [ -s "$RAW/heldout_${t}_fb.json" ]; then
      run_pass "mt:runs/$RUN/$t" "$RAW/reference_${t}_fb.json" "$REF" --submit-fallback
    fi
  done
}

pids=()
for i in $(seq 0 $(( ${#HELDOUT[@]} - 1 ))); do stream "$i" & pids+=($!); done
refstream & pids+=($!)
for p in "${pids[@]}"; do wait "$p"; done

say "JUDGING_DONE"
.venv/bin/python scripts/build_results_tables.py
