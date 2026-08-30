#!/usr/bin/env bash
# Collect fresh multi-turn teacher rollouts on the MP-20 TRAIN split for SFT.
#
#   setsid bash scripts/collect_mt_sft.sh &    # log: runs/collect_mt_sft.log
#   bash scripts/collect_mt_sft.sh --stop
#
# TRAIN SPLIT ONLY. `eval_split: "train"` points vf-eval's evaluation split at
# the training rows — this is the documented idiom in redo_data_collection_r3.sh.
# The evaluation grids use mp20_val; mixing the two would train the student on
# the prompts we benchmark it against. Every produced rollout records
# info.split_source, and convert step below asserts it is mp20_train.
#
# Sizing (r5 pilot, 2026-08-19, 250 rollouts): measured SFT yields are
# element_set 77%, formula 77%, unconditional 88%, band_gap 41%, bulk 19%.
# Collection shares therefore go as target_share / yield, normalized, so the
# SURVIVING corpus approximates the pre-registered RL mix 50/20/10/10/10
# (plans/property_conditioning_protocol.md) rather than the collected one.
# Bulk needs the largest share purely because its hit gate is the strictest.
#
# The same pilot found two band-gap problems (67% of prompts near-metallic and
# hit by proposing any metal; ~29% unhittable because the grader disagreed with
# MP's DFT value). Both were artifacts of asking for a value NEAR the source
# row's own gap, and both are gone with that task: since 2026-08-25 the prompt
# names a BIN (>=3 eV / 1-3 eV / 0.1-1 eV) and the low bin starts at 0.1 eV, so
# there is no near-metallic target and nothing to filter for achievability.
# The band_gap_min_ev / band_gap_agreement_max_ev arguments are ignored (with a
# warning) if a stale invocation still passes them.
#
# Protocol must match what the student will face at RL time:
#   max_turns 10 / max_evaluations 8   (r3 env shape)
#   reward relax 20 steps / fmax 0.1   (matrl.rubrics.stability defaults)
#   property_tools=true                (r5: predict_band_gap +
#                                       calculate_bulk_modulus in the loop)
# The embedded tool results become training data, so a protocol mismatch here
# teaches the student to expect feedback it will never see. Convert with
#   scripts/convert_rollouts_to_sft.py --property-tools
# so the canonical system-prompt rewrite keeps the property-tool lines.
set -uo pipefail
REPO=/share/edc/home/aamayuelasfernandez/mat-rl
cd "$REPO"
LOG=$REPO/runs/collect_mt_sft.log
PGID=$REPO/runs/.collect_mt_pgid
# Overridable so a pilot (N=250) and the full run write separate dirs;
# convert_rollouts_to_sft.py accepts both results.jsonl paths at once.
OUT="${OUT:-runs/distill-mt-gemini31-r5}"
N="${N:-2000}"
# Reward serving. r4 measurement (1500 rollouts, ONE server, -c 32): 134 of
# 186 concurrent-hours were spent waiting in evaluate_structure — 76% of the
# run's capacity queueing behind one GPU, at ~146 s mean wait for a ~2 s
# relax. So: replicas, and a concurrency raised to match. Bring them up with
#   bash scripts/run_reward_replicas.sh --replicas 6 --gpus 0,1,2,3,4,5 --with-bandgap 6
#   set -a; . runs/reward_replicas.env; set +a
# which exports MATRL_MLIP_RELAX_URL as the comma-separated replica list
# (RemoteMLIPEvaluator drains one shared queue through all of them).
REPLICA_ENV="${REPLICA_ENV:-$REPO/runs/reward_replicas.env}"
REWARD_PORT="${REWARD_PORT:-8340}"
BAND_GAP_PORT="${BAND_GAP_PORT:-8306}"
CONC="${CONC:-64}"
# Env workers. Measured on the r9 batch (2026-08-30): ONE worker
# (Verifiers::EnvWorker0) executes every tool call for all CONC episodes and
# pegs at ~99% CPU once episodes reach check_novelty (StructureMatcher vs MP,
# GIL-serial) — throughput fell from 1.2 to 58 s/episode with the reward GPUs
# at 0-12% and Gemini idle. Each worker costs ~15 GB RAM and ~3 GB on GPU 0
# (MACE); size NUM_WORKERS to the GPU-0 headroom (or move replica 0 off GPU 0).
NUM_WORKERS="${NUM_WORKERS:-4}"
# Collection mix (see sizing note above). PILOT=1 flips to a property-heavy
# mix so a 250-rollout run yields enough property rollouts to re-measure the
# hit rates; the default is the yield-calibrated production mix.
# Production shares = target_share / measured_yield, normalized (pilot 2,
# 2026-08-19: element 75%, formula 63%, uncond 33%*, band_gap 16%, bulk 18%).
# *uncond n=9 in pilot 2; pilot 1 measured 88% on n=24, so its share is set
# from the pooled 73% rather than the noisy single run.
if [ "${PILOT:-0}" = "1" ]; then
  FF=0.15 UF=0.05 BGF=0.25 BMF=0.30
else
  FF=0.13 UF=0.09 BGF=0.26 BMF=0.23
fi
# Prompt rows are drawn before mode filters, and the band-gap filters reject
# most rows, so the row budget must exceed N.
MAX_ROWS="${MAX_ROWS:-$((N * 4))}"
# Prompt-pool seed. A second batch MUST use a different one: the pool is
# shuffled with this seed and vf-eval takes the first N, so re-running with
# the same seed re-collects the same prompts.
SEED="${SEED:-0}"
# Teacher endpoint. Defaults keep every historical invocation byte-identical
# (Gemini 3.1 Pro via its OpenAI-compat endpoint); override for an open-weight
# teacher on OpenRouter, e.g.
#   MODEL=z-ai/glm-5.2 BASE_URL=https://openrouter.ai/api/v1 KEY_VAR=OPENROUTER_API_KEY
# Why it matters for r9: Gemini's compat endpoint returns NO reasoning (every
# reasoning_content in the r8 corpus is null — its thinking is only reachable
# via the NATIVE endpoint's thinkingConfig.includeThoughts, and then only as a
# summary). Open reasoning models return real CoT in the `reasoning` field,
# which verifiers maps into reasoning_content
# (clients/openai_chat_completions_client.py DEFAULT_REASONING_FIELDS).
MODEL="${MODEL:-gemini-3.1-pro-preview}"
BASE_URL="${BASE_URL:-https://generativelanguage.googleapis.com/v1beta/openai}"
KEY_VAR="${KEY_VAR:-GEMINI_API_KEY}"
# Native-reasoning teacher knobs (GLM-5.2 pilot, 2026-08-30):
#   REASONING_EFFORT  passed to vf-eval as sampling_args.reasoning_effort
#     (verifiers routes it into extra_body.reasoning.effort for OpenRouter).
#     Unbounded GLM-5.2 reasoned itself out of actions (median 320 words/turn,
#     max 8.9k; 3.3 proposals vs Gemini's 6.4); at "low" it reasons ~184 words
#     AND acts. NOTE glm-5.3 at "low" stops reasoning entirely — leave unset.
#   MATRL_XML_REASONING=0  drops the Gemini-era <reasoning>-XML instruction
#     from the system prompt + per-turn nudge (matrl/data/targets.py) so a
#     native-reasoning teacher does not reason twice.
#   SAMPLING_ARGS     raw JSON forwarded to vf-eval -S verbatim (overrides
#     REASONING_EFFORT). e.g. a hard reasoning-token ceiling on OpenRouter:
#     SAMPLING_ARGS='{"extra_body": {"reasoning": {"max_tokens": 600}}}'
REASONING_EFFORT="${REASONING_EFFORT:-}"
SAMPLING_ARGS="${SAMPLING_ARGS:-}"
[ -z "$SAMPLING_ARGS" ] && [ -n "$REASONING_EFFORT" ] && SAMPLING_ARGS="{\"reasoning_effort\": \"$REASONING_EFFORT\"}"
say(){ echo "[collect-mt] $(date '+%F %T') $*" | tee -a "$LOG"; }

if [ "${1:-}" = "--stop" ]; then
  [ -f "$PGID" ] && { kill -- "-$(cat $PGID)" 2>/dev/null; sleep 3; kill -9 -- "-$(cat $PGID)" 2>/dev/null; rm -f "$PGID"; echo stopped; }
  exit 0
fi

export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
set -a; . ./.env; set +a
if [ -f "$REPLICA_ENV" ]; then
  set -a; . "$REPLICA_ENV"; set +a
  REWARD_PORT="$(echo "$MATRL_MLIP_SCORE_URL" | sed 's|.*:\([0-9]*\)/.*|\1|')"
  say "using $(echo "$MATRL_MLIP_RELAX_URL" | tr ',' '\n' | wc -l) relax replica(s) from $REPLICA_ENV"
else
  say "WARNING: $REPLICA_ENV missing — falling back to ONE reward server on :$REWARD_PORT"
  say "         (r4 showed a single server is the collection bottleneck; see header)"
  export MATRL_MLIP_SCORE_URL=http://127.0.0.1:$REWARD_PORT/score
  export MATRL_MLIP_RELAX_URL=http://127.0.0.1:$REWARD_PORT/relax
fi
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
# property_tools=true needs the served band-gap head (predict_band_gap tool
# AND the band_gap_target_reward metric the convert-time hit gate reads).
export MATRL_BAND_GAP_URL=http://127.0.0.1:$BAND_GAP_PORT/band_gap

curl -sf --max-time 10 "http://127.0.0.1:$BAND_GAP_PORT/health" >/dev/null || {
  echo "FATAL band-gap server not serving on :$BAND_GAP_PORT — start it:" >&2
  echo "  bash scripts/run_mlip_servers.sh --backends bandgap --gpus <g>" >&2
  exit 1
}
say "band-gap server :$BAND_GAP_PORT healthy"

# bulk_modulus prompts need the TRAIN-split enrichment table (reward-MLIP
# elastic-fit targets; ~1 h one-time against a warm equflashv2 server).
BULK_TABLE=data/property_targets/mp20_train_bulk.parquet
[ -f "$BULK_TABLE" ] || {
  echo "FATAL $BULK_TABLE missing — build it first:" >&2
  echo "  .venv/bin/python scripts/enrich_bulk_modulus_targets.py --split train --n 5000" >&2
  exit 1
}

# preflight: reward server must return a FINITE energy, not just HTTP 200
.venv/bin/python - "$REWARD_PORT" <<'PY' || { echo "FATAL reward server unhealthy"; exit 1; }
import json, sys, urllib.request
from pymatgen.core import Lattice, Structure
cif = Structure(Lattice.cubic(4.2), ["Na","Cl"], [[0,0,0],[0.5,0.5,0.5]]).to(fmt="cif")
b = json.dumps({"cifs":[cif],"steps":20,"fmax":0.1}).encode()
r = json.load(urllib.request.urlopen(urllib.request.Request(
    f"http://127.0.0.1:{sys.argv[1]}/relax", data=b,
    headers={"Content-Type":"application/json"}), timeout=300))
e = (r.get("energies_ev") or [None])[0]
sys.exit(0 if (e is not None and e == e) else 1)
PY
say "reward server :$REWARD_PORT canary OK"
say "relax protocol: $(.venv/bin/python -c 'from matrl.rubrics.stability import RELAX_STEPS,RELAX_FMAX; print(f"{RELAX_STEPS} steps / fmax {RELAX_FMAX}")')"
[ -d "$OUT" ] && { say "FATAL $OUT exists — move it first"; exit 1; }

say "collecting $N multi-turn TRAIN rollouts from $MODEL ($BASE_URL)"
setsid .venv/bin/vf-eval matrl-multiturn \
  -m "$MODEL" \
  -b "$BASE_URL" \
  -k "$KEY_VAR" \
  -n "$N" -r 1 --max-tokens 16384 -c "$CONC" \
  ${SAMPLING_ARGS:+-S "$SAMPLING_ARGS"} \
  --save-results --disable-tui --num-workers "$NUM_WORKERS" \
  --output-dir "$OUT" \
  -a "{\"eval_split\": \"train\", \"dataset_seed\": $SEED, \"max_eval_rows\": $MAX_ROWS, \"formula_frac\": $FF, \"unconditional_frac\": $UF, \"band_gap_frac\": $BGF, \"bulk_modulus_frac\": $BMF, \"max_turns\": 10, \"max_evaluations\": 8, \"property_tools\": true, \"rubric_weight_overrides\": {\"band_gap_target\": 0.5, \"bulk_modulus_target\": 0.5}}" \
  >> "$LOG" 2>&1 &
echo $! > "$PGID"
say "collection pgid $(cat $PGID)"
wait "$(cat $PGID)" 2>/dev/null
say "collection exited"

n=$(find "$OUT" -name results.jsonl -exec cat {} + 2>/dev/null | wc -l)
say "collected $n rollouts"
[ "$n" -ge 100 ] || { say "FATAL only $n rollouts — not converting"; exit 1; }

# assert train-split provenance before anything becomes training data
.venv/bin/python - "$OUT" <<'PY' || exit 1
import json, glob, sys
from collections import Counter
c = Counter()
for f in glob.glob(f"{sys.argv[1]}/evals/*/*/results.jsonl"):
    for l in open(f):
        if l.strip():
            c[(json.loads(l).get("info") or {}).get("split_source")] += 1
print(f"[collect-mt] split_source: {dict(c)}")
bad = {k: v for k, v in c.items() if k and k != "mp20_train"}
if bad:
    sys.exit(f"[collect-mt] FATAL non-train rows present: {bad}")
PY
say "split provenance verified: mp20_train only"
say "COLLECT_MT_DONE -> $OUT"
