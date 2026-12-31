#!/usr/bin/env bash
# Collect teacher episodes on MP-20 TRAINING prompts and turn them into an SFT set.
#
#   bash scripts/run_reward_replicas.sh --replicas 6 --gpus 0,1,2,3,4,5 --with-bandgap 5
#   MODEL=gemini-3.1-pro-preview NAME=gemini31 bash scripts/collect_mt_sft.sh
#
# Writes runs/distill/$NAME (raw episodes) and datasets/$NAME/train.jsonl.
#
# The teacher works in the environment the student will train in (10 turns, 8
# stability evaluations, a 20-step relaxation), because the tool results end up
# in the training data.
#
# Settings:
#   MODEL, BASE_URL, KEY_VAR   teacher endpoint (any OpenAI-compatible API)
#   N, SEED                    number of prompts and prompt-pool seed
#   SEQ_LEN                    longest episode kept, in tokens (Argon data: 32768)
#   CONC, NUM_WORKERS          concurrent episodes and environment processes
#   SAMPLING_ARGS              JSON passed to vf-eval
set -euo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"
MODEL="${MODEL:-gemini-3.1-pro-preview}"
NAME="${NAME:-gemini31}"
BASE_URL="${BASE_URL:-https://generativelanguage.googleapis.com/v1beta/openai}"
KEY_VAR="${KEY_VAR:-GEMINI_API_KEY}"
N="${N:-2000}"; SEED="${SEED:-0}"; SEQ_LEN="${SEQ_LEN:-16384}"
CONC="${CONC:-64}"; NUM_WORKERS="${NUM_WORKERS:-4}"
OUT="runs/distill/$NAME"

[ ! -d "$OUT" ] || fail "$OUT exists; move it first"
[ -f runs/reward_replicas.env ] || fail "start the servers first (scripts/run_reward_replicas.sh)"
[ -f data/property_targets/mp20_train_bulk.parquet ] || fail "missing data/property_targets/mp20_train_bulk.parquet"
set -a; . runs/reward_replicas.env; set +a

# Tasks are collected in inverse proportion to their yield, so that what survives
# the filters is close to the RL mix (property prompts are kept least often). The
# row pool is larger than N because property prompts reject many rows.
ENV_ARGS="{\"eval_split\": \"train\", \"dataset_seed\": $SEED, \"max_eval_rows\": $((N * 4)),
  \"formula_frac\": 0.13, \"unconditional_frac\": 0.09, \"band_gap_frac\": 0.26, \"bulk_modulus_frac\": 0.23,
  \"max_turns\": 10, \"max_evaluations\": 8, \"property_tools\": true,
  \"rubric_weight_overrides\": {\"band_gap_target\": 0.5, \"bulk_modulus_target\": 0.5}}"

say "collecting $N episodes from $MODEL"
.venv/bin/vf-eval matrl-multiturn -m "$MODEL" -b "$BASE_URL" -k "$KEY_VAR" \
  -n "$N" -r 1 --max-tokens 16384 -c "$CONC" --num-workers "$NUM_WORKERS" \
  ${SAMPLING_ARGS:+-S "$SAMPLING_ARGS"} \
  --save-results --disable-tui --output-dir "$OUT" -a "$ENV_ARGS"

# Evaluation prompts come from the MP-20 validation split and WBM: refuse anything
# that is not a training row before it becomes training data.
"$PY" - "$OUT" <<'PYEOF'
import json, sys
from pathlib import Path
rows = [json.loads(l) for f in Path(sys.argv[1]).rglob("results.jsonl") for l in f.open() if l.strip()]
infos = [r.get("info") or {} for r in rows]
infos = [json.loads(i) if isinstance(i, str) else i for i in infos]
splits = {i.get("split_source") for i in infos}
if splits != {"mp20_train"}:
    sys.exit(f"episodes from splits other than mp20_train: {splits}")
print(f"{len(rows)} episodes, all from mp20_train")
PYEOF

mkdir -p "datasets/$NAME"
# --append-submit: an episode that passes the filters but ran out of turns is cut after
# its best evaluation and given a final submit. This affects 0 of the 1,123 Gemini 3.1
# Pro episodes and 65 of the 1,312 Gemini 4 Argon ones.
find "$OUT" -name results.jsonl -print0 | xargs -0 "$PY" scripts/convert_rollouts_to_sft.py \
  --property-tools --append-submit --output "datasets/$NAME/all.jsonl"
"$PY" scripts/build_sft_subset.py "datasets/$NAME/all.jsonl" --output "datasets/$NAME/subset.jsonl"
# The renderer lives in prime-rl's environment.
"$PRIME_RL_ROOT/.venv/bin/python" scripts/filter_corpus_by_render_length.py "datasets/$NAME/subset.jsonl" \
  --output "datasets/$NAME/train.jsonl" --seq-len "$SEQ_LEN" \
  --model Qwen/Qwen3.5-4B --renderer qwen3.5 --preserve-thinking
say "done: datasets/$NAME/train.jsonl ($(wc -l < "datasets/$NAME/train.jsonl") episodes)"
