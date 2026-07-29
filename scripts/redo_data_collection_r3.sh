#!/usr/bin/env bash
# Round-3 pipeline restart, stage 1: re-collect SFT data with the NEW reward
# engine (equflashv2). Everything downstream (SFT -> RL -> evals) builds on
# what this script produces.
#
# Why re-collect (2026-07 decision): the reward engine changed CHGNet ->
# equflashv2 and the evaluate tool now returns RELAXED e_hull with an 8-eval
# budget over 10 turns.
#   - ST: the teacher's text traces are env-independent -> REUSE the raw
#     gemini-3.1 traces (data/sft/st_traces_gemini31.jsonl, 3000 rows) and
#     re-run only the rejection filter, which now scores on the new engine
#     (filter_sft_traces.py -> build_reward_engine). No teacher API cost.
#   - MT: tool responses are baked into the trajectories (old single-point
#     e_hull values, 4-eval budget) -> fresh teacher rollouts through the
#     r3 env (10 turns / 8 evals / relaxed evaluate) are required.
#
# Prereqs (the script checks them):
#   - equflashv2 server up:   bash scripts/run_mlip_servers.sh --train-only
#     (needs one free GPU; pass --gpus N)
#   - GEMINI_API_KEY in .env  (MT teacher = gemini-3.1-pro-preview, matching
#     the v3 lineage; metadata of the previous run: n=1000 r=1,
#     formula_frac 0.2 / unconditional_frac 0.2)
#
# Usage:
#   bash scripts/redo_data_collection_r3.sh            # both stages
#   bash scripts/redo_data_collection_r3.sh st         # ST re-filter only
#   bash scripts/redo_data_collection_r3.sh mt         # MT rollouts + convert
#
# Outputs:
#   data/sft/st_filtered_r3.jsonl      ST SFT rows (new-engine filtered)
#   runs/distill-mt-gemini31-r3/       raw MT teacher rollouts
#   data/sft/mt_traces_r3.jsonl        MT SFT rows

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
STAGE="${1:-all}"

# Reward engine env (same file the trainings source — one source of truth).
source scripts/r3_reward_env.sh
set -a; source .env; set +a
export PATH="$REPO_ROOT/.venv/bin:$PATH"   # vf-eval lives in the project venv

echo "==> preflight"
curl -sf --max-time 10 "${MATRL_MLIP_SCORE_URL%/score}/health" | grep -q '"backend":"equflashv2"' || {
  echo "equflashv2 server not serving at $MATRL_MLIP_SCORE_URL" >&2
  echo "start it: bash scripts/run_mlip_servers.sh --train-only [--gpus N]" >&2
  exit 1
}
[ -n "${GEMINI_API_KEY:-}" ] || { echo "GEMINI_API_KEY missing from .env" >&2; exit 1; }
[ -n "${MP_API_KEY:-}" ] || { echo "MP_API_KEY missing from .env" >&2; exit 1; }
echo "  equflashv2 up; keys present"

push_to_hub() {  # push_to_hub <jsonl> <hub-dataset-name>
  .venv/bin/python - "$1" "$2" <<'PY'
import json, sys
from datasets import Dataset

path, name = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open(path)]
Dataset.from_list(rows).push_to_hub(name)
print(f"pushed {len(rows)} rows -> {name}")
PY
}

if [ "$STAGE" = "all" ] || [ "$STAGE" = "st" ]; then
  echo "==> ST: re-filter raw gemini-3.1 traces on the new reward engine"
  .venv/bin/python scripts/filter_sft_traces.py \
    --input data/sft/st_traces_gemini31.jsonl \
    --output data/sft/st_filtered_r3.jsonl
  echo "  wrote data/sft/st_filtered_r3.jsonl ($(wc -l < data/sft/st_filtered_r3.jsonl) rows)"
  push_to_hub data/sft/st_filtered_r3.jsonl amayuelas/matrl-sft-st-r3
fi

if [ "$STAGE" = "all" ] || [ "$STAGE" = "mt" ]; then
  echo "==> MT: fresh teacher rollouts through the r3 env (10 turns / 8 evals)"
  vf-eval matrl-multiturn \
    -m gemini-3.1-pro-preview \
    -b https://generativelanguage.googleapis.com/v1beta/openai \
    -k GEMINI_API_KEY \
    -n 1000 -r 1 --max-tokens 16384 \
    --save-results --disable-tui \
    --output-dir runs/distill-mt-gemini31-r3 \
    -a '{"eval_split": "train", "max_eval_rows": 1000, "formula_frac": 0.2, "unconditional_frac": 0.2, "max_turns": 10, "max_evaluations": 8}'

  echo "==> MT: filter + convert to SFT rows"
  .venv/bin/python scripts/convert_rollouts_to_sft.py \
    runs/distill-mt-gemini31-r3/evals/*/*/results.jsonl \
    --output data/sft/mt_traces_r3.jsonl \
    --max-turns 10 --max-evaluations 8
  echo "  wrote data/sft/mt_traces_r3.jsonl ($(wc -l < data/sft/mt_traces_r3.jsonl) rows)"
  push_to_hub data/sft/mt_traces_r3.jsonl amayuelas/matrl-sft-mt-r3
fi

cat <<'EOF'

==> data collection done. Next pipeline stages:
  1. SFT (both lineages) on the new traces  -> configs/sft/
  2. RL matched pair                        -> configs/rl/qwen35_{st,mt}_honest_r3.toml
     (source scripts/r3_reward_env.sh in the launch shell)
  3. Evals + judges + application track
EOF
