#!/usr/bin/env bash
# Supervised fine-tuning with prime-rl.
#
#   bash scripts/run_sft.sh configs/sft/4b_gemini31.toml [--dry-run]
#
# Expects <data.name>/train.jsonl from the config (see README, "SFT data").
# CUDA_VISIBLE_DEVICES selects the GPUs; the config sets how many are used.
set -euo pipefail
CFG="$(realpath "${1:?usage: run_sft.sh <config> [--dry-run]}")"; shift
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"

OUT="$(abspath "$(toml "$CFG" output_dir)")"
DATA="$(abspath "$(sed -n '/^\[data\]/,/^\[/p' "$CFG" | grep -m1 '^name' | cut -d'"' -f2)")"
MODEL="$(sed -n '/^\[model\]/,/^\[/p' "$CFG" | grep -m1 '^name' | cut -d'"' -f2)"
RESOLVED="$REPO/runs/$(basename "$CFG" .toml)_sft.resolved.toml"
[ -x "$PRIME_RL_ROOT/.venv/bin/sft" ] || fail "no prime-rl at $PRIME_RL_ROOT (set PRIME_RL_ROOT)"
resolve_config "$CFG" "$RESOLVED"

if [ "${1:-}" = "--dry-run" ]; then
  cd "$PRIME_RL_ROOT" && exec .venv/bin/sft @ "$RESOLVED" --dry-run
fi

[ -s "$DATA/train.jsonl" ] || fail "missing $DATA/train.jsonl"
[ -d "$OUT/weights" ] && fail "$OUT already has weights; move it first"

# Three epochs of the corpus: catch a corpus that does not match max_steps.
rows=$(wc -l < "$DATA/train.jsonl"); batch=$(toml "$CFG" batch_size)
want=$(( (rows + batch - 1) / batch * 3 ))
[ "$want" = "$(toml "$CFG" max_steps)" ] || say "WARNING: $rows rows give $want steps for 3 epochs, the config has $(toml "$CFG" max_steps)"

say "training $MODEL on $DATA -> $OUT"
(cd "$PRIME_RL_ROOT" && .venv/bin/sft @ "$RESOLVED")
copy_processor_configs "$MODEL" "$OUT/weights"
say "done: $(ls -d "$OUT"/weights/step_* | sort -V | tail -1)"
