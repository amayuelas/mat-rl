#!/bin/bash
# LEGACY generation grid — superseded by evals/generate.py (track registry in
# evals/tracks.py). Kept for reproducing the legacy results.
#
# Generalized 4-way eval grid (single/multi-turn x ID/OOD), n/r configurable.
# Supersedes run_local_model_evals.sh for the 800-structure eval (n=100 r=8).
#
# Local (vLLM-served) model:
#   run_eval_grid.sh <model-path> <outdir> local <gpu_id[,gpu_id...]> <port>
#   (multiple comma-separated GPU ids -> ONE vLLM server, tensor-parallel
#   across them — never spin up a second vLLM process to "parallelize";
#   two servers double the model's memory footprint for no throughput gain
#   on a model this small, and just fights the SFT chains for GPUs. TP
#   instead pools memory into more KV cache -> more concurrent rollouts.)
# OpenAI API model (e.g. gpt-5.4):
#   run_eval_grid.sh <model-id>   <outdir> api
# Gemini API model (e.g. gemini-2.5-pro), via Google's OpenAI-compatible
# endpoint; needs GEMINI_API_KEY in the environment or .env:
#   run_eval_grid.sh <model-id>   <outdir> gemini
#
# Env overrides: N (default 100), R (default 8), MAXTOK (default 4096 — raise
# to >=16384 for thinking models like gemini-3.*, whose reasoning tokens count
# against the completion cap and silently truncate half the rollouts at 4096).
# GPU_MEM_UTIL (default 0.5; raise when the GPU(s) are dedicated to this eval).
set -euo pipefail
MODEL="$1"; OUT="$2"; MODE="${3:-local}"; GPU="${4:-0}"; PORT="${5:-8311}"
N="${N:-100}"; R="${R:-8}"; MAXTOK="${MAXTOK:-4096}"
HONEST_STABILITY="${HONEST_STABILITY:-true}"
case "$HONEST_STABILITY" in
  true|false) ;;
  *) echo "HONEST_STABILITY must be true or false, got: $HONEST_STABILITY" >&2; exit 2 ;;
esac
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.5}"
TP_SIZE=$(( $(echo "$GPU" | tr ',' '\n' | grep -c .) ))
ROOT=/share/edc/home/aamayuelasfernandez/mat-rl
UPGRADE=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
export HF_HOME=/share/edc/home/aamayuelasfernandez/HUGGINGFACE
export CHGNET_DEVICE=cpu MACE_DEVICE=cpu

mkdir -p "$ROOT/runs/$OUT"
cd "$ROOT" && source .venv/bin/activate
# Round-3: rollout-time scoring (evaluate tool / rubric) must use the same
# reward engine as training. SKIP_R3_REWARD_ENV=1 restores local CHGNet for
# re-evals of pre-r3 checkpoints.
if [ "${SKIP_R3_REWARD_ENV:-0}" != "1" ]; then
  source scripts/r3_reward_env.sh
fi
WBM='{"wbm_parquet": "data/wbm/wbm-initial-structures.parquet"}'
# Unconditional (free-discovery / mSUN) track: n identical bare prompts,
# diversity comes from sampling. See plans/matrl_eval_conditioning_plan.md §6.
UNC="{\"unconditional_eval_n\": $N}"
# r3 multi-turn env shape (matches qwen35_mt_honest_r3.toml).
MT_R3='"max_turns": 10, "max_evaluations": 8'
# Property tracks need the target rewards registered, otherwise results carry
# no band_gap_target_reward / bulk_modulus_target_reward and hit-rate cannot
# be computed at all.
PROP_W='"rubric_weight_overrides": {"band_gap_target": 0.5, "bulk_modulus_target": 0.5}'
# Match the round-3 training rubric by default: relaxed EquFlashV2 stability,
# novelty/composition/constraint/uniqueness gates, and no MACE reward gate.
# Set HONEST_STABILITY=false only for an intentional legacy-protocol re-eval.
HONEST="\"honest_stability\": $HONEST_STABILITY"
# Application track (lead-free perovskites): eval_n per reference target;
# 20 x 3 refs x R=8 = 480 rollouts. Needs cache/applications table.
APP_N=$(( (N + 4) / 5 ))

# r3 stability rubric. BOTH r3 training configs (qwen35_st_honest_r3.toml,
# qwen35_mt_honest_r3.toml) set honest_stability = true, which swaps
# stability_reward -> stability_reward_honest: the structure is RELAXED
# (RELAX_STEPS=20) before scoring, and the relaxed geometry replaces
# state["structure"] for the rest of the rubric. Without this the eval scores
# a single point at the model's as-emitted geometry, which biases
# e_above_hull high and is NOT the reward the policy is trained against.
#
# Note what is deliberately NOT passed: rubric_weight_overrides. Those are a
# training-time shaping knob (builder.py: "Evals must NOT pass overrides so
# rows stay comparable") — honest_stability is the rubric's shape, the
# overrides are its weights, and only the former should track training here.
#
# EVAL_HONEST_STABILITY=0 restores the old single-point rubric for re-evals of
# pre-r3 checkpoints.
EVAL_HONEST_STABILITY="${EVAL_HONEST_STABILITY:-1}"
HONEST='"honest_stability": true'
add_honest() {  # merge the flag into a track's -a JSON object
  [ "$EVAL_HONEST_STABILITY" = "1" ] || { printf '%s' "$1"; return; }
  case "$1" in
    ''|'{}') printf '{%s}' "$HONEST" ;;
    *)       printf '%s, %s}' "${1%\}}" "$HONEST" ;;
  esac
}

if [ "$MODE" = "local" ]; then
  export DUMMY_KEY=local
  TP_ARGS=()
  [ "$TP_SIZE" -gt 1 ] && TP_ARGS=(--tensor-parallel-size "$TP_SIZE")
  CUDA_VISIBLE_DEVICES=$GPU "$UPGRADE/.venv/bin/vllm" serve "$MODEL" \
    --served-model-name eval-model --port $PORT --max-model-len 32768 \
    --gpu-memory-utilization "$GPU_MEM_UTIL" --reasoning-parser qwen3 \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder \
    "${TP_ARGS[@]}" \
    > "$ROOT/runs/$OUT/vllm_$PORT.log" 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  for i in $(seq 1 180); do
    curl -s "localhost:$PORT/v1/models" | grep -q eval-model && break
    kill -0 $SERVER_PID 2>/dev/null || { echo "vllm server died"; exit 1; }
    sleep 5
  done
  curl -s "localhost:$PORT/v1/models" | grep -q eval-model || { echo "server never came up"; exit 1; }
  echo "server up"
  MODEL_ID=eval-model; BASE="http://localhost:$PORT/v1"; KEY=DUMMY_KEY
  # THINKING=off reproduces the v6/r5-era no-think protocol. Default is ON:
  # r8+ students are TRAINED in the native thinking channel (the r9 corpus
  # exists to teach it), and evaluating them with enable_thinking=false
  # silences exactly the behavior under test (see memory:
  # matrl-vlm-checkpoint-quirks / r9-teacher-selection-pilots). Historical
  # v6-protocol comparisons must pass THINKING=off explicitly.
  if [ "${THINKING:-on}" = "off" ]; then
    SAMPLING='{"extra_body": {"chat_template_kwargs": {"enable_thinking": false}}}'
  else
    SAMPLING=''   # template default: thinking enabled
  fi
elif [ "$MODE" = "gemini" ]; then
  MODEL_ID="$MODEL"; BASE="https://generativelanguage.googleapis.com/v1beta/openai"; KEY=GEMINI_API_KEY
  SAMPLING=''   # OpenAI-compat endpoint; no vLLM chat-template kwargs
else
  MODEL_ID="$MODEL"; BASE="https://api.openai.com/v1"; KEY=OPENAI_API_KEY
  SAMPLING=''   # gpt-5.4 has no enable_thinking chat-template kwarg
fi

COMMON=(-m "$MODEL_ID" -b "$BASE" -k "$KEY" -n "$N" -r "$R" --max-tokens "$MAXTOK" --save-results --disable-tui)
if [ -n "$SAMPLING" ]; then COMMON+=(--sampling-args "$SAMPLING"); fi
# MAXCONC -> vf-eval -c: cap in-flight rollouts. Unset (default) is right for a
# local vLLM server, which we own and which queues gracefully. Set it for API
# models, where the far end is a shared quota and an over-concurrent grid earns
# 429s — and a rate-limited rollout is a LOST rollout, not just a slow one.
if [ -n "${MAXCONC:-}" ]; then COMMON+=(-c "$MAXCONC"); fi

# Track subset via TRACKS env var (default: all six), e.g.
#   TRACKS="mt_id mt_ood st_uncond mt_uncond" run_eval_grid.sh ...
TRACKS="${TRACKS:-st_id st_ood mt_id mt_ood st_uncond mt_uncond}"
echo "GRID_START $OUT mode=$MODE n=$N r=$R tracks=$TRACKS"
for T in $TRACKS; do
  case "$T" in
    st_id)     ENV_ID=matrl;           EXTRA="{$HONEST}" ;;
    st_ood)    ENV_ID=matrl;           EXTRA="${WBM%\}}, $HONEST}" ;;
    mt_id)     ENV_ID=matrl-multiturn; EXTRA="{$MT_R3, $HONEST}" ;;
    mt_ood)    ENV_ID=matrl-multiturn; EXTRA="${WBM%\}}, $MT_R3, $HONEST}" ;;
    st_uncond) ENV_ID=matrl;           EXTRA="${UNC%\}}, $HONEST}" ;;
    mt_uncond) ENV_ID=matrl-multiturn; EXTRA="${UNC%\}}, $MT_R3, $HONEST}" ;;
    st_app)    ENV_ID=matrl;           EXTRA="{\"pb_free_perovskite_eval_n\": $APP_N, $HONEST}" ;;
    mt_app)    ENV_ID=matrl-multiturn; EXTRA="{\"pb_free_perovskite_eval_n\": $APP_N, $MT_R3, $HONEST}" ;;
    # Property-conditioned tracks, PLaID++ task definitions (2026-08-25):
    # band gap is graded against a BIN (>=3 eV / 1-3 eV / 0.1-1 eV) and bulk
    # modulus against a THRESHOLD, replacing the +/-tol windows of r5-r6.
    # Prompts leave composition free, and the conditions are drawn from a
    # fixed ladder rather than the source row, so these tracks need no
    # enrichment table and no achievability filter (band_gap_min_ev and
    # band_gap_agreement_max_ev are gone — build_mp20_dataset warns if a
    # stale config still passes them).
    # For the mt_ tracks, "property_tools": true also needs MATRL_BAND_GAP_URL
    # exported (band-gap server).
    st_prop)   ENV_ID=matrl;           EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"band_gap_frac\": 1.0, $HONEST}" ;;
    mt_prop)   ENV_ID=matrl-multiturn; EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"band_gap_frac\": 1.0, \"property_tools\": true, $MT_R3, $PROP_W, $HONEST}" ;;
    # Bulk-modulus tracks. Training draws thresholds from {150, 200, 300} GPa;
    # PLaID++ reports at >=325 GPa, so the paper-comparable number comes from
    # the st_bulk325 / mt_bulk325 tracks below rather than from these.
    st_bulk)   ENV_ID=matrl;           EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"bulk_modulus_frac\": 1.0, $HONEST}" ;;
    mt_bulk)   ENV_ID=matrl-multiturn; EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"bulk_modulus_frac\": 1.0, \"property_tools\": true, $MT_R3, $PROP_W, $HONEST}" ;;
    # PLaID++-comparable tracks: every prompt pinned to ONE condition, so the
    # track reports a single number against a single base rate. PLaID++ counts
    # S.U.N. crystals per 1,000 samples at >=325 GPa and at band gap >1/2/3 eV;
    # the closest we get is bulk325 plus the wide (>=3 eV) bin. Bulk 325 is an
    # EVAL-only bar — training tops out at 300 because only 0.8% of MP-20
    # clears 325 and a GRPO group would see no hit at all.
    st_bulk325) ENV_ID=matrl;           EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"bulk_modulus_frac\": 1.0, \"bulk_modulus_threshold_gpa\": 325.0, $HONEST}" ;;
    mt_bulk325) ENV_ID=matrl-multiturn; EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"bulk_modulus_frac\": 1.0, \"bulk_modulus_threshold_gpa\": 325.0, \"property_tools\": true, $MT_R3, $PROP_W, $HONEST}" ;;
    st_gapwide) ENV_ID=matrl;           EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"band_gap_frac\": 1.0, \"band_gap_bin_name\": \"wide\", $HONEST}" ;;
    mt_gapwide) ENV_ID=matrl-multiturn; EXTRA="{\"formula_frac\": 0.0, \"unconditional_frac\": 0.0, \"band_gap_frac\": 1.0, \"band_gap_bin_name\": \"wide\", \"property_tools\": true, $MT_R3, $PROP_W, $HONEST}" ;;
    *) echo "unknown track: $T"; exit 1 ;;
  esac
  EXTRA="$(add_honest "$EXTRA")"
  echo "TRACK $T env=$ENV_ID args=$EXTRA"
  CMD=(vf-eval "$ENV_ID" "${COMMON[@]}" --output-dir "runs/$OUT/$T")
  if [ -n "$EXTRA" ]; then CMD+=(-a "$EXTRA"); fi
  "${CMD[@]}" > "runs/$OUT/$T.log" 2>&1 && echo "DONE $T"
done

[ "${SERVER_PID:-}" ] && kill $SERVER_PID 2>/dev/null || true
echo "EVALS_DONE $OUT"
