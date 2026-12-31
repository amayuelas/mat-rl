# Pb-free perovskite quick start

This track asks the MatRL agent to propose a Pb-free ternary ABX3 structure,
screen it for stability and novelty, and match a MatterSim band gap to CsPbI3,
CsPbBr3, or CsPbCl3. The strict submit guard requires successful stability and
band-gap checks before accepting a candidate.

## 1. Install

From the repository root:

```bash
uv sync --extra dev
cp .env.example .env
# Add a valid MP_API_KEY to .env.

bash scripts/setup_band_gap_env.sh
hf download amayuelas/Qwen3.5-9B-MatRL-MT-RL \
  --local-dir models/Qwen3.5-9B-MatRL-MT-RL

# Example model-serving environment. Select the PyTorch/CUDA build that is
# compatible with the host driver if the default wheel is unsuitable.
uv venv --python 3.11 .model-env
uv pip install --python .model-env/bin/python \
  transformers torch fastapi uvicorn
```

The 9B model server needs a separate CUDA-compatible Python environment with
PyTorch and a Transformers release that provides `transformers serve`. Do not
install MatterSim into the main MatRL environment: its `e3nn` requirement
conflicts with MACE.

## 2. Start the two services

Choose free GPUs with `nvidia-smi`. In terminal 1, serve the agent model:

```bash
export CUDA_VISIBLE_DEVICES=0
.model-env/bin/python scripts/serve_matrl_model.py \
  models/Qwen3.5-9B-MatRL-MT-RL \
  --dtype bfloat16 --model-timeout -1
```

The wrapper enables extraction of the checkpoint's XML tool calls into the
OpenAI-compatible `tool_calls` field. It updates `tokenizer_config.json` and
keeps the original as `tokenizer_config.json.before-matrl-xml`. To test raw
model output without extraction, add `--no-xml-tool-schema`; running the
wrapper normally re-enables it.

Confirm OpenAI-format tool calls:

```bash
.venv/bin/python scripts/smoke_openai_tool_call.py
```

In terminal 2, serve the tracked MatterSim band-gap head:

```bash
export CUDA_VISIBLE_DEVICES=1
.mlip-envs/mattersim/bin/python scripts/band_gap_server.py \
  --host 127.0.0.1 --port 8306 --device cuda
curl -s http://127.0.0.1:8306/health
```

The health response must report `bandgap-mattersim` and `ready: true`.

## 3. Run one strict rollout

In terminal 3:

```bash
export OPENAI_API_KEY=local
export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap
export CHGNET_DEVICE=cpu
export MACE_DEVICE=cpu

.venv/bin/vf-eval matrl-multiturn \
  --provider openai \
  --api-base-url http://localhost:8000/v1 \
  --model models/Qwen3.5-9B-MatRL-MT-RL \
  --num-examples 1 --rollouts-per-example 1 --max-concurrent 1 \
  --max-tokens 2048 --temperature 1.15 --save-results \
  --output-dir runs/smoke-pb-free-perovskite-strict \
  --env-args '{
    "pb_free_perovskite_eval_n": 1,
    "property_tools": true,
    "strict_application_submit": true,
    "max_turns": 10,
    "max_evaluations": 6,
    "band_gap_budget": 8,
    "max_eval_rows": 1
  }'
```

An accepted submission must be Pb-free, ternary ABX3, and have earlier
successful `evaluate_structure` and then `predict_band_gap` records (the gap
must be predicted on the relaxed structure). Scientific success additionally
requires `e_above_hull < 0.1`, similarity below `0.9`, and absolute gap error
at most `0.2 eV`. Score the run:

```bash
.venv/bin/python scripts/pb_free_perovskite_eval.py \
  runs/smoke-pb-free-perovskite-strict \
  --out runs/smoke-pb-free-perovskite-strict/app
```

`summary.json` is the protocol's minimum report; `candidates.jsonl` has one
row per rollout.

For a six-rollout pilot, set `pb_free_perovskite_eval_n` to `2`,
`--num-examples` to `6`, and use a new output directory.
