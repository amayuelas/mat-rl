# Lead-free perovskites

This track asks the agent for a lead-free ABX3 structure that is stable, novel, and
has a band gap within 0.2 eV of CsPbI3, CsPbBr3 or CsPbCl3. The success criteria and the
origin of the target gaps are in [PB_FREE_PEROVSKITE_PROTOCOL.md](PB_FREE_PEROVSKITE_PROTOCOL.md).

## Run

Install the environments as in the [README](../README.md#install), then start the model
and the servers:

```bash
CUDA_VISIBLE_DEVICES=0 ../prime-rl/.venv/bin/vllm serve amayuelas/Qwen3.5-4B-MatRL-MT-RL \
    --served-model-name eval-model --port 8313 --max-model-len 32768 \
    --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder

bash scripts/run_reward_replicas.sh --replicas 1 --gpus 7 --with-bandgap 7
```

Then, for 512 episodes per reference:

```bash
set -a; . runs/reward_replicas.env; set +a
export OPENAI_API_KEY=local MATRL_XML_REASONING=0

.venv/bin/vf-eval matrl-multiturn -m eval-model -b http://127.0.0.1:8313/v1 -k OPENAI_API_KEY \
    -n 3 -r 512 -c 96 --max-tokens 4096 --save-results --disable-tui \
    --output-dir runs/pb-free-perovskite \
    -a '{"pb_free_perovskite_eval_n": 1, "property_tools": true, "strict_application_submit": true,
         "honest_stability": true, "max_turns": 10, "max_evaluations": 6, "band_gap_budget": 8}'
```

`strict_application_submit` accepts a submission only if it is a lead-free ABX3 structure
that has already been relaxed and then had its band gap predicted.

## Score

```bash
.venv/bin/python scripts/pb_free_perovskite_eval.py runs/pb-free-perovskite \
    --out runs/pb-free-perovskite/app
```

This writes `summary.json` (rates, overall and per reference) and `candidates.jsonl` (one row
per episode). Those of the reported run are in `results/perovskite/`, and the figures are drawn
from them by `ablations/perovskite/`.
