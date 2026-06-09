# mat-rl

MatRL: [Prime Intellect `verifiers`](https://github.com/PrimeIntellect-ai/verifiers) environments for LLM crystal-structure RL — **single-turn baseline** (`matrl`) and **multi-turn ReAct agent** (`matrl-multiturn`).

May 26 spec: [`plans/MatRL_Project_Definition_May26.md`](plans/MatRL_Project_Definition_May26.md).

## Requirements

- **Python 3.10–3.13** (verifiers constraint).
- **CUDA** recommended for CHGNet and MACE (CPU may work but is slow).

## Install

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -e ".[dev]"
```

`verifiers` is pulled from GitHub in `pyproject.toml` (some PyPI indexes expose an unrelated `verifiers` stub).

## API keys / configuration (`.env`)

Copy [`.env.example`](.env.example) to `.env` and fill in the values you need (at minimum, `MP_API_KEY`):

```bash
cp .env.example .env
$EDITOR .env  # paste your Materials Project API key
```

`.env` is gitignored. The repo auto-loads it on `import matrl` (via `python-dotenv`), anchored to the repo root, so the keys are picked up regardless of which directory you run `vf-eval` / scripts from. An explicit shell `export MP_API_KEY=...` always wins over the file (override=False).

## Environment variables

| Variable | Purpose |
|----------|---------|
| `MP_API_KEY` | [Materials Project](https://next-gen.materialsproject.org/) API key for convex-hull / formation energies (`pymatgen.ext.matproj.MPRester`) and `ReferenceDB` lookups. |
| `MACE_MODEL_PATH` | Optional path or URL to a MACE checkpoint; defaults to **mace-mp-0b medium** (see [`matrl/evaluators/mace_wrapper.py`](matrl/evaluators/mace_wrapper.py)). |
| `MACE_DEVICE` | Torch device for MACE (default `cuda`). |
| `MATRL_MP20_DATASET` | Optional Hugging Face dataset id for MP-20 (default `nimashoghi/mp20`; the canonical `Materials-Project/MP-20` is no longer on the Hub). |
| `MATRL_CACHE_DIR` | Directory for the on-disk parquet cache of built `{prompt, answer}` rows (default `cache/mp20/`). First full build (~30 min) writes the cache; subsequent runs load in seconds. Drop `cache/` from `.gitignore` and commit if you want to share the cache. |
| `MATRL_REBUILD_CACHE` | Set to `1` to ignore an existing cache and rebuild (use after the source dataset changes). |
| `MATRL_WBM_PARQUET` | Path to a **WBM** (Matbench-style) parquet file. When set, **`eval_dataset` is built from WBM** (OOD); when unset, eval uses MP-20 (`eval_split`). |
| `MATRL_WBM_N` | Max number of WBM prompts to include after filtering (default `1000`). |
| `MATRL_WBM_SEED` | RNG seed for shuffling / subsampling WBM (default `0`). |
| `MATRL_WBM_MAX_ATOMS` | Skip structures with more than this many sites (default `20`, aligned with MP-20 cap). |
| `MATRL_WBM_STEPS` | Optional substitution rounds to keep, e.g. `4,5` or inclusive range `3-5` (parsed from `material_id` like `wbm-4-…`). Unset = all rounds. |

## Datasets

- **Train:** MP-20 via Hugging Face (`build_mp20_dataset` in [`matrl/data/targets.py`](matrl/data/targets.py)).
- **In-distribution eval:** MP-20 `val` (or another split) when **`MATRL_WBM_PARQUET` is unset**.
- **OOD eval:** [WBM](https://matbench-discovery.materialsproject.org/data/wbm) initial structures. Download a slimmed parquet from the `nimashoghi/wbm` Hugging Face mirror with:
  ```bash
  python scripts/download_wbm.py
  # writes data/wbm/wbm-initial-structures.parquet (~48 MB, 256,963 rows)
  ```
  Then set `MATRL_WBM_PARQUET=data/wbm/wbm-initial-structures.parquet` in `.env`, or pass `wbm_parquet="…"` directly to `load_environment`. Substitution-step distribution: round 1 (61k) / 2 (53k) / 3 (79k) / 4 (40k) / 5 (23k).

Programmatic example:

```python
from matrl.envs.stability_single_turn import load_environment

env = load_environment(
    wbm_parquet="/path/to/wbm-initial-structures.parquet",
    wbm_n=2000,
    wbm_steps=[4, 5],  # harder OOD slice; omit for all steps
)
```

Supported structure columns per row: `initial_structure` (preferred), `structure`, or `computed_structure_entry["structure"]`.

## Prime CLI

The `verifiers` dependency does not install the **`prime`** CLI. Install it separately (see [Prime Intellect docs](https://docs.primeintellect.ai/)) if you want `prime env install` / `prime eval run`.

After `pip install -e .`, two environments are available:

| Env id | Module | Action |
|--------|--------|--------|
| `matrl` | [`matrl/envs/stability_single_turn.py`](matrl/envs/stability_single_turn.py) | Single XML response (`<reasoning>` + `<structure>`) |
| `matrl-multiturn` | [`matrl/envs/stability_multi_turn.py`](matrl/envs/stability_multi_turn.py) | 6 tools: retrieve / propose / substitute / check_novelty / evaluate / submit |

Evaluation:

```bash
prime eval run matrl
prime eval run matrl-multiturn
```

Post-process S.U.N. metrics (when results include serialized structures):

```bash
python scripts/aggregate_sun_metrics.py path/to/results.jsonl
```

Use `-n` / `-r` for example and rollout counts, `-m` for the model id, and `-t` or `-S` for max tokens (Wyckoff outputs can be long; **TODO(decision):** set a safe cap in config). Defaults for `num_examples` and `rollouts_per_example` live under `[tool.verifiers.eval]` in [`pyproject.toml`](pyproject.toml).

For Hub-style layouts, `prime env install <name> -p ./environments` installs from a folder; this repo uses a **root** Python package instead, so local workflow is **`pip install -e ".[dev]"`** (or `uv pip install -e ".[dev]"`).

Smoke without `prime`:

```bash
python -c "from matrl.envs.stability_single_turn import load_environment; e=load_environment(max_train_rows=2,max_eval_rows=2); print(e)"
```

(Loads real CHGNet/MACE weights — use the pytest smoke test with mocks for a lighter check.)

## SFT data distillation (cold-start)

Two-stage pipeline under `scripts/`:

```bash
# Stage 1: query an OpenAI model on the first N mp20:train prompts;
# save every raw response (success or failure) to JSONL with full metadata.
# Resumable: re-run to top up after partial completion.
python scripts/distill_sft_traces.py \
  --model gpt-5.4-mini --num-prompts 500 \
  --output data/sft/raw_traces.jsonl

# Stage 2: run the matrl rubric on each raw trace and write a
# rejection-sampled subset in SFT chat-messages format.
# Default filter requires the trace's e_above_hull to actually compute
# (CHGNet energy not NaN AND MP hull built), so failed-scoring rows are
# rejected. Override --filter to e.g. accept any validity==1 trace.
python scripts/filter_sft_traces.py \
  --input data/sft/raw_traces.jsonl \
  --output data/sft/filtered_traces.jsonl
```

The filtered JSONL is ready for HF TRL `SFTTrainer` etc. (rows are
`{"messages": [...], "metadata": {...}}`). Cost of Stage 1 with
`gpt-5.4-mini` on 500 prompts is roughly **$0.50–1**.

### Multi-turn tool-trace SFT (teacher rollouts)

Real teacher trajectories through the multi-turn env (native tool calls, real
CHGNet/MP tool results), rejection-sampled on rubric metrics:

```bash
# Stage 1: roll the teacher over mp20:train prompts. The system_prompt_suffix
# nudge raises the explicit-submit rate (the canonical prompt is restored in
# the converted rows, so the nudge never leaks into training data).
vf-eval matrl-multiturn -p openai -m gpt-5.4 -n 300 -r 2 --max-tokens 4096 \
  --save-results --output-dir runs/distill-mt-gpt54 --disable-tui \
  -a '{"eval_split": "train", "system_prompt_suffix": "IMPORTANT: You MUST end the episode by calling submit ..."}'

# Stage 2: filter (explicit submit + validity + stability scored + novel) and
# convert to SFT chat-messages format.
python scripts/convert_rollouts_to_sft.py runs/distill-mt-gpt54/evals/*/*/results.jsonl \
  --output data/sft/multiturn_traces_gpt54.jsonl
```

## Tests

```bash
pytest -m "not integration" -q
```

Integration test (`test_roundtrip_mp20_train`) downloads MP-20 and needs network:

```bash
pytest -m integration -q
```

## Layout

See [`plans/matrl_task0_spec.md`](plans/matrl_task0_spec.md) for the full Task 0 specification.
