# mat-rl

MatRL: [Prime Intellect `verifiers`](https://github.com/PrimeIntellect-ai/verifiers) environments for LLM crystal-structure RL — **single-turn baseline** (`matrl`) and **multi-turn ReAct agent** (`matrl-multiturn`).

May 26 spec: [`plans/MatRL_Project_Definition_May26.md`](plans/MatRL_Project_Definition_May26.md).

## Requirements

- **Python 3.11–3.13** (verifiers constraint).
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
| `MATRL_MLIP_SCORE_URL` | Remote MLIP `/score` endpoint. **When set, replaces local CHGNet as the reward engine** (see [MLIP backends](#mlip-backends)). |
| `MATRL_MLIP_RELAX_URL` | Remote MLIP `/relax` endpoint (needed for the relax-in-reward path). |
| `MATRL_MLIP_EXPECT_BACKEND` | Backend the server on those URLs **must** report (e.g. `equflashv2`). Verified against `/health` at launch; a mismatch raises instead of silently training against the wrong potential. |
| `MATRL_MLIP_TIMEOUT_S` | HTTP timeout for MLIP requests (default `3600`). |
| `MATRL_MLIP_MAX_BATCH` | Max structures coalesced into one `/score` request (default `256`). |
| `MATRL_MLIP_RELAX_MAX_BATCH` | Structures sent in one client relax work list. Default: `512` for TorchSim-autobatched `equflashv2`/`eqv2`/`esen`, `32` otherwise. This is not the GPU-resident batch size. |
| `MATRL_MLIP_RELAX_INFLIGHT` | Concurrent HTTP work lists per relax replica (default `4`). Requests arriving during active GPU work can therefore enter the server's bounded queue. |
| `MATRL_MLIP_SERVER_RELAX_MAX_BATCH` | Maximum compatible structures drained into the next server work list. Backend-aware default: `512` for `equflashv2`/`eqv2`/`esen`, `32` otherwise. `InFlightAutoBatcher` dynamically chooses the resident GPU batch and hot-swaps from this list. |
| `MATRL_MLIP_SERVER_RELAX_QUEUE_CAPACITY` | Maximum structures waiting behind the one GPU worker (default `512`). Excess requests receive retryable backpressure instead of growing memory/latency without bound. |
| `MATRL_EQUFLASHV2_MAX_MEMORY_SCALER` | Optional pre-measured TorchSim memory scaler for EquFlashV2 on the deployed GPU. If unset, server startup probes before `/health` becomes available and prints the measured value plus the exact `export` command for later runs. The value is also available from `GET /stats`. |
| `MATRL_EQUFLASHV2_PROBE_ON_STARTUP` | Set to `0` only to defer an unpinned EquFlashV2 memory probe to the first relaxation (default `1`). Production should leave startup probing enabled so reward workers never pay the probe latency. |
| `MATRL_BAND_GAP_MODEL_PATH` | Optional override for the fine-tuned MatterSim band-gap checkpoint. Defaults to `weights/band_gap.pt`. Read by whichever process holds the model — the band-gap server when one is used. |
| `MATRL_BAND_GAP_URL` | Band-gap server endpoint, e.g. `http://127.0.0.1:8306/band_gap`. Set it whenever the executing env cannot hold MatterSim (any env with mace-torch); unset means load the model in-process. `/health` is derived from it and probed at build time, so a missing server fails the launch rather than the first rollout. |
| `MATRL_BAND_GAP_MAX_BATCH` | Concurrent band-gap tool calls coalesced into one request (default `32`). |
| `MATRL_PROPERTY_DEVICE` | Device for in-process MatterSim property models (default: `cuda` when available). |

The optional in-process property tools are enabled with
`load_environment(property_tools=True)`.

`calculate_bulk_modulus` runs its elastic workflow on **the same MLIP that
computes the reward** (`build_reward_engine()` — the remote MLIP in production,
local CHGNet otherwise), not on a second potential: the strained cells are
scored through that engine's own batched `/score`, on the structure that engine
relaxed. An elastic constant is the curvature of an energy surface at a
minimum, so fitting it with a different potential than the one that found the
minimum describes a different material than the one the reward pays on. It
needs only `atomistics>=0.3.8` (`uv pip install atomistics` — it resolves
against the existing environment without touching torch/e3nn) and reports the
backend it used in the tool result (`"mlip": "equflashv2"`).

`predict_band_gap` has no MLIP counterpart — no reward engine predicts band
gaps — so it stays a fine-tuned MatterSim backbone. Its consistency with
training is in the geometry: the tool feeds it the reward engine's relaxed
structure.

MatterSim requires `e3nn>=0.5` while this project's MACE dependency pins
`e3nn==0.4.4`, so they cannot share an interpreter. **Serve it instead** — the
same split the MLIP fleet already uses, which leaves the training env needing
no MatterSim, no e3nn upgrade and no matching torch:

    # co-located with the reward engine on ONE GPU (the head is <1 GB;
    # bandgap listed first so equflashv2's capacity probe sees it resident):
    bash scripts/run_mlip_servers.sh --backends bandgap equflashv2 --gpus 7,7
    export MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap

The server is `scripts/band_gap_server.py` on port 8306, running out of
`.mlip-envs/mattersim` (`uv pip install "mattersim>=1.2.3" fastapi uvicorn`).
Concurrent tool calls are coalesced into one request per round trip, and
`--status` reports it alongside the MLIP fleet. Without `MATRL_BAND_GAP_URL`
the model is loaded in-process, which only works in an environment that has
MatterSim and therefore no mace-torch.

## Property-conditioned prompts (band-gap targets)

PLaID++-style conditioning: the condition is a sentence in the prompt, and the
target is the source MP-20 row's own PBE band gap — so every prompt has at
least one real structure achieving it, and target, in-rollout tool
(`predict_band_gap`) and grader are all the same served head.

- **Data**: `load_environment(band_gap_frac=...)` makes that fraction of MP-20
  rows band-gap-target prompts (composition left free;
  `info.target_type == "band_gap"` with the same `target_band_gap` /
  `band_gap_tolerance` keys as the application track). `band_gap_min_ev`
  filters near-metallic sources (~half of MP-20; "gap near 0.00" is a trivial
  target). `band_gap_frac=1.0` declares a pure property track: rows without a
  usable target are dropped instead of falling back to element_set.
- **Reward**: `band_gap_target_reward` — 1.0 inside +/-tol, linear to 0 at
  3x tol, gated on validity and a finite relaxed e_above_hull, scored on the
  relaxed structure by the served band-gap head. Weight 0 by default (skipped
  entirely, like the other property rewards); enable with
  `rubric_weight_overrides = { band_gap_target = ... }` on runs that carry
  `band_gap_frac > 0`. Logs `band_gap_pred` / `band_gap_hit` /
  `band_gap_target_abs_err` into rollout state.
- **Eval tracks**: `st_prop` / `mt_prop` in `run_eval_grid.sh` (opt-in, like
  the app tracks): MP-20 test rows, `band_gap_frac=1.0`,
  `band_gap_min_ev=0.5`. Post-hoc hit-rate accounting can reuse the
  application-track scorer — the info keys match by design.

Bulk-modulus conditioning is the natural follow-up but needs target sourcing
first: MP-20 rows carry no modulus, so targets must be enriched (MP `k_vrh`
where available, or the reward-MLIP elastic fit — ~10 s/structure, fine for an
eval-track-sized pool, days for the full train split).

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

## MLIP backends

The reward engine and the evaluation judges are deliberately **different
models**: the policy is trained against one potential and scored by held-out
potentials it never saw, so a SUN number can't be an artifact of hacking the
reward model. The exact set in use is pinned under **Training & evaluation
setting** below.

| Role | Backend | Port | Why |
|------|---------|------|-----|
| **Training reward** | `equflashv2` (Samsung GGNN EquFlashV2-OAM) | 8300 | OAM training data → MP-hull-compatible reference; fastest *per-structure* relaxer of the six (flashTP kernels) — the metric that matters because the reward relax path is serial (batch 1). Also reported at eval as an in-distribution reference. |
| **Test judge** | `orb-mpa` (ORB v3 conservative-inf-**mpa**) | 8301 | MPtrj+sAlex reference. Use the *mpa* variant against the MP hull — the `orb` (OMat24) variant sits ~85 meV/atom off. |
| **Test judge** | `eqv3` (EquiformerV3, omat24-mptrj-salex) | 8302 | Independent architecture + fork; serial relax only. |
| **Test judge** (optional) | `esen` (eSEN-30M-OAM) | 8303 | The PLaID-comparable reference judge. Built and available, but **not in the current ensemble** (see Training & evaluation setting). |

One warm process per backend, one GPU each (conflicting torch/fairchem pins
never share a process). Build the venvs once, then launch the fleet:

```bash
bash scripts/setup_local_mlip_env.sh equflashv2 orb-mpa eqv3 esen   # one-time
bash scripts/run_mlip_servers.sh                    # 4 backends, last 4 GPUs
bash scripts/run_mlip_servers.sh --gpus 4,5,6,7     # explicit placement
bash scripts/run_mlip_servers.sh --status           # health + compute so far
bash scripts/run_mlip_servers.sh --stop
```

On NCSA Delta, use the dedicated wrapper. It keeps Delta environments and
caches separate, bootstraps `uv` locally when the cluster has no module, and
builds CUDA extensions for H200 (`sm_90`). The backend dependency recipes are
still shared with the Modal-mirrored setup above:

```bash
bash scripts/delta_mlip.sh setup equflashv2   # training backend only
bash scripts/delta_mlip.sh start-training     # one allocated GPU, index 0
bash scripts/delta_mlip.sh status
```

The Delta wrapper pins EquFlashV2's TorchSim memory scaler to `220000`, a
conservative value calibrated on an H200 using 1,000 real PLaID structures.
Use `scripts/slurm_test_equflash_autobatcher.sh` to repeat that capacity sweep,
or `scripts/slurm_smoke_mlip_rollouts.sh` for a two-H200 Qwen3.5-4B rollout
smoke test through the real `evaluate_structure` tool path.

**Training** points matrl at the equflashv2 server. `MATRL_MLIP_EXPECT_BACKEND`
makes the launch *fail* if that port is serving anything else — without it, a
stale judge server on 8300 would silently train the policy against the wrong
reward:

```bash
export MATRL_MLIP_SCORE_URL=http://127.0.0.1:8300/score
export MATRL_MLIP_RELAX_URL=http://127.0.0.1:8300/relax
export MATRL_MLIP_EXPECT_BACKEND=equflashv2
```

**Testing** relaxes every structure for up to 500 steps at `fmax=0.02` through
all three held-out judges in parallel (one HTTP fan-out, each judge on its own
GPU), reporting a SUN row per judge plus unanimous/majority consensus:

```bash
.venv/bin/python scripts/sun_from_eval.py --judges mt:runs/eval-X/mt_id
.venv/bin/python scripts/sun_from_eval.py \
    --judges orb-mpa@http://n1:8301,esen@http://n2:8303 st:runs/eval-Y/st_id
```

### Training & evaluation setting

The current (r3) protocol — what "train" and "test" concretely mean here:

- **Training reward:** `equflashv2` (EquFlashV2-OAM, port 8300). The policy is
  optimized against this potential *only*. It is the fastest per-structure
  relaxer of the fleet, which matters because the in-rollout reward path
  relaxes one structure per request, served **serially** (batch size 1) — the
  client only micro-batches energy-only `score` calls, not `relax_score`, so
  reward relaxes do not batch no matter how concurrent the rollouts are.
- **Held-out evaluation judges:** `orb-mpa` (8301) **+** `eqv3` (8302). Neither
  is the training reward, so their agreement — and the unanimous/majority
  **consensus** across them — is the anti-reward-hacking signal.
- **Reference column:** `equflashv2` is *also* scored at eval time and reported
  next to the judges, but as an **in-distribution reference, not a held-out
  judge** (it is the reward). The headline read is the **gap between
  equflashv2 and the held-out judges**: a large gap flags reward-hacking.
- `esen` (8303) stays built and available but is **not in the current
  ensemble**.

**SUN reporting convention.** Single-turn and multi-turn are always reported
**separately** (never merged), per judge — columns `equflashv2` (reference) |
`orb-mpa` | `eqv3` | held-out consensus — broken out by track
(id / ood / uncond / app), for the **base model first, then the Gemini
teacher** (identical layout so they're directly comparable). Clean tables live
in `results/<model>/` (`sun.md`, `reward_speed.md`, `raw/`), kept distinct from
raw `runs/` output.

Run the held-out judges (+ the equflashv2 reference column) for this protocol:

```bash
.venv/bin/python scripts/sun_from_eval.py --relax \
    --judges equflashv2@http://127.0.0.1:8300,orb-mpa@http://127.0.0.1:8301,eqv3@http://127.0.0.1:8302 \
    mt:runs/eval-X/mt_id st:runs/eval-X/st_id
```

### Measuring compute and time

Three levels, all without an external profiler:

1. **Per-request** — every `/score` and `/relax` response carries `wall_s`
   (the model's own compute for that batch).
2. **Per-server, cumulative** — `GET /stats` on any backend returns request and
   structure counts, per-structure latency percentiles (p50/p90/p99), busy
   GPU-seconds, GPU utilization fraction and peak GPU memory for that process.
   `relax_dispatcher` separately reports logical HTTP requests versus physical
   GPU batches, plus the largest number of requests coalesced into one batch.
   `run_mlip_servers.sh --status` prints it for the whole fleet.
3. **Head-to-head** — [`scripts/bench_mlip_servers.py`](scripts/bench_mlip_servers.py)
   fires an identical workload at every running backend **concurrently** and
   tabulates load time, per-structure score/relax cost, batch-scaling curves,
   GPU-seconds attributable to the sweep, and peak memory. Because each backend
   owns a GPU, sweep wall time is the slowest backend, not the sum — the output
   states the serial-vs-parallel comparison explicitly.

```bash
# all four backends, 16 structures, eval-style relax (PLaID: 500 steps/0.02)
.venv/bin/python scripts/bench_mlip_servers.py

# time the RL reward path (full PLaID protocol: 500 steps / fmax 0.02)
.venv/bin/python scripts/bench_mlip_servers.py --n 32 --batches 1,8,32 \
    --steps 500 --fmax 0.02
```

Results land in `report-results/mlip_bench/local-<timestamp>.json`. The client
side is instrumented too: `RemoteMLIPEvaluator.timing_stats()` reports what an
RL run or eval pass spent waiting on the MLIP, split into client wall time
(what the rollout feels) and server compute (the gap is transport overhead) —
`sun_from_eval --judges` prints it per judge.

For cloud GPUs instead of the cluster,
[`scripts/modal_bench_mlips.py`](scripts/modal_bench_mlips.py) benchmarks the
same backends on Modal (one image per model, arms fan out in parallel).

### Where a rollout's time goes

[`scripts/rollout_timing.py`](scripts/rollout_timing.py) breaks rollouts into
LLM time, tool time and rubric time. `verifiers` already records phase and
per-turn spans into every `results.jsonl`, so this works **retroactively on
runs recorded long before the script existed**:

```bash
.venv/bin/python scripts/rollout_timing.py runs/eval-rlmt-800/mt_id
.venv/bin/python scripts/rollout_timing.py "runs/eval-*/mt_id"      # compare arms
.venv/bin/python scripts/rollout_timing.py runs/eval-rlmt-800/mt_id \
    --servers equflashv2@http://127.0.0.1:8300   # reconcile with server /stats
```

What verifiers does *not* record is which **tool** consumed a turn — a 20 s
env span could be `evaluate_structure` (the MLIP), `retrieve_materials` (the
MP API) or `check_novelty`. [`matrl/tools/timing.py`](matrl/tools/timing.py)
closes that gap: each tool is wrapped to accumulate its own wall time into the
rollout state, surfaced as zero-weight `<tool>_s` metrics next to the existing
`<tool>_calls` columns. The wrapper preserves the tool's name, docstring and
signature, so the schema the agent sees is byte-identical — timing observes,
it never changes behaviour. This applies to runs started after it landed;
older runs still get the phase/turn breakdown, and the report says so rather
than printing zeros.

## Application: lead-free perovskites

The project's application setting: discover candidate materials whose
**predicted band gap matches a known lead-containing perovskite's** (within
±0.2 eV) while containing **no lead** — plus the standard S.U.N. requirements.

Reference targets (surrogate-PBE scale, cubic Pm-3m polymorphs): CsPbI3 →
1.50 eV, CsPbBr3 → 2.16 eV, CsPbCl3 → 2.28 eV. Both reference targets and
generated candidates are scored by the **same** surrogate (matgl
`MEGNet-BandGap-mfi-MP-2019.4.1`, PBE fidelity) so its systematic bias
cancels in the difference — that is what makes a ±0.2 eV tolerance meaningful
against a surrogate whose absolute MAE vs DFT is ~0.3 eV. Never compare a
surrogate candidate gap against a DFT/experimental reference number directly.
Properties absent from the MP-20 training data (e.g. optical absorption) are
deliberately out of scope.

```bash
# one-time: band-gap venv (matgl pins its own torch — isolated like the MLIPs)
bash scripts/setup_band_gap_env.sh
# one-time: reference table (targets for the prompts)
.venv/bin/python scripts/pb_free_perovskite_eval.py --build-refs

# run the eval track (n prompts per reference; here 3x160 = 480 rollouts)
# via prime eval with env args: pb_free_perovskite_eval_n = 160

# score it: Pb-free rate (hard constraint), ABX3 rate, |ΔEg|, success rates
.venv/bin/python scripts/pb_free_perovskite_eval.py mt:runs/eval-X/mt_app
.venv/bin/python scripts/pb_free_perovskite_eval.py --tolerance 0.5 mt:...  # sweep
# S.U.N. on the same rollouts: scripts/sun_from_eval.py as usual
```

Success accounting per candidate: Pb-free (hard — a Pb-containing candidate
never counts) → ABX3 stoichiometry → |gap − target| ≤ tolerance; `full_success`
is the conjunction. The `pb_free_perovskite` prompt type routes through
`constraint_satisfied`, so the training reward's hard constraint gate zeroes
Pb-containing candidates automatically if these prompts ever enter training.

## Evaluation

`evals/` is the canonical evaluator — one protocol file, one CLI:

```bash
.venv/bin/python evals/run.py generate <name> --model <weights|api-id> --tracks id,ood,uncond,bandgap,bulk --lineage mt
.venv/bin/python evals/run.py judge <name>      # relax 500/0.02 on every judge, S.U.N. + property hits, consensus
.venv/bin/python evals/run.py report            # results/RESULTS.md
```

Protocol, tracks and guarantees: [`evals/README.md`](evals/README.md).
The 200-step scripts (`scripts/eval_pipeline.sh` & co.) are legacy and only
reproduce `results/RESULTS-legacy-200steps.md`.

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
