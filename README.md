# MatRL

An LLM agent that searches for new inorganic crystals with computational tools,
and the code to train it: a multi-turn environment, SFT on teacher episodes,
reinforcement learning with a reward that scores a group of attempts together,
and an evaluation that uses interatomic potentials held out from training.

Given a prompt (a set of elements, a formula, a band-gap range, or nothing), the
agent looks up known materials, proposes structures in a Wyckoff representation,
edits them, checks novelty, relaxes them with an interatomic potential, predicts
their band gap, and submits one.

## Models

| | SFT | SFT + RL |
|---|---|---|
| SFT data from Gemini 3.1 Pro | [Qwen3.5-4B-MatRL-MT-SFT](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-SFT) | [Qwen3.5-4B-MatRL-MT-RL](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-RL) |
| SFT data from Gemini 4 Argon | [Qwen3.5-4B-MatRL-MT-SFT-Argon](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-SFT-Argon) | [Qwen3.5-4B-MatRL-MT-RL-Argon](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-RL-Argon) |

Data:

- [matrl-sft-mt](https://huggingface.co/datasets/amayuelas/matrl-sft-mt): the 1,123 Gemini 3.1 Pro SFT episodes
- [matrl-sft-mt-argon](https://huggingface.co/datasets/amayuelas/matrl-sft-mt-argon): the 1,312 Gemini 4 Argon SFT episodes
- [matrl-structures](https://huggingface.co/datasets/amayuelas/matrl-structures): the generated structures, before and
  after relaxation with each potential

Everything is in one [Hugging Face collection](https://huggingface.co/collections/amayuelas/matrl-6b363e4c95c8d86d8256bf84).

S.U.N. (stable, unique, novel) rate in %, in-domain (MP-20) / out-of-domain (WBM),
800 episodes each. A structure is stable only if both Orb-v3 and eSEN agree.

| model | submitted | E_hull ≤ 0 | E_hull < 0.1 eV/atom |
|---|---:|---:|---:|
| Qwen3.5-4B (base) | 32.6 / 31.1 | 0.0 / 0.1 | 1.6 / 1.2 |
| SFT | 94.0 / 95.2 | 2.0 / 3.6 | 11.4 / 11.5 |
| SFT + RL | 99.4 / 99.8 | 2.8 / 5.4 | 20.5 / 20.1 |
| SFT, Argon data | 89.8 / 90.5 | 4.1 / 6.1 | 23.5 / 20.5 |
| SFT + RL, Argon data | 94.1 / 95.6 | 4.4 / 7.1 | 25.9 / 25.0 |
| GLM-5.3 Flash | 98.4 / 99.5 | 1.1 / 2.0 | 11.2 / 10.2 |
| Gemini 3.1 Pro | 99.2 / 99.8 | 4.1 / 6.0 | 21.2 / 20.6 |
| Gemini 4 Argon | 99.4 / 99.0 | 8.5 / 10.2 | 37.5 / 30.4 |

Orb-v3 is part of the RL reward of the Argon-data RL model, so only eSEN is held out
for that row. Per-judge numbers are in [`results/RESULTS.md`](results/RESULTS.md).

There are also configs and results for a 9B model trained with the Argon recipe
(`configs/*/9b_argon.toml`, `results/*-argon-9b*`). Its weights are not released.

## Install

Python 3.11-3.13. A GPU is needed for everything except the unit tests.

```bash
git clone https://github.com/amayuelas/mat-rl && cd mat-rl
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
cp .env.example .env                                    # then set MP_API_KEY
.venv/bin/python scripts/download_mp_phase_diagram.py   # frozen Materials Project hull, 220 MB
.venv/bin/python scripts/download_wbm.py                # out-of-domain prompts, 48 MB
.venv/bin/python -m pytest -m "not integration" -q
```

`MP_API_KEY` is a free [Materials Project key](https://next-gen.materialsproject.org/api).
Without it, novelty and stability cannot be computed.

The potentials have conflicting dependencies, so each one is served over HTTP from
its own environment (requires [`uv`](https://docs.astral.sh/uv/)):

```bash
bash scripts/setup_local_mlip_env.sh equflashv2 orb-mpa esen
bash scripts/setup_band_gap_env.sh
```

| server | role | port |
|---|---|---|
| `equflashv2` | the agent's stability tool and the training reward | 8300 |
| `orb-mpa` | Orb-v3, evaluation (and second opinion in the Argon-data reward) | 8301 |
| `esen` | eSEN-30M-OAM, evaluation | 8303 |
| `bandgap` | MatterSim band-gap head (`weights/band_gap.pt`), the agent's band-gap tool | 8306 |

SFT, RL and local model serving use [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl),
which has its own environment. We used commit `0695f9caa`. Install it following its
documentation, then add this package and what the reward needs:

```bash
export PRIME_RL_ROOT=/path/to/prime-rl      # default: ../prime-rl
uv pip install --python $PRIME_RL_ROOT/.venv/bin/python --no-deps -e . "atomistics>=0.3.8"
uv pip install --python $PRIME_RL_ROOT/.venv/bin/python pymatgen pyxtal mp-api python-dotenv chgnet mace-torch
```

The environment server, and so the reward, runs inside prime-rl's environment: a package that
is only installed in `.venv` is not available to the reward.

## Evaluate a model

```bash
bash scripts/run_mlip_servers.sh --backends equflashv2,orb-mpa,esen,bandgap --gpus 7,6,5,7

.venv/bin/python evals/run.py generate my-eval \
    --model amayuelas/Qwen3.5-4B-MatRL-MT-RL \
    --tracks id,ood --lineage mt --no-xml-reasoning --gpus 0
.venv/bin/python evals/run.py judge my-eval      # relax, S.U.N., consensus
.venv/bin/python evals/run.py report             # results/RESULTS.md
```

Use `--no-xml-reasoning` with these models: they reason in the native thinking
channel. API models run with `--mode gemini` or `--mode openrouter`. The protocol is in
[`evals/protocol.toml`](evals/protocol.toml) and explained in
[`evals/README.md`](evals/README.md).

## Train

The launchers were written for one node with 8 A100 40 GB GPUs.

**SFT data.** Put the published episodes where the config expects them, or
collect new ones:

```bash
hf download amayuelas/matrl-sft-mt --repo-type dataset --local-dir datasets/gemini31
hf download amayuelas/matrl-sft-mt-argon --repo-type dataset --local-dir datasets/argon

# or: 2,000 teacher episodes, filtered, balanced and cut to the context length
bash scripts/run_reward_replicas.sh --replicas 6 --gpus 0,1,2,3,4,5 --with-bandgap 5
MODEL=gemini-3.1-pro-preview NAME=gemini31 bash scripts/collect_mt_sft.sh
```

**SFT and RL.**

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_sft.sh configs/sft/4b_gemini31.toml
bash scripts/run_rl.sh configs/rl/4b_gemini31.toml
```

`--dry-run` after the config validates it without starting anything.

| config | trains |
|---|---|
| `sft/4b_gemini31`, `rl/4b_gemini31` | the Gemini 3.1 Pro pair |
| `sft/4b_argon`, `rl/4b_argon` | the Gemini 4 Argon pair |
| `rl/4b_argon_plain` | plain-RL ablation: no diversity term, shared credit or history |
| `sft/9b_argon`, `rl/9b_argon` | the 9B model |

To start RL from a released SFT model, download it to the path in `[model] name`.

Reward terms fail softly: a broken one logs a warning per episode and contributes zero
while the run looks healthy. `run_rl.sh` therefore runs
`scripts/check_reward_components.sh`, which makes a real computation with each term, before
training. We added it after our own Gemini 3.1 Pro RL run, in which the bulk-modulus term
never computed because `atomistics` was missing from prime-rl's environment. That model was
trained without a bulk-modulus signal. The Argon-data runs were not affected.

## Reproduce the analyses

| result | code | input included |
|---|---|---|
| S.U.N. bars, ID and OOD | `analysis/id_ood_bars.py` | yes |
| unconditional S.U.N., PLaID++ protocol | `analysis/uncond_mp20_sun.py`, `analysis/uncond_validity.py` | results only |
| band-gap counts | `analysis/bandgap_table.py`, `analysis/megnet_bandgap.py` | results only |
| turn limit | `ablations/turn_limit/` | plot data |
| search budget (best of k) | `analysis/best_of_n.py`, `analysis/best_of_n_panel.py` | plot data |
| reaction to tool feedback, tool usage | `analysis/feedback_gradient.py`, `analysis/tool_usage.py` | results only |
| lead-free perovskites | `scripts/pb_free_perovskite_eval.py`, `ablations/perovskite/` | yes |
| episode figures | `scripts/plot_trajectory.py` | no |
| DFT check (Quantum ESPRESSO) | `scripts/dft_calibrate.py`, `scripts/score_selfconsistent.py` | no |

"Plot data" means that the figure can be drawn from the files here, and "results only" that the
final numbers are here; recomputing them needs the episodes or relaxed structures that
`evals/run.py` writes (the relaxed structures are also in `matrl-structures`, in Parquet). In `results/`, `sft-mt-r9` and `rl-mt-r9-200` are the Gemini 3.1 Pro
pair, and `sft-mt-argon-4b` and `rl-mt-argon-4b-300` the Gemini 4 Argon pair.

MEGNet needs its own environment:

```bash
uv venv --python 3.11 .mlip-envs/bandgap
uv pip install --python .mlip-envs/bandgap/bin/python matgl pymatgen
```

The perovskite application is described in
[`docs/PB_FREE_PEROVSKITE_QUICKSTART.md`](docs/PB_FREE_PEROVSKITE_QUICKSTART.md).

## Layout

```
matrl/                  environments, tools, reward, Wyckoff parser, S.U.N. metrics
matrl_multiturn/        entry point of the multi-turn environment for verifiers
evals/                  evaluation: generate, judge, report
configs/                SFT and RL configs
scripts/                servers, data collection, launchers, DFT
analysis/, ablations/   analyses and figures
results/                evaluation results
data/property_targets/  band-gap and bulk-modulus targets for the property prompts
model_cards/            cards of the released models
tests/
```

`matrl` also has a single-turn environment (`matrl/envs/stability_single_turn.py`), which the
released models do not use.

## Limitations

Stability is predicted by machine-learned potentials. Treat the structures as candidates to
verify with DFT and experiment, not as confirmed materials.

## License

The code is released under the [MIT license](LICENSE). The property targets are derived from
MP-20 and the [Materials Project](https://materialsproject.org) (CC BY 4.0). The potentials are
downloaded from their authors and keep their own licenses; check them before commercial use.
