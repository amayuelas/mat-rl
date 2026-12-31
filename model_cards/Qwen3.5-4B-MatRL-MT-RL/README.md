---
license: apache-2.0
base_model: amayuelas/Qwen3.5-4B-MatRL-MT-SFT
datasets:
- amayuelas/matrl-sft-mt
library_name: transformers
pipeline_tag: text-generation
tags:
- materials-science
- crystal-structure
- tool-use
- agentic
- reinforcement-learning
---

# Qwen3.5-4B-MatRL-MT-RL

Multi-turn reinforcement learning on top of
[`amayuelas/Qwen3.5-4B-MatRL-MT-SFT`](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-SFT), for inorganic crystal discovery. The agent
retrieves known materials, proposes candidates in a Wyckoff representation,
checks novelty, evaluates stability with an interatomic potential, and submits.

## Model family

| | SFT | SFT + RL |
|---|---|---|
| Gemini 3.1 Pro SFT data | [`amayuelas/Qwen3.5-4B-MatRL-MT-SFT`](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-SFT) | [`amayuelas/Qwen3.5-4B-MatRL-MT-RL`](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-RL) |
| Gemini 4 Argon SFT data | [`amayuelas/Qwen3.5-4B-MatRL-MT-SFT-Argon`](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-SFT-Argon) | [`amayuelas/Qwen3.5-4B-MatRL-MT-RL-Argon`](https://huggingface.co/amayuelas/Qwen3.5-4B-MatRL-MT-RL-Argon) |

## Results

S.U.N. (stable, unique, novel) rate in %, given as in-domain / out-of-domain.
In-domain compositions come from the MP-20 validation split and out-of-domain
ones from WBM; 100 prompts x 8 episodes = 800 per task. Structures are relaxed
for up to 500 steps (fmax 0.02) and scored against the Materials Project hull.
"Consensus" requires both Orb-v3 and eSEN to call the structure stable.

| model | submitted | consensus, E_hull ≤ 0 | consensus, E_hull < 0.1 | eSEN, E_hull ≤ 0 | eSEN, E_hull < 0.1 |
|---|---:|---:|---:|---:|---:|
| Qwen3.5-4B (base) | 32.6 / 31.1 | 0.0 / 0.1 | 1.6 / 1.2 | 0.6 / 0.2 | 2.9 / 1.9 |
| SFT | 94.0 / 95.2 | 2.0 / 3.6 | 11.4 / 11.5 | 3.0 / 4.2 | 15.4 / 14.2 |
| **SFT + RL** | **99.4 / 99.8** | **2.8 / 5.4** | **20.5 / 20.1** | **3.9 / 6.9** | **24.4 / 23.0** |
| SFT, Argon data | 89.8 / 90.5 | 4.1 / 6.1 | 23.5 / 20.5 | 4.9 / 7.1 | 27.1 / 23.9 |
| SFT + RL, Argon data | 94.1 / 95.6 | 4.4 / 7.1 | 25.9 / 25.0 | 5.1 / 8.1 | 29.5 / 27.9 |

Orb-v3 was part of the RL reward of the Argon-data RL model, so for that model
only the eSEN columns are held out. For the other models both judges are.

On 10,000 unconditional samples (eSEN, E_hull ≤ 0, novelty against MP-20) 32.4%
are stable and 3.0% are S.U.N.: without a constraint in the prompt the agent
returns to the same structures often.

## Training

| | |
|---|---|
| init | `amayuelas/Qwen3.5-4B-MatRL-MT-SFT` |
| algorithm | GRPO-style, mean-centred advantage, 8 prompts x 16 episodes per step |
| steps | 200 |
| optimizer | AdamW, lr 1e-6, fp32 optimizer state |
| context | 16,384 tokens, up to 2,048 per response |
| sampling | temperature 1.15 |
| episode | 10 turns, 8 stability evaluations |
| prompts | 50% element set, 20% formula, 10% unconditional, 10% band gap, 10% bulk modulus |
| reward | validity, novelty, stability after relaxation (EquFlashV2), credit shared between repeated structures in a group, group diversity, property targets, submission |
| trainer | [prime-rl](https://github.com/PrimeIntellect-ai/prime-rl) |

**Known issue.** The bulk-modulus reward term did not compute during this run: a
dependency was missing in the training environment, so all of its calls failed
and it contributed nothing. The bulk-modulus prompts (10%) were trained only on the
other terms. The S.U.N. and band-gap terms were not affected, but do not read this
model as having been optimized for bulk modulus. Also, in steps ~150-200, 9-15% of each
batch was truncated at the 16,384-token window.

## Usage

The model is an agent: it expects the system prompt and the tools of the
[`matrl-multiturn`](https://github.com/amayuelas/mat-rl) environment
(`retrieve_materials`, `propose_structure`, `substitute_element`,
`check_novelty`, `evaluate_structure`, `predict_band_gap`,
`calculate_bulk_modulus`, `submit`), with up to 10 turns and 8 stability
evaluations per episode. Without the tools it is not expected to be useful.

```bash
vllm serve amayuelas/Qwen3.5-4B-MatRL-MT-RL \
  --max-model-len 32768 \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

Keep thinking enabled. The model was trained with its reasoning in the native
thinking channel, preserved across tool calls; `enable_thinking=false` turns
that off. The image/video processor configs are included because vLLM requires
them for this model class even for text-only serving.

## Limitations

- Stability comes from machine-learned interatomic potentials, not DFT. Treat
  outputs as candidates to verify, not as confirmed materials.
- Property predictions made during an episode come from surrogate models.
- Trained on cells of at most 20 atoms.
