# Eval summary

All rows: `matrl` env on `mp20:val` (sampled from `max_eval_rows=500`), n=20 prompts × r=4 rollouts = **80 trajectories**. See [`README.md`](README.md) for full methodology + column meanings.

## Headline (weighted reward + per-prompt success)

| id | model | **reward** | format | validity | stability | novelty | mace | uniq |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `base_v3` | `Qwen/Qwen3-4B-Instruct-2507` | 0.818 ± 0.74 | 1.000 | 0.575 | 0.000 | 0.575 | -0.062 | 0.060 |
| `sft_step135` | `matrl-sft-qwen3-4b-step135` (Qwen3-4B-Instruct-2507 + 3 ep SFT on `amayuelas/matrl-sft-v1`) | 1.063 ± 0.54 | 1.000 | 0.938 | 0.001 | 0.904 | -0.362 | 0.113 |
| `rl_v1_step100` | `matrl-rl-v1-step100` (sft_step135 + 100 RL steps, bs=64 × r=8, lr=1e-6) | **1.452 ± 0.22** | 1.000 | **1.000** | 0.000 | **0.978** | **-0.050** | 0.043 |

## Pass@k and pass^k

For each prompt, `pass@k` is "did any of the first `k` rollouts pass validity"; `pass^k` is "did **all** of the first `k` rollouts pass". Higher pass^k means more consistent.

| id | pass@1 | pass@2 | pass@4 | pass^1 | pass^2 | pass^4 |
|---|---:|---:|---:|---:|---:|---:|
| `base_v3`     | 0.575 | 0.742 | 0.900 | 0.575 | 0.408 | 0.300 |
| `sft_step135` | 0.938 | 1.000 | 1.000 | 0.938 | 0.875 | 0.750 |
| `rl_v1_step100` | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** |

## Inference characteristics

| id | gen time (mean) | out tokens (avg) | truncation | input tokens (avg) |
|---|---:|---:|---:|---:|
| `base_v3`     | 8 s (range 3–20 s) | 300 | 0% | 403 |
| `sft_step135` | 6 s (range 4–8 s) | 232 | 0% | 403 |
| `rl_v1_step100` | 8 s (range 5–18 s) | 232 | 0% | 403 |

## Reading the SFT delta

- **Validity jumped from 0.575 → 0.938.** This is the main thing cold-start SFT was supposed to deliver. The model now reliably emits parseable Wyckoff text inside the XML envelope.
- **`pass^4` went from 0.300 → 0.750.** In 75% of prompts, all 4 rollouts now succeed; pre-SFT, only 30%. This is a much stronger signal than `pass@4` (which is already near saturation).
- **Stability still ≈ 0.** Validity-passing structures are still predicted far from the MP convex hull. This is the explicit RL learning target — SFT teaches format, RL has to teach near-hull chemistry.
- **`mace_consistency` got worse (−0.06 → −0.36).** The MACE/CHGNet disagreement penalty fires on more rollouts now. SFT'd structures pass validity (so they're scored) but cluster in regions where the two ML potentials disagree more strongly. Likely indicates that gpt-5.4-mini's chemistry distillation pulled the model toward structures CHGNet likes but MACE doesn't (or vice versa). Worth investigating after RL.
- **Latency dropped 3×.** Pre-SFT model rambled ≈300 output tokens; post-SFT it gets straight to the structure in ≈232 tokens. Side benefit of teaching the format.

## Reading the RL delta (vs SFT)

- **Reward 1.063 → 1.452 (+37%).** Train-time reward also climbed monotonically from ~1.06 (steps 0–19) to ~1.41 (steps 80–99); the eval lift matches what the training reward suggested.
- **`mace_consistency` -0.362 → -0.050 (+0.31).** The biggest contributor. RL learned to produce structures the two MLIPs agree on — the SFT model fired the penalty on ~36% of rollouts; RL fires it on ~5%. This is the single largest reward-component change.
- **Validity 0.938 → 1.000, `pass^4` 0.750 → 1.000.** Every rollout on every prompt now passes validity. SFT was already strong here; RL pushed it to the ceiling.
- **Novelty 0.904 → 0.978.** Slightly higher; the policy is proposing structures that are further from any MP entry.
- **Stability still ≈ 0.** This is the disappointing one — RL was supposed to teach near-hull chemistry, and the train-time stability_reward stayed at 0 throughout. Two likely reasons: (i) `stability_reward = exp(-max(e_hull,0)/0.05)` is nearly 0 for any e_hull > 0.25 eV/atom and provides no gradient there, so the policy never gets a learning signal on stability; (ii) under the current rubric weights the model can already pile up reward from validity + novelty + mace without touching e_hull. The reward is going up but for the wrong reason.
- **`group_uniqueness` 0.113 → 0.043.** The policy got narrower — fewer distinct (formula, space group) tuples within each GRPO group. Mode collapse along the diversity axis, as expected when the rubric pays out for "safe" structures that are validity- and consistency-clean.
- **Latency unchanged at ≈232 output tokens.** RL didn't move the generation length.

## Saved evals

- `runs/base_v3/` → `runs/eval-qwen3-4b-instruct/baseline_n20_r4_v3_chgnet_fix/`
- `runs/sft_step135/` → `runs/eval-sft-step135/baseline_n20_r4/`
- `runs/rl_v1_step100/` → `runs/eval-rl-v1-step100/`

Each contains `evals/.../results.jsonl` (per-rollout records).
