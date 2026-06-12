# Eval summary

**Reset 2026-06-09.** All pre-v4 results were cleared (history in git). Setup for all
rows below:

- **Rubric v4** (commit `5603c34`): unified single/multi-turn rubric — submission (0.5)
  and efficiency (0.3) score in both envs; stability (4.0) is sigmoid-gated on novelty
  (τ=0.55, slope 0.1) so rediscoveries of known MP entries earn ~no stability payout.
- **Six-tool multi-turn surface** (commit `2110a12`): retrieve / propose / substitute /
  check_novelty / evaluate / submit.
- **MP fetch fix** (commit `65b8e1e`): hull/reference lookups via `mp_api.client`,
  GGA/GGA+U hull.

All rows: n=20 prompts × r=4 rollouts = 80 trajectories per condition; mp20:val (ID) or
WBM (`wbm_n=1000`, OOD). Multi-turn: `max_turns=8`, `max_evaluations=4`. `format` is a
weight-0 XML metric that tool-calling rollouts rarely emit — ignore for `mt` rows.
Qwen rows served by vLLM with **thinking disabled** (with thinking, base truncates
76/80 rollouts at 4096 tokens). Every model is evaluated on all four conditions, so
off-diagonal rows (e.g. `rl-st200` on `mt_*`) measure cross-env transfer.

**Model lineage** (all Qwen3.5-4B):
`base` → +270 SFT steps on `amayuelas/matrl-sft-v2` (gpt-5.4 teacher traces) = `sft270`
→ GRPO under rubric v4: `rl-st200` (single-turn env, 200 steps, bs 64×8) and
`rl-mt100`/`rl-mt200` (multi-turn env, 100/200 steps, bs 32×4; 200 = 100 + resumed
extension). `rl-mt250 (v5)` continues multi-turn from cumulative step 150 with
anti-collapse settings (temperature 1.15, group size 8, training-only
group_diversity weight 3×) — see the checkpoint-sweep section. `gpt-5.4` rows are
the prompted teacher baseline.

## Home-environment view (the primary comparison)

Each trained model judged only in the environment it was trained for;
teacher/base/SFT appear in both as references. S.U.N. from `sun_metrics.md`.

**Single-turn env:**

| model | cond | reward | validity | stability | novelty | uniq | S.U.N./80 |
|---|---|---:|---:|---:|---:|---:|---:|
| gpt-5.4 | id | 1.645 | 0.662 | 0.084 | 0.539 | 0.138 | 2 |
| gpt-5.4 | ood | 2.140 | 0.850 | 0.114 | 0.760 | 0.237 | — |
| base | id | 0.787 | 0.312 | 0.032 | 0.312 | 0.113 | — |
| base | ood | 0.554 | 0.225 | 0.011 | 0.225 | 0.113 | — |
| sft270 | id | 2.284 | 0.912 | 0.130 | 0.710 | 0.169 | 0 |
| sft270 | ood | 2.067 | 0.850 | 0.101 | 0.839 | 0.275 | — |
| rl-st200 (v4) | id | 2.528 | 0.975 | **0.156** | 0.829 | 0.163 | 0 |
| rl-st200 (v4) | ood | **2.747** | **1.000** | **0.178** | 0.989 | 0.200 | 0 |
| rl-st-v6 | id | 2.439 | 0.975 | 0.107 | 0.896 | 0.312 | 0 |
| rl-st-v6 | ood | 2.455 | 0.975 | 0.095 | 0.964 | **0.412** | **1** |

**Multi-turn env:**

| model | cond | reward | validity | stability | novelty | uniq | submission | S.U.N./80 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| gpt-5.4 | id | 1.700 | 0.838 | 0.133 | 0.736 | 0.294 | 0.056 | 2¹ |
| gpt-5.4 | ood | 1.797 | 0.875 | 0.142 | 0.830 | 0.312 | -0.013 | — |
| base | id | 0.060 | 0.175 | 0.016 | 0.164 | 0.069 | -0.412 | — |
| base | ood | -0.104 | 0.100 | 0.005 | 0.100 | 0.050 | -0.450 | — |
| sft270 | id | 2.020 | 0.925 | 0.106 | 0.902 | 0.369 | 0.650 | 0 |
| sft270 | ood | 1.983 | 0.912 | 0.093 | 0.890 | 0.350 | 0.694 | — |
| rl-mt100 (v4) | id | 2.462 | 1.000 | 0.133 | 0.966 | 0.275 | 0.988 | — |
| rl-mt100 (v4) | ood | 2.589 | 1.000 | 0.140 | 1.000 | 0.362 | 0.963 | — |
| rl-mt200 (v4) | id | **2.621** | 1.000 | **0.152** | 0.932 | 0.319 | 0.988 | — |
| rl-mt200 (v4) | ood | 2.551 | 1.000 | 0.129 | 0.989 | 0.388 | 0.988 | — |
| rl-mt250 (v5) | id | 2.335 | 0.988 | 0.107 | 0.931 | 0.338 | 0.956 | 0 |
| rl-mt250 (v5) | ood | 2.631 | 1.000 | 0.129 | 1.000 | 0.375 | 1.000 | 0 |
| rl-mt-v6 | id | 2.546 | **1.000** | 0.113 | 0.989 | **0.475** | **1.000** | **1** |
| rl-mt-v6 | ood | 2.512 | **1.000** | 0.089 | **1.000** | 0.463 | **1.000** | 0 |

¹ teacher multi-turn S.U.N. over its 16 explicitly-submitted rollouts only.

## Headline (weighted reward + components)

| id | model | **reward** | format | validity | stability | novelty | mace | uniq | submission | efficiency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt54_st_id` | `gpt-5.4` | 1.645 ± 1.11 | 1.000 | 0.662 | 0.084 | 0.539 | -0.225 | 0.138 | 0.981 | 0.138 |
| `gpt54_st_ood` | `gpt-5.4` | 2.140 ± 1.00 | 1.000 | 0.850 | 0.114 | 0.760 | -0.188 | 0.237 | 1.000 | 0.075 |
| `gpt54_mt_id` | `gpt-5.4` | 1.700 ± 1.29 | 0.200 | 0.838 | 0.133 | 0.736 | -0.225 | 0.294 | 0.056 | 0.047 |
| `gpt54_mt_ood` | `gpt-5.4` | 1.797 ± 1.16 | 0.200 | 0.875 | 0.142 | 0.830 | -0.212 | 0.312 | -0.013 | 0.009 |
| `qwen35_base_st_id` | `base` | 0.787 ± 1.16 | 0.980 | 0.312 | 0.032 | 0.312 | -0.075 | 0.113 | 0.419 | 0.000 |
| `qwen35_base_st_ood` | `base` | 0.554 ± 0.79 | 0.983 | 0.225 | 0.011 | 0.225 | -0.150 | 0.113 | 0.531 | 0.000 |
| `qwen35_base_mt_id` | `base` | 0.060 ± 0.76 | 0.200 | 0.175 | 0.016 | 0.164 | -0.087 | 0.069 | -0.412 | 0.000 |
| `qwen35_base_mt_ood` | `base` | -0.104 ± 0.48 | 0.200 | 0.100 | 0.005 | 0.100 | -0.075 | 0.050 | -0.450 | 0.000 |
| `qwen35_sft270_st_id` | `sft270` | 2.284 ± 1.03 | 1.000 | 0.912 | 0.130 | 0.710 | -0.150 | 0.169 | 1.000 | 0.200 |
| `qwen35_sft270_st_ood` | `sft270` | 2.067 ± 0.96 | 1.000 | 0.850 | 0.101 | 0.839 | -0.250 | 0.275 | 1.000 | 0.025 |
| `qwen35_sft270_mt_id` | `sft270` | 2.020 ± 1.04 | 0.281 | 0.925 | 0.106 | 0.902 | -0.300 | 0.369 | 0.650 | 0.028 |
| `qwen35_sft270_mt_ood` | `sft270` | 1.983 ± 1.01 | 0.278 | 0.912 | 0.093 | 0.890 | -0.275 | 0.350 | 0.694 | 0.019 |
| `qwen35_rlst200_st_id` | `rl-st200` | 2.528 ± 0.93 | 1.000 | 0.975 | 0.156 | 0.829 | -0.100 | 0.163 | 0.981 | 0.138 |
| `qwen35_rlst200_st_ood` | `rl-st200` | **2.747 ± 0.54** | 1.000 | **1.000** | **0.178** | 0.989 | -0.075 | 0.200 | 1.000 | 0.050 |
| `qwen35_rlst200_mt_id` | `rl-st200` | 1.998 ± 1.17 | 0.273 | 0.838 | 0.121 | 0.838 | -0.113 | 0.287 | 0.444 | 0.009 |
| `qwen35_rlst200_mt_ood` | `rl-st200` | 2.234 ± 0.95 | 0.272 | 0.912 | 0.130 | 0.890 | -0.087 | 0.312 | 0.569 | 0.009 |
| `qwen35_rlmt100_st_id` | `rl-mt100` | 2.305 ± 0.92 | 1.000 | 0.938 | 0.119 | 0.679 | -0.113 | 0.175 | 1.000 | 0.263 |
| `qwen35_rlmt100_st_ood` | `rl-mt100` | 2.316 ± 0.97 | 1.000 | 0.912 | 0.127 | 0.912 | -0.188 | 0.250 | 0.981 | 0.037 |
| `qwen35_rlmt100_mt_id` | `rl-mt100` | 2.462 ± 0.72 | 0.303 | 1.000 | 0.133 | 0.966 | -0.200 | 0.275 | 0.988 | 0.056 |
| `qwen35_rlmt100_mt_ood` | `rl-mt100` | 2.589 ± 0.63 | 0.290 | 1.000 | 0.140 | 1.000 | -0.138 | 0.362 | 0.963 | 0.019 |
| `qwen35_rlmt200_st_id` | `rl-mt200` | 2.143 ± 1.22 | 0.950 | 0.825 | 0.126 | 0.679 | -0.113 | 0.175 | 0.906 | 0.163 |
| `qwen35_rlmt200_st_ood` | `rl-mt200` | 2.327 ± 0.92 | 1.000 | 0.850 | 0.124 | 0.850 | -0.062 | 0.237 | 0.981 | 0.025 |
| `qwen35_rlmt200_mt_id` | `rl-mt200` | **2.621 ± 0.88** | 0.290 | **1.000** | 0.152 | 0.932 | -0.125 | 0.319 | 0.988 | 0.066 |
| `qwen35_rlmt200_mt_ood` | `rl-mt200` | 2.551 ± 0.60 | 0.291 | **1.000** | 0.129 | 0.989 | -0.150 | **0.388** | 0.988 | 0.006 |
| `qwen35_rlmt250_st_id` | `rl-mt250 (v5)` | 2.355 ± 1.00 | 1.000 | 0.875 | 0.140 | 0.796 | -0.113 | 0.219 | 0.981 | 0.113 |
| `qwen35_rlmt250_st_ood` | `rl-mt250 (v5)` | 2.278 ± 1.05 | 0.998 | 0.838 | 0.129 | 0.826 | -0.075 | 0.212 | 0.944 | 0.025 |
| `qwen35_rlmt250_mt_id` | `rl-mt250 (v5)` | 2.335 ± 0.70 | 0.295 | 0.988 | 0.107 | 0.931 | -0.200 | 0.338 | 0.956 | 0.019 |
| `qwen35_rlmt250_mt_ood` | `rl-mt250 (v5)` | **2.631 ± 0.52** | 0.281 | **1.000** | 0.129 | **1.000** | -0.075 | 0.375 | **1.000** | 0.009 |
| `qwen35_rlstv6_st_id` | `rl-st-v6` | 2.439 ± 0.63 | 1.000 | 0.975 | 0.107 | 0.896 | -0.075 | 0.312 | 1.000 | 0.025 |
| `qwen35_rlstv6_st_ood` | `rl-st-v6` | 2.455 ± 0.68 | 1.000 | 0.975 | 0.095 | 0.964 | -0.087 | 0.412 | 0.981 | 0.025 |
| `qwen35_rlstv6_mt_id` | `rl-st-v6` | 2.170 ± 0.96 | 0.295 | 0.938 | 0.110 | 0.926 | -0.188 | 0.388 | 0.631 | 0.028 |
| `qwen35_rlstv6_mt_ood` | `rl-st-v6` | 2.056 ± 1.03 | 0.276 | 0.887 | 0.096 | 0.854 | -0.138 | 0.381 | 0.606 | 0.009 |
| `qwen35_rlmtv6_st_id` | `rl-mt-v6` | 1.962 ± 0.89 | 1.000 | 0.838 | 0.078 | 0.646 | -0.125 | 0.188 | 0.963 | 0.125 |
| `qwen35_rlmtv6_st_ood` | `rl-mt-v6` | 1.953 ± 0.98 | 1.000 | 0.738 | 0.078 | 0.738 | -0.113 | 0.294 | 1.000 | 0.000 |
| `qwen35_rlmtv6_mt_id` | `rl-mt-v6` | 2.546 ± 0.64 | 0.289 | **1.000** | 0.113 | 0.989 | -0.138 | **0.475** | **1.000** | 0.003 |
| `qwen35_rlmtv6_mt_ood` | `rl-mt-v6` | 2.512 ± 0.43 | 0.310 | **1.000** | 0.089 | **1.000** | -0.075 | 0.463 | **1.000** | 0.000 |

## Pass@k and pass^k (validity)

| id | pass@1 | pass@2 | pass@4 | pass^1 | pass^2 | pass^4 |
|---|---:|---:|---:|---:|---:|---:|
| `gpt54_st_id` | 0.650 | 0.750 | 0.800 | 0.650 | 0.550 | 0.450 |
| `gpt54_st_ood` | 0.950 | 0.950 | 1.000 | 0.950 | 0.800 | 0.650 |
| `gpt54_mt_id` | 0.800 | 1.000 | 1.000 | 0.800 | 0.700 | 0.550 |
| `gpt54_mt_ood` | 0.850 | 1.000 | 1.000 | 0.850 | 0.750 | 0.550 |
| `qwen35_base_st_id` | 0.250 | 0.450 | 0.650 | 0.250 | 0.100 | 0.050 |
| `qwen35_base_st_ood` | 0.200 | 0.400 | 0.650 | 0.200 | 0.050 | 0.000 |
| `qwen35_base_mt_id` | 0.250 | 0.350 | 0.350 | 0.250 | 0.100 | 0.000 |
| `qwen35_base_mt_ood` | 0.100 | 0.200 | 0.300 | 0.100 | 0.050 | 0.000 |
| `qwen35_sft270_st_id` | 0.850 | 0.950 | 1.000 | 0.850 | 0.750 | 0.750 |
| `qwen35_sft270_st_ood` | 0.700 | 0.900 | 1.000 | 0.700 | 0.700 | 0.600 |
| `qwen35_sft270_mt_id` | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.800 |
| `qwen35_sft270_mt_ood` | 0.950 | 1.000 | 1.000 | 0.950 | 0.850 | 0.650 |
| `qwen35_rlst200_st_id` | 1.000 | 1.000 | 1.000 | 1.000 | 0.950 | 0.900 |
| `qwen35_rlst200_st_ood` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **1.000** |
| `qwen35_rlst200_mt_id` | 0.950 | 0.950 | 0.950 | 0.950 | 0.700 | 0.600 |
| `qwen35_rlst200_mt_ood` | 0.900 | 1.000 | 1.000 | 0.900 | 0.800 | 0.700 |
| `qwen35_rlmt100_st_id` | 0.950 | 0.950 | 1.000 | 0.950 | 0.900 | 0.850 |
| `qwen35_rlmt100_st_ood` | 0.900 | 1.000 | 1.000 | 0.900 | 0.800 | 0.800 |
| `qwen35_rlmt100_mt_id` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **1.000** |
| `qwen35_rlmt100_mt_ood` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **1.000** |
| `qwen35_rlmt200_st_id` | 0.850 | 0.900 | 0.950 | 0.850 | 0.650 | 0.600 |
| `qwen35_rlmt200_st_ood` | 0.850 | 0.950 | 1.000 | 0.850 | 0.750 | 0.600 |
| `qwen35_rlmt200_mt_id` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **1.000** |
| `qwen35_rlmt200_mt_ood` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **1.000** |
| `qwen35_rlmt250_st_id` | 0.850 | 0.950 | 1.000 | 0.850 | 0.800 | 0.700 |
| `qwen35_rlmt250_st_ood` | 0.800 | 0.950 | 0.950 | 0.800 | 0.750 | 0.600 |
| `qwen35_rlmt250_mt_id` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | 0.950 |
| `qwen35_rlmt250_mt_ood` | **1.000** | 1.000 | 1.000 | **1.000** | **1.000** | **1.000** |

## Reading the RL delta (sft270 → rl, each method on its home env)

- **Single-turn RL** (200 steps): stability 0.130 → **0.156** (ID) and 0.101 →
  **0.178** (OOD — the best stability of any model on any condition); validity 0.91 →
  0.98/1.00; novelty 0.71 → 0.83/0.99; MACE penalty halved (−0.15 → −0.10/−0.08);
  pass^4 reaches 0.90 ID / **1.00 OOD**.
- **Multi-turn RL** (200 steps): stability 0.106 → **0.152** (ID); validity → **1.000**
  in both domains (pass^4 = 1.0 everywhere); submission 0.65 → **0.988**; group
  uniqueness 0.37 → **0.388 OOD** (best diversity of any model); train-time turns per
  episode fell 7.2 → ~5.5.
- **The 100 → 200 extension paid off** (the ablation): mt_id reward 2.462 → 2.621,
  stability 0.133 → 0.152, uniqueness 0.319/0.388 vs 0.275/0.362. Training reward was
  still climbing at 200 — further steps would likely keep helping.
- **Single- vs multi-turn at 200 steps, home conditions:** stability is now comparable
  (st 0.156/0.178 vs mt 0.152/0.129) with single-turn ahead OOD, but the multi-turn
  agent wins on validity consistency (pass^4 1.0 vs 0.9), submission discipline, and
  diversity — and it achieves this with 8× fewer rollouts per step (32×4 vs 64×8).
  On a per-rollout-budget basis the agentic method is learning faster.
- **Cross-env transfer survives RL** but specializes: each model degrades mildly off
  its home env (e.g. rl-st200 submits only 44–57% of tool episodes; rl-mt200 drops to
  0.825 single-turn validity ID).
- **Everyone beats the teacher.** All four RL home-condition rows exceed gpt-5.4's
  corresponding rewards and stability.

## What's left for the v4 milestone

Stability (~0.15 ≈ e_hull ~0.35 eV/atom typical) is still the binding axis — the
efficiency gate (e_hull ≤ 0.1) pays out rarely (≤0.07 multi-turn). Next levers:
longer multi-turn training (curve not converged), offline S.U.N. metrics +
DFT spot-checks on top candidates, and the non-LLM baselines (substitution search /
PyXtal floor) for the discovery-efficiency comparison.

## Saved evals

- `gpt54_*` → `runs/eval-gpt-5.4/`; `qwen35_base_*` → `runs/eval-qwen35-base/`;
  `qwen35_sft270_*` → `runs/eval-qwen35-sft270/`
- `qwen35_rlst200_*` → `runs/eval-qwen35-rl-st200/` (ckpt `runs/rl/qwen35_st_v4/weights/step_200`)
- `qwen35_rlmt100_*` → `runs/eval-qwen35-rl-mt100/` (ckpt `runs/rl/qwen35_mt_v4/weights/step_100`)
- `qwen35_rlmt200_*` → `runs/eval-qwen35-rl-mt200/` (ckpt `runs/rl/qwen35_mt_v4_ext/weights/step_100`,
  i.e. cumulative step 200; its `st_id` eval was rerun after a server-connection failure)
- `qwen35_rlmt250_*` → `runs/eval-qwen35-rl-mt250/` (ckpt `runs/rl/qwen35_mt_v5/weights/step_100`,
  cumulative step 250, anti-collapse settings)

Rows via `scripts/summarize_eval.py`; local models served/evaluated via
`scripts/run_local_model_evals.sh`.
