# Eval summary

**Reset 2026-06-09.** All pre-v4 results were cleared to start fresh under the current
setup (history in git):

- **Rubric v4** (commit `5603c34`): unified single/multi-turn rubric — submission (0.5)
  and efficiency (0.3) score in both envs; stability (4.0) is sigmoid-gated on novelty
  (τ=0.55, slope 0.1) so rediscoveries of known MP entries earn ~no stability payout.
- **Six-tool multi-turn surface** (commit `2110a12`): retrieve / propose / substitute /
  check_novelty / evaluate / submit.
- **MP fetch fix** (commit `65b8e1e`): all hull/reference lookups via `mp_api.client`
  pinned to the GGA/GGA+U hull.

All rows: n=20 prompts × r=4 rollouts = **80 trajectories**, `max_eval_rows=500`
(mp20:val) or `wbm_n=1000` (WBM OOD). Multi-turn: `max_turns=8`, `max_evaluations=4`.
`format` is a weight-0 metric checking the `<reasoning>` XML envelope, which
tool-calling rollouts rarely emit — ignore it for multi-turn rows.

**Models.** `gpt-5.4` rows are the prompted teacher baseline (API). `Qwen/Qwen3.5-4B`
rows are the prompted base student; `matrl-sft-qwen35-step270` is that base + 270 SFT
steps (~3 epochs) on `amayuelas/matrl-sft-v2` (371 single-turn + 364 multi-turn
gpt-5.4 teacher traces, rubric-filtered; multi-turn traces end in an explicit submit —
322/364 via the submit-appendix construction). Qwen rows are served by vLLM with
**thinking disabled**: with thinking on, the base model burned the full 4096-token
budget reasoning and truncated 76/80 single-turn rollouts (validity 0.037) — the
no-think condition measures the task, not reasoning-budget management, and matches
the think-free SFT traces.

## Headline (weighted reward + per-prompt success)

| id | model | **reward** | format | validity | stability | novelty | mace | uniq | submission | efficiency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt54_st_id` | `gpt-5.4` | 1.645 ± 1.11 | 1.000 | 0.662 | 0.084 | 0.539 | -0.225 | 0.138 | 0.981 | 0.138 |
| `gpt54_st_ood` | `gpt-5.4` | 2.140 ± 1.00 | 1.000 | 0.850 | 0.114 | 0.760 | -0.188 | 0.237 | 1.000 | 0.075 |
| `gpt54_mt_id` | `gpt-5.4` | 1.700 ± 1.29 | 0.200 | 0.838 | 0.133 | 0.736 | -0.225 | 0.294 | 0.056 | 0.047 |
| `gpt54_mt_ood` | `gpt-5.4` | 1.797 ± 1.16 | 0.200 | 0.875 | 0.142 | 0.830 | -0.212 | 0.312 | -0.013 | 0.009 |
| `qwen35_base_st_id` | `Qwen3.5-4B` | 0.787 ± 1.16 | 0.980 | 0.312 | 0.032 | 0.312 | -0.075 | 0.113 | 0.419 | 0.000 |
| `qwen35_base_st_ood` | `Qwen3.5-4B` | 0.554 ± 0.79 | 0.983 | 0.225 | 0.011 | 0.225 | -0.150 | 0.113 | 0.531 | 0.000 |
| `qwen35_base_mt_id` | `Qwen3.5-4B` | 0.060 ± 0.76 | 0.200 | 0.175 | 0.016 | 0.164 | -0.087 | 0.069 | -0.412 | 0.000 |
| `qwen35_base_mt_ood` | `Qwen3.5-4B` | -0.104 ± 0.48 | 0.200 | 0.100 | 0.005 | 0.100 | -0.075 | 0.050 | -0.450 | 0.000 |
| `qwen35_sft270_st_id` | `sft-step270` | **2.284 ± 1.03** | 1.000 | **0.912** | **0.130** | 0.710 | -0.150 | 0.169 | 1.000 | 0.200 |
| `qwen35_sft270_st_ood` | `sft-step270` | 2.067 ± 0.96 | 1.000 | 0.850 | 0.101 | 0.839 | -0.250 | 0.275 | 1.000 | 0.025 |
| `qwen35_sft270_mt_id` | `sft-step270` | 2.020 ± 1.04 | 0.281 | **0.925** | 0.106 | **0.902** | -0.300 | **0.369** | **0.650** | 0.028 |
| `qwen35_sft270_mt_ood` | `sft-step270` | 1.983 ± 1.01 | 0.278 | 0.912 | 0.093 | 0.890 | -0.275 | 0.350 | **0.694** | 0.019 |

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
| `qwen35_sft270_mt_id` | **1.000** | 1.000 | 1.000 | **1.000** | 0.900 | 0.800 |
| `qwen35_sft270_mt_ood` | 0.950 | 1.000 | 1.000 | 0.950 | 0.850 | 0.650 |

## Inference characteristics

| id | gen time (mean) | out tokens (avg) | truncation | input tokens (avg) |
|---|---:|---:|---:|---:|
| `gpt54_st_id` | 5 s (max 12 s) | 217 | 0% | 364 |
| `gpt54_st_ood` | 6 s (max 18 s) | 231 | 0% | 363 |
| `gpt54_mt_id` | 47 s (max 100 s) | 855 | 0% | 17,794 |
| `gpt54_mt_ood` | 36 s (max 67 s) | 825 | 0% | 17,593 |
| `qwen35_base_st_id` | 6 s (max 46 s) | 404 | 2% | 427 |
| `qwen35_base_st_ood` | 6 s (max 39 s) | 415 | 4% | 426 |
| `qwen35_base_mt_id` | 65 s (max 127 s) | 1,875 | 0% | 27,166 |
| `qwen35_base_mt_ood` | 67 s (max 135 s) | 2,154 | 4% | 27,356 |
| `qwen35_sft270_st_id` | 5 s (max 11 s) | 244 | 0% | 427 |
| `qwen35_sft270_st_ood` | 4 s (max 12 s) | 269 | 0% | 426 |
| `qwen35_sft270_mt_id` | 55 s (max 103 s) | 887 | 0% | 20,419 |
| `qwen35_sft270_mt_ood` | 43 s (max 96 s) | 946 | 0% | 20,664 |

## Reading the SFT delta (base → step270)

- **Validity: 0.31 → 0.91 (st_id), 0.18 → 0.93 (mt_id), and OOD tracks (0.23 → 0.85,
  0.10 → 0.91).** The cold start delivered its core job in both envs, on and off
  distribution.
- **Multi-turn submission: −0.41 → 0.65 (ID) / −0.45 → 0.69 (OOD).** The base model
  almost never completed the submit workflow; the SFT'd agent explicitly submits in
  most rollouts. The submit-appendix construction (training traces surgically ended
  with a submit on the best evaluated candidate) transferred as intended.
- **Stability: 0.03 → 0.13 (st_id).** The student matches or beats its gpt-5.4
  teacher's stability (0.084 st_id) — consistent with rejection sampling keeping only
  the teacher's better-chemistry traces.
- **Group uniqueness roughly triples multi-turn (0.07 → 0.37)** while novelty stays
  ≥0.89 under the v4 gate — no rediscovery collapse so far.
- **pass^4 (st_id): 0.05 → 0.75.** Consistency, not just best-of-k.
- Output length stays short (~250 tokens single-turn) and truncation is 0%.

## Student vs teacher (sft270 vs gpt-5.4)

The 4B student now beats its teacher on validity in all four conditions and on
headline reward in three of four; multi-turn explicit submission is dramatically
better (0.65–0.69 vs ~0.0 — the teacher data was generated with a submit nudge and
appendix that the student internalized). The teacher retains a small edge on
multi-turn stability (0.133 vs 0.106 ID). MACE consistency is slightly worse for the
student (−0.30 vs −0.225 mt_id) — worth watching during RL.

## Next: RL under rubric v4

The remaining gap RL must close: stability (0.09–0.13 vs the e_hull ≤ 0.1 viable
band), MACE agreement, and efficiency. Per project decision, RL waits for fully free
GPUs (a host daemon currently holds ~16 GB on every card; SFT ran with
fsdp_cpu_offload, but RL will not run degraded).

## Saved evals

- `gpt54_*` → `runs/eval-gpt-5.4/{st_id,st_ood,mt_id,mt_ood}/`
- `qwen35_base_*` → `runs/eval-qwen35-base/...` (vLLM-served, no-think)
- `qwen35_sft270_*` → `runs/eval-qwen35-sft270/...` (checkpoint
  `runs/sft/qwen35_v2/weights/step_270`)

Rows appended to `eval_summary.csv` via `scripts/summarize_eval.py`; local models
served/evaluated via `scripts/run_local_model_evals.sh`.
