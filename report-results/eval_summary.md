# Eval summary

**Reset 2026-06-09.** All pre-v4 results were cleared (runs deleted, tables emptied) to
start fresh under the current setup:

- **Rubric v4** (commit `5603c34`): unified single/multi-turn rubric — submission (0.5)
  and efficiency (0.3) score in both envs; stability (4.0) is sigmoid-gated on novelty
  (τ=0.55, slope 0.1) so rediscoveries of known MP entries earn ~no stability payout.
- **Six-tool multi-turn surface** (commit `2110a12`): retrieve / propose / substitute /
  check_novelty / evaluate / submit.
- **MP fetch fix**: all hull/reference lookups go through `mp_api.client` pinned to the
  GGA/GGA+U hull (the `pymatgen.ext` path is broken against current emmet-core).

Historical results (rubric v1/v2, five-tool env: `base_v3`, `sft_step135`,
`rl_v1_step100`, `rl_v2_step200`) live in git history of this file and
`eval_summary.csv` prior to the reset commit. Their reward columns are not comparable
to v4 rows; per-component columns are.

See [`README.md`](README.md) for methodology and column meanings.

All rows: n=20 prompts × r=4 rollouts = **80 trajectories**, sampled with
`max_eval_rows=500` (mp20:val) or `wbm_n=1000` (WBM OOD). Multi-turn runs use
`max_turns=8`, `max_evaluations=4`. gpt-5.4 rows are **prompted baselines** (no
training); `format` is a weight-0 metric that checks the `<reasoning>` XML envelope,
which tool-calling rollouts rarely emit — ignore it for multi-turn rows.

## Headline (weighted reward + per-prompt success)

| id | model | **reward** | format | validity | stability | novelty | mace | uniq | submission | efficiency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt54_st_id` | `gpt-5.4` | 1.645 ± 1.12 | 1.000 | 0.662 | 0.084 | 0.539 | -0.225 | 0.138 | 0.981 | 0.138 |
| `gpt54_st_ood` | `gpt-5.4` | 2.140 ± 1.00 | 1.000 | 0.850 | 0.114 | 0.760 | -0.188 | 0.237 | 1.000 | 0.075 |
| `gpt54_mt_id` | `gpt-5.4` | 1.700 ± 1.29 | 0.200 | 0.838 | **0.133** | 0.736 | -0.225 | 0.294 | 0.056 | 0.047 |
| `gpt54_mt_ood` | `gpt-5.4` | 1.797 ± 1.17 | 0.200 | 0.875 | **0.142** | 0.830 | -0.212 | 0.312 | -0.013 | 0.009 |

## Pass@k and pass^k

For each prompt, `pass@k` is "did any of the first `k` rollouts pass validity";
`pass^k` is "did **all** of the first `k` rollouts pass".

| id | pass@1 | pass@2 | pass@4 | pass^1 | pass^2 | pass^4 |
|---|---:|---:|---:|---:|---:|---:|
| `gpt54_st_id` | 0.650 | 0.750 | 0.800 | 0.650 | 0.550 | 0.450 |
| `gpt54_st_ood` | 0.950 | 0.950 | 1.000 | 0.950 | 0.800 | 0.650 |
| `gpt54_mt_id` | 0.800 | 1.000 | 1.000 | 0.800 | 0.700 | 0.550 |
| `gpt54_mt_ood` | 0.850 | 1.000 | 1.000 | 0.850 | 0.750 | 0.550 |

## Inference characteristics

| id | gen time (mean) | out tokens (avg) | truncation | input tokens (avg) | num_turns (avg) |
|---|---:|---:|---:|---:|---:|
| `gpt54_st_id` | 5 s (max 12 s) | 217 | 0% | 364 | 1.0 |
| `gpt54_st_ood` | 6 s (max 18 s) | 231 | 0% | 363 | 1.0 |
| `gpt54_mt_id` | 47 s (max 100 s) | 855 | 0% | 17,794 | 7.4 |
| `gpt54_mt_ood` | 36 s (max 67 s) | 825 | 0% | 17,593 | 7.2 |

## Reading the gpt-5.4 baseline

- **Multi-turn beats single-turn on the science axes.** Stability 0.084 → 0.133 (ID)
  and 0.114 → 0.142 (OOD); validity 0.662 → 0.838 (ID); group uniqueness roughly
  doubles. The tool loop (evaluate → substitute → re-evaluate) helps even a prompted,
  untrained agent. This is the gap RL training needs to widen.
- **Almost nobody submits.** 64/80 (ID) and 63/80 (OOD) multi-turn rollouts hit the
  8-turn cap without calling `submit` — they're scored through the best-evaluated
  fallback (submission ≈ 0 vs ~1.0 for single-turn, where emitting a parseable answer
  *is* submitting). The headline reward gap between st and mt rows is mostly this
  bookkeeping; the component columns are the real comparison. Turn-budget management
  is an explicit RL learning target (`submission_reward` pays +1.0 for it).
- **OOD scores above in-domain on validity/novelty.** WBM prompts come from
  substitution-derived structures with simpler element sets on average, so this is a
  prompt-mix effect, not generalization magic.
- **Stability is small but real everywhere** (the v4 novelty gate is open: novelty
  rarely dips to the 0.1 rediscovery mode). Typical generated e_above_hull is still
  far from the hull — the headroom RL is supposed to close.
- **MACE consistency ~ -0.2** on all rows: the disagreement penalty fires on ~20% of
  rollouts, similar across envs.
- Multi-turn costs ~7× wall clock and ~50× input tokens per rollout vs single-turn.

## Saved evals

- `gpt54_st_id` → `runs/eval-gpt-5.4/st_id/`
- `gpt54_st_ood` → `runs/eval-gpt-5.4/st_ood/`
- `gpt54_mt_id` → `runs/eval-gpt-5.4/mt_id/`
- `gpt54_mt_ood` → `runs/eval-gpt-5.4/mt_ood/`

Each contains `evals/.../results.jsonl` (per-rollout records). Rows were appended to
`eval_summary.csv` via `scripts/summarize_eval.py`.
