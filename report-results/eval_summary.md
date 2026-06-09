# Eval summary

**Reset 2026-06-09.** All pre-v4 results were cleared (runs deleted, tables emptied) to
start fresh under the current setup:

- **Rubric v4** (commit `5603c34`): unified single/multi-turn rubric — submission (0.5)
  and efficiency (0.3) score in both envs; stability (4.0) is sigmoid-gated on novelty
  (τ=0.55, slope 0.1) so rediscoveries of known MP entries earn ~no stability payout.
- **Six-tool multi-turn surface** (commit `2110a12`): retrieve / propose / substitute /
  check_novelty / evaluate / submit.

Historical results (rubric v1/v2, five-tool env: `base_v3`, `sft_step135`,
`rl_v1_step100`, `rl_v2_step200`) live in git history of this file and
`eval_summary.csv` prior to this commit. Their reward columns are not comparable to v4
rows; per-component columns are.

See [`README.md`](README.md) for methodology and column meanings.

## Headline (weighted reward + per-prompt success)

| id | model | **reward** | format | validity | stability | novelty | mace | uniq | submission | efficiency |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|

## Pass@k and pass^k

| id | pass@1 | pass@2 | pass@4 | pass^1 | pass^2 | pass^4 |
|---|---:|---:|---:|---:|---:|---:|

## Inference characteristics

| id | gen time (mean) | out tokens (avg) | truncation | input tokens (avg) |
|---|---:|---:|---:|---:|

## Saved evals

(none yet)
