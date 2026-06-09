# MatRL eval results

Comparison table of all matrl evaluations across training stages (pre-SFT
baseline, SFT, future RL). One row per eval run. All numbers are averages
across the rollouts unless flagged as `pass^k`.

## Files

- `eval_summary.md` — the human-readable comparison table.
- `eval_summary.csv` — same numbers in CSV for quick spreadsheet / pandas access.
- `runs/<name>` — symlinks to the actual saved eval directories under `runs/...`.
  Each contains the `results.jsonl` with per-rollout records, plus
  `metadata.json` and worker logs.

## Methodology

All rows use the identical eval protocol so they're directly comparable:

- **Env**: `matrl` (single-turn) or `matrl-multiturn` (5-tool agent)
- **Rubric (phase 1)**: validity + stability (primary) + novelty + group_diversity + mace; bulk_modulus + hhi computed at weight 0
- **Offline S.U.N.**: `python scripts/aggregate_sun_metrics.py <results.jsonl>`
- **Eval dataset**: `mp20:val` (via `nimashoghi/mp20`), built with
  `max_eval_rows=500` (shuffles 500 rows, takes the first `n` after
  vf-eval's own deterministic shuffle).
- **Inference**: vLLM 0.11.2 OpenAI-compatible server on this host,
  `--dtype bfloat16 --enforce-eager --max-model-len 8192`.
- **Sampling**: `temperature=0.7`, `max_tokens=2048`, `max_concurrent=8`.
- **n / r**: 20 prompts × 4 rollouts = **80 trajectories** per run.
- **Rubric**: validity (1.0) + stability (2.0) + novelty (0.5) +
  mace_consistency (1.0) + group_uniqueness (0.3). Plus `format_reward_func`
  as a non-weighted metric. After the 2026-05-12 calibration on 165
  MP-20 train structures: `TAU_E_HULL = 0.05`,
  `DELTA_MACE_EV_PER_ATOM = 0.5` (`matrl/rubrics/stability.py`).
- **CHGNet/MACE**: real per-atom energies (per the 2026-05-12 fix in
  `matrl/evaluators/chgnet_wrapper.py`); MP convex hull via
  `pymatgen.ext.matproj.MPRester` with `MP_API_KEY`.

## Adding a new row

1. Run the eval with the same params (n=20 r=4 max_eval_rows=500) and save
   results with `--save-results --output-dir runs/<your-run-name>`.
2. `cd report-results/runs && ln -sfn ../../runs/<your-run-name>/baseline_n20_r4 <short-id>`
3. Append a row to both `eval_summary.md` and `eval_summary.csv`. Format
   matches existing rows; column meanings are below.

## Column meanings

| column | meaning |
| --- | --- |
| `id` | Short label for the run (the `runs/<id>` symlink target). |
| `model` | The model id served by vLLM (HF id or path to local SFT checkpoint). |
| `reward` | Weighted sum of the rubric components (avg ± std). |
| `format` | XMLParser `format_reward_func` (1.0 = both tags emitted with correct spacing). |
| `validity` | Wyckoff text parses to a charge-balanced pymatgen Structure (0 or 1 per rollout). |
| `stability` | `exp(-max(e_hull, 0) / TAU_E_HULL)` from CHGNet against the MP hull. Range [0, 1]. |
| `novelty` | `1 − max_similarity` vs MP entries with the same chemsys (pymatgen StructureMatcher). |
| `mace` | 0 if CHGNet and MACE agree within `DELTA_MACE_EV_PER_ATOM`, else `-1.0`. Average is between [-1, 0]. |
| `uniq` | Group-level: 0.5 if structurally unique within rollouts_per_example group (StructureMatcher), else 0. Legacy rows used 0.2 for `(formula, sg)` key. |
| `sun_rate` | Optional: PLaID-aligned S.U.N. rate from `scripts/aggregate_sun_metrics.py` |
| `hhi` / `bulk_modulus` | Informational property readouts (phase 1); rubric weight 0 until phase 2 |
| `pass@k` | Per-prompt: ≥1 of the first `k` rollouts had `validity=1`. |
| `pass^k` | Per-prompt: **all** `k` rollouts had `validity=1`. |
| `trunc` | Fraction of rollouts truncated at `max_tokens`. |
| `out_tok` | Average output tokens per rollout. |
| `gen_s` | Mean generation latency per rollout (vLLM time, excludes scoring). |
