**Model:** `runs/rl/qwen35_st_honest_r4/weights/step_500` · **Run:** `runs/eval-rl-st-full-800` · **Date:** 2026-08-10 ·
**Mode:** local · **n=100 × r=8 = 800 per track** · tracks: st_id / st_ood / st_uncond
(single-turn only — this checkpoint is the ST lineage; application tracks not run).

**Reward-path relaxation:** 20/0.1 (steps/fmax). Judge protocol is independent
(sun_from_eval: 200 steps, fmax 0.02) so SUN stays comparable across runs.

**Note:** generation completed normally (all tracks DONE, 800 rollouts each,
verified 1 results.jsonl per track). The pipeline's own verify/judge stages did
not run because eval_pipeline.sh was edited while this run was executing it —
bash re-read the file at a stale offset and hit a syntax error. Judging was
re-driven by hand with scripts/judge_parallel_generic.sh over the same,
untouched generation data.
