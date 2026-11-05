# Why the 9B (and 27B) did not beat the 4B after RL — and what to change for the Argon round

Written 2026-11-04 from saved logs and eval structures only (no new GPU work).
Source files: `runs/rl/*/logs/{trainer,orchestrator}.log`, `results/*/structures/*_relaxed_orb-mpa.csv`,
`results/RESULTS.md`, `matrl/rubrics/{stability,builder}.py`.

## Verdict

**The RL process is not broken, and scale was never the lever.** Three things, each measured:

1. **RL optimized the reward identically at every scale.** Training reward (10-step means):
   4B 2.41 → 3.05 at step 200; 9B 2.53 → 3.05 at step 200, 3.36 at step 300. Entropy fell on the same
   trajectory (4B 1.25 → 0.70; 9B 1.33 → 0.87). The 9B learned exactly as much *reward* as the 4B.

2. **What the reward buys is metastability, not stability — by construction.** The stability score is
   `0.5·exp(−e/0.05) + 0.5/(1+e/0.3)` on `max(e_hull, 0)`, and the S.U.N. bonuses fire at
   `ENS_THRESH_EV_PER_ATOM = 0.1`. So the score is 1.00 at e≤0, 0.89 at 0.01, 0.61 at 0.05, 0.44 at 0.10,
   0.25 at 0.30: steep gradient from 0.3 down to ~0.03, **flat at ≤0**. The held-out (orb-mpa) e_hull
   distribution of submissions moved exactly where the gradient is:

   | mt_id, orb-mpa            | ≤0    | <0.1  | median e_hull |
   |---------------------------|------:|------:|------:|
   | 4B SFT (sft-mt-r9)        | 5.4%  | 31.9% | 0.222 |
   | 4B RL step 200            | 6.9%  | 42.5% | 0.133 |
   | 9B SFT (lr2e5)            | 6.0%  | 38.9% | 0.153 |
   | 9B RL overall 200         | 7.9%  | 40.7% | 0.155 |
   | 9B RL overall 300         | 8.2%  | 45.9% | 0.118 |
   | 27B RL overall 170        | 5.7%  | 36.2% | 0.156 |
   | teacher Gemini 3.1 Pro    | 12.2% | 62.0% | 0.063 |
   | **teacher Gemini 4 Argon**| **27.0%** | **86.9%** | **0.020** |

   (mt_ood has the same shape: students 8.6–11.9% ≤0, Gemini 3.1 18.6%, Argon 36.1%.)
   RL adds ~+10 pp to `<0.1` and ~+1.5 pp to `≤0` at every scale. The headline metric (stable S.U.N.,
   E_hull ≤ 0) is the one the reward has no gradient for.

3. **The ceiling is the SFT distribution, which is the teacher's, not the student's size.** All students —
   4B, 9B, 27B, SFT or RL — sit at 5–8% ≤0; their teacher (Gemini 3.1) is at 12%. ~1100 traces set the
   repertoire and three model sizes land on the same spot. More parameters did not buy chemistry that was
   not in the traces. The Argon teacher is at 27% — 2.2× Gemini 3.1 — which is why the teacher swap
   (today's SFT runs) is the first change in this project that attacks the actual ceiling.

### Corroborating facts

- **Pushing the current reward harder widens the hack gap.** 9B overall 200 → 300 (fixed uniqueness rule):
  training reward 3.05 → 3.36, equflashv2-scored stable S.U.N. 4.4% → 6.1% of rollouts, held-out consensus
  **3.6% → 3.4%** (29 → 27). The reward-vs-held-out gap went +0.8 pp → +2.8 pp (mt_id) and +1.1 → +2.6 pp
  (mt_ood). More steps buy equflashv2-specific stability.
- **The headline counts are inside counting noise.** Held-out stable S.U.N., all rows rescored under the
  fixed uniqueness rule on 2026-11-04 (ID / OOD, n=800 each): 4B SFT 16/29 → RL 22/43; 9B SFT 23/29 →
  RL-200 29/40 → RL-300 27/41; 27B RL-170 18/46. At n≈25, one SE is ≈5: the 9B's 29 vs the 4B's 22 is a
  1.4-SE difference, and the 27B is *behind* on ID. Metastable (ID / OOD): 4B 91 → 164; 9B 119 → 155 → 177;
  27B 148. Nothing in either column scales with parameters.
- **RL did help, at every scale, on what it targets:** metastable S.U.N. +80% (4B ID), +30%/+49% (9B ID
  at 200/300); stable +6 ID at both sizes; submit rate 94–96% → 99–100%; full use of the 8-evaluation
  budget. That is the "commitment + polish" RL.
- **Not the restarts, not bf16, not truncation** (all already ruled out in `memory/9b-release-lineage`,
  `9b-v2-retrain`): weight movement per step was uniform across segments, the fp32 optimizer fix held,
  and v2 truncation was 0–2%.
- **r10 (cross-group diversity) was flat on ID/OOD** as predicted (16/104, 32/103 at step 150 vs r9's
  15/117, 33/113) — duplication is in-group on conditioned tracks and `group_diversity` already prices it.

### Rescore done (2026-11-04)

`9b-sft-lr2e5`, `9b-rl-overall200`, `9b-rl-overall300` and `27b-rl-overall170` were re-judged under the
fixed uniqueness rule (one representative per class) with `evals/run.py rescore`, so they are now
comparable with `rl-mt-r9-200` / `sft-mt-r9`; old raw JSON is in `results/_pre_rescore_20261104/`.
The old-rule undercount was large (9B RL-200 ID stable 14 → 29) and uniform across rows, so the earlier
"flat" reading survives; the numbers above are the fixed-rule ones. base-4b / base-9b / sft-mt-9b /
rl-mt-9b-200 have no exported structures and remain old-rule in RESULTS.md (flagged there).

## What was set up (2026-11-04, round 11)

`scripts/chain_argon_r11.sh` (running, log `runs/chain_argon_r11.log`): SFT evals → 4B RL → 4B evals →
9B RL → 9B evals. Configs `configs/rl/qwen35_mt_argon_prop_r11.toml` / `qwen35_9b_mt_argon_prop_r11.toml`;
launcher `scripts/run_rl_argon_r11.sh`; reward changes in `matrl/rubrics/stability.py` behind
`MATRL_SUN_TIER=1` (bonus 1.0 at e≤0, 0.5 at <0.1) and `MATRL_MLIP2_SCORE_URL` (orb-mpa second opinion,
reward on the worse hull energy). Tests: `tests/test_rubric.py` (round-11 block).

## What this says about how to train the Argon models

Both the Argon 4B and the Argon 9B get RL this round (user, 2026-11-04). Recommendations:

1. **Keep the r9 RL recipe** (lr 1e-6 constant, fp32 optimizer, batch 128, group 16, T 1.15, 200 steps,
   mode mix 50/20/10/10/10, honest stability, `group_diversity` 1.5, `sun_marginal` 1.0) so
   Argon-SFT→RL is comparable to r9 SFT→RL. The recipe learns; nothing above says it is the limiter.

2. **Give the reward a gradient at ≤0.** Minimal version: tier the S.U.N. bonuses — full credit at
   e_hull ≤ 0, half credit at < 0.1 — leaving the continuous term and its clamp alone (negative hull
   energies are where MLIP error lives; `MATRL_HULL_FLOOR=-1.0` stays). The r9 students were at 5–6% ≤0
   so such a tier would have fired ~1×/group of 16; Argon students should start high enough (teacher 27%)
   for it to carry real within-group variance. **This is the one confound vs r9; it is the headline metric.**

3. **Size the context for Argon episodes.** Measured on the SFT corpus (Qwen3.5 tokenizer):
   per-turn p50/p90/p99/max = 1347/2291/2911/4221 tokens — 19% of turns exceed 2048 — and episodes
   p50/p90/p99 = 20.0k/25.2k/29.6k (filtered at 32768). So `max_completion_tokens = 4096` (0.01% of turns
   over) and `seq_len = max_model_len = 40960` for both models, like the 9B v2. The 4B r9 ran 16384/2048
   and truncated 9–15% late in training; that would be far worse here.

4. **Fix two known operational holes before launch:** the band-gap server has no element guard
   (an Rf structure poisoned its CUDA context for 55 steps of 9B v2 while `/health` said ready — still
   unfixed, `scripts/band_gap_server.py`); and `scripts/rl_memguard.sh` is not wired into
   `run_rl_prop_r9.sh` / `run_rl_9b_prop.sh` (r10 and 9B v2 were both killed by the host OOM killer).

5. **Evaluate the Argon SFT checkpoints under plaidpp-500-v1 before judging RL.** They are the anchor for
   the RL delta and the direct test of the teacher swap; the 9B v2 round deferred this and lost the
   anchor for a week.

6. **Scheduling.** Each run needs all 8 GPUs on laalaa (4B 3+4+1, 9B 4+3+1). Measured: 4B r9 29.8 h /
   200 steps (8.9 min/step); 9B v2 14.2 min/step → ~47 h / 200. Argon episodes are ~1.3× longer, so budget
   ~40 h + ~60 h sequentially (~4.5 days), or run the 9B on NCSA Delta in parallel (the 27B trained there;
   queue wait 16 h–2 days, needs the Argon 9B checkpoint + reward fleet shipped).

Related memory: `27b-eval-sun-flat-vs-4b`, `9b-release-lineage`, `9b-v2-retrain`, `r10-cross-group-diversity`,
`equflashv2-blowup-tops-reward-tail`.
