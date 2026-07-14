# RL round 1, single-turn lineage: honest reward, 500 steps (2026-07-14)

Run: qwen35_st_honest (+c3 continuation), from sft-st (qwen35_st_v3/step_700),
500 global steps, shaped reward 2.47 → ~3.5 (+42%, no plateau reached).
Reward: honest design + constraint gate; 60/20/20 prompt mix. Protocol and
metric definitions: plans/matrl_eval_conditioning_plan.md §2–3; baselines:
report-results/phase1_baseline/report.md.

## S.U.N. per 800 — MACE-relax held-out judge (headline)

| track | base | teacher (Gemini 3.1) | sft-st | rl-st | RL vs SFT |
|---|---|---|---|---|---|
| st_id | 0 | 4 | 11 | **29** | +164% |
| st_ood | 0 | 16 | 16 | **28** | +75% |
| st_uncond | 0 | 21 | 9 | **15** | +67% |
| **total** | 0 | 41 | 36 | **72** | **+100%** |

New prototypes (species-blind subset of novel): rl-st **14/14/1 = 29** vs
sft-st 3/4/0 = 7 vs teacher 3/10/1 = 14.

Raw-judge SUN (training-side, for reference): rl-st 9/11/6 vs sft-st 1/6/9.

## Findings

1. **RL doubles SFT's held-out discovery rate and beats the frontier teacher
   on total ST S.U.N. (72 vs 41)** — a 4B model out-discovering Gemini 3.1 Pro
   on conditional tracks (29 vs 4 on st_id) after $65 of distillation and one
   RL run. Teacher keeps the free-discovery crown (21 vs 15).
2. **The gains are prototype-deep**: 29 new prototypes vs SFT's 7 — RL moved
   the policy from decorating known motifs to constructing new arrangements.
3. **Stability density exploded on unconditional prompts**: 530/800 relax to
   ≤0.1 eV/atom (66%; sft-st 182). Only 18 unique → the group-scoped
   uniqueness gate was hacked by cross-group repetition (in-group unique,
   corpus-duplicated). SUN still beats SFT (15 v 9), but 530 stable → 15 SUN
   (3% conversion) is the round-2 opportunity.
4. **Constraint drift worsened despite the 0.3× gate** (0.81–0.82 vs SFT's
   0.88): off-prompt S.U.N. payoff still nets positive. Gate must be harsher
   (or hard-zero) in round 2.
5. MACE judge timeouts (17–31/800) score as non-discovery — all counts are
   floors. DFT certification (Tier 3, ~50 stratified) still required before
   any "discovery" claim; queued after the MT round.

## Round-2 reward changes (evidence-backed)

- Cross-group/corpus-scale uniqueness: per-sample coverage/MMD diversity
  (plan §1 candidate, now with direct evidence) or a cross-batch dedup memory.
- Constraint gate 0.3 → ~0.0 on violation.

## Ops notes

- Step time ~2.7–2.9 min after pooled scoring + 3/4/1 layout (docs-aligned).
- Anonymous-prototype matching is now the slowest scoring stage (~1 h for a
  diverse batch); cache reduced structures / cap refs before the MT eval.
- One process-group incident (run SIGTERMed via wrapper kill at step 152;
  continuation from step_140) — see memory: rl-process-task-isolation.
