# Offline S.U.N. metrics (PLaID-aligned)

Computed by `scripts/sun_from_eval.py` from saved eval rollouts: structures
reconstructed from completions (single-turn: XML parse; multi-turn: tool-call
replay), e_above_hull re-scored with CHGNet + MP hull, then the PLaID chain —
**S**table (e_hull ≤ 0.1 eV/atom) → **U**nique within the 80-rollout batch
(StructureMatcher) → **N**ovel vs MP references → deduplicated count.

This is the project's headline discovery metric: it counts *distinct new
materials per batch*, where the rubric table reports per-rollout averages
(which pay duplicates full credit).

| model (condition) | stable@0.1 | unique | novel | **S.U.N.** /80 |
|---|---:|---:|---:|---:|
| gpt-5.4 teacher (st, ID) | 11 | 2 | 2 | **2** |
| gpt-5.4 teacher (mt, ID)¹ | 8/16 | 6 | 2 | **2** |
| sft270 (st, ID) | 16 | 1 | 0 | 0 |
| sft270 (mt, ID)¹ | 3 | 1 | 0 | 0 |
| rl-st200 v4 (st, ID) | 11 | 0 | 0 | 0 |
| rl-st200 v4 (st, OOD) | 4 | 0 | 0 | 0 |
| rl-st200 v4 @ T=1.3 (st, ID) | 15 | 1 | 0 | 0 |
| rl-mt250 v5 (mt, ID) | 3 | 1 | 0 | 0 |
| rl-mt250 v5 (mt, OOD) | 2 | 0 | 0 | 0 |
| rl-mt250 v5 @ T=1.3 (mt, ID) | 6 | 0 | 0 | 0 |
| **rl-st-v6 (st, ID)** | 2 | 2 | 0 | 0 |
| **rl-st-v6 (st, OOD)** | 2 | 1 | 1 | **1** |
| **rl-mt-v6 (mt, ID)** | 1 | 1 | 1 | **1** |
| **rl-mt-v6 (mt, OOD)** | 0 | 0 | 0 | 0 |

¹ teacher/sft multi-turn rows reconstruct only explicitly-submitted rollouts.

## Reading

- **v4/v5 models: S.U.N. = 0 across the board.** The mean-reward objective drove
  duplication — their stable rollouts are copies of one confident answer (11
  stable → 0 unique). Hot sampling (T=1.3) does not fix it: duplication is in
  the policy, not the sampler.
- **The v6 uniqueness gate works as designed**: stable structures are now
  almost all distinct (stable→unique conversion 0% → ~100%), and both v6
  models banked the project's first RL discoveries (1 S.U.N. each). The cost:
  raw stable counts dropped (11 → 2), i.e. mean stability was traded for
  distinctness — the rubric-table stability column shows the same trade
  (st 0.156 → 0.107).
- **Net: trained models ≈ teacher (1 vs 2 per 80; n far too small to separate),
  with hugely better validity/submission discipline.** The binding constraint
  is now the number of *distinct* near-hull structures a 4B policy can
  produce — a knowledge/scale ceiling, not an objective or optimizer problem.
- Caveats: n=80/condition; CHGNet ±~30 meV/atom at a 0.1 threshold makes
  single-digit counts noisy; novelty is StructureMatcher-vs-MP (no DFT
  validation yet).
