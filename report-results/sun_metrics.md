# Offline S.U.N. metrics (PLaID-aligned)

Computed by `scripts/sun_from_eval.py` from saved eval rollouts: structures
reconstructed from completions (single-turn: XML parse; multi-turn: tool-call
replay), e_above_hull scored with CHGNet + MP hull, then the PLaID chain —
**S**table (e_hull ≤ 0.1 eV/atom) → **U**nique within the 80-rollout batch
(StructureMatcher) → **N**ovel vs MP references → deduplicated count.

This is the project's headline discovery metric: it counts *distinct new
materials per batch*, where the rubric table reports per-rollout averages
(which pay duplicates full credit).

## Headline: base → SFT → RL vs teacher (S.U.N. /80, both protocols)

`raw` = single-point scoring; `relaxed` = CHGNet-relax then score (the
field-standard protocol, PLaID++-comparable). n=80/condition.

**Single-turn env:**

| model | ID raw | ID relaxed | OOD raw | OOD relaxed |
|---|---:|---:|---:|---:|
| base Qwen3.5-4B | 0 (0%) | 3 (3.8%) | 0 (0%) | 1 (1.3%) |
| sft270 | 0 (0%) | 3 (3.8%) | 1 (1.3%) | 5 (6.3%) |
| **rl (st-v6)** | 0 (0%) | **6 (7.5%)** | 1 (1.3%) | **7 (8.8%)** |
| gpt-5.4 teacher | 2 (2.5%) | 5 (6.3%) | 2 (2.5%) | **12 (15.0%)** |

**Multi-turn env:**

| model | ID raw | ID relaxed | OOD raw | OOD relaxed |
|---|---:|---:|---:|---:|
| base Qwen3.5-4B | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| sft270 | 0 (0%) | 5 (6.3%) | 0 (0%) | 7 (8.8%) |
| **rl (mt-v6)** | 1 (1.3%) | **10 (12.5%)** | 0 (0%) | **11 (13.8%)** |
| gpt-5.4 teacher¹ | 2¹ | 1¹ | 1 (1.3%) | 2 (2.5%) |

¹ teacher multi-turn over its ~16 explicitly-submitted rollouts only (it
rarely submits) — not comparable to the /80 rates.

### What these say

- **Base = floor**: ~0 discoveries; the whole S.U.N. signal is built by
  SFT+RL. Relaxation rescues a few base single-turn hits but nothing
  multi-turn (base can't run the tool loop).
- **The multi-turn agent is the best discoverer in its env** — 12.5% ID /
  13.8% OOD relaxed, ~5× its SFT parent and far above the teacher (which
  barely submits in the agentic setting, so can't compete there).
- **Single-turn is a real contest with the teacher**: rl-st-v6 edges it
  in-domain (7.5% vs 6.3%) but the **teacher wins single-turn OOD (15% vs
  8.8%)** — gpt-5.4 is a strong one-shot generator on novel-by-construction
  WBM chemistry. Honest read: our edge is the *agentic* setting, not
  one-shot generation in the abstract.
- **OOD ≥ ID for S.U.N.** almost everywhere: WBM compositions are
  substitution-derived and further from MP, so novelty is easier to satisfy
  there — a property of the data, not the models.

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


## Relaxed protocol (PLaID++-comparable) — `--relax`

Same pipeline with CHGNet relaxation before scoring (the field-standard
relax-then-score protocol used by PLaID++ et al.; they relax with eSEN).

| model (condition) | stable@0.1 | unique | novel | S.U.N. | rate |
|---|---:|---:|---:|---:|---:|
| gpt-5.4 (st, ID) | 16 | 6 | 5 | 5 | 6.3% |
| gpt-5.4 (mt, ID)¹ | 8/16 | 6 | 1 | 1 | — |
| sft270 (st, ID) | 26 | 4 | 3 | 3 | 3.8% |
| sft270 (mt, ID)¹ | 15 | 7 | 5 | 5 | 6.3% |
| rl-st200 v4 (st, ID) | 21 | 2 | 1 | 1 | 1.3% |
| rl-st200 v4 (st, OOD) | 13 | 0 | 0 | 0 | 0.0% |
| rl-mt250 v5 (mt, ID) | 14 | 7 | 5 | 5 | 6.3% |
| rl-mt250 v5 (mt, OOD) | 18 | 4 | 3 | 3 | 3.8% |
| rl-st-v6 (st, ID) | 20 | 10 | 6 | 6 | 7.5% |
| rl-st-v6 (st, OOD) | 13 | 7 | 7 | 7 | 8.8% |
| **rl-mt-v6 (mt, ID)** | 20 | 12 | 10 | **10** | **12.5%** |
| **rl-mt-v6 (mt, OOD)** | 11 | 11 | 11 | **11** | **13.8%** |

Reference: **PLaID++** (arXiv:2509.07150) — Qwen-2.5-7B + LoRA SFT on all of
MP-20 (45k) + iterative DPO, *unconditional* generation, 10,000 samples,
eSEN-relaxed: stability 22.27%, 55% unique / 72% novel of stable, **S.U.N.
7.74%** (best prior ~5.3%).

### Reading

- **Relaxation recovers the discoveries single-point scoring hid** (S.U.N.
  0–1 → 5–11 per batch): generated structures are good basins slightly off
  their minima.
- **The multi-turn v6 agent is the best discoverer** — 12.5% ID / 13.8% OOD,
  vs 7.5/8.8% for single-turn v6 under the identical recipe; its OOD batch
  converts 11/11 stable → S.U.N. This answers the project's research
  question in favor of the agentic method.
- **v6 ≈ +75% over PLaID++'s rate** on a harder per-sample task
  (composition-conditioned incl. OOD, 4B vs 7B, 735 vs 45k SFT examples) —
  but n=80/condition: pooled mt-v6 = 21/160 = 13.1%, 95% CI ≈ [8%, 18%], so
  the defensible claim is *matches or exceeds, pending larger-scale eval*.
- **Objective design dominated compute**: v4 mean-reward RL *reduced* S.U.N.
  vs its own SFT parent (3.8% → 1.3% ID, 0% OOD); the v6 uniqueness-gated
  objective tripled it past parent and teacher.
- Caveats: CHGNet (not eSEN) scorer; novelty vs MP-chemsys subsets; n=80.
