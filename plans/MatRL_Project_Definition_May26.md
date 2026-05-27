# MatRL: Reinforcement Learning Environments for LLM-Based Inorganic Materials Discovery

**May 26, 2026 update** — Alfonso Mayuelas (NLP Group, UCSB & CNSI)

## Research question

Can LLM agents, trained via reinforcement learning with computational reward signals, iteratively discover novel, thermodynamically stable inorganic materials more efficiently than one-shot generation baselines?

## Approach

MatRL provides gym-style RL environments for Wyckoff-text crystal inverse design with CHGNet (primary) and MACE-MP-0 (anti-hacking) rewards. Multi-turn agents use a ReAct loop with tools; evaluation follows S.U.N. (Stable, Unique, Novel) and Matbench Discovery metrics.

**No relaxation in the RL training loop** (Shuyi Q1).

## Properties to target (phased)

| Phase | RL rubric | Tools / offline |
|-------|-----------|-----------------|
| **1** | Stability + validity + space group + novelty + group diversity | Bulk modulus + HHI returned in tool responses (informational) |
| **2** | Add bulk modulus + HHI rubric weights | Same tool surface |

## Tools (multi-turn, locked v1)

1. `retrieve_materials` — MP lookup (e_hull, bulk modulus, HHI, band gap when available)
2. `propose_structure` — cheap Wyckoff validity check
3. `substitute_element` — local element replacement on a candidate
4. `evaluate_structure` — budgeted CHGNet + property readout
5. `submit` — finalize episode

## Novelty / uniqueness

- RL: StructureMatcher-based **group diversity** reward (penalize duplicate submissions within rollouts_per_example)
- Offline: PLaID-aligned S.U.N. ([novelty.py](https://github.com/andaero/PLaID/blob/main/evals/novelty.py))
- Parked: Vector Policy Optimization for novelty ([arXiv:2605.22817](https://arxiv.org/pdf/2605.22817))

## References

Xu et al. (2025) PLaID++; Deng et al. (2023) CHGNet; Batatia et al. (2023) MACE-MP-0; Riebesell et al. (2025) Matbench Discovery.
