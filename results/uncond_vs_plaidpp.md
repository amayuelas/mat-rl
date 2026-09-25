# Unconditional generation vs PLaID++ Table 1

Our r9 RL model (`runs/rl/qwen35_mt_prop_r9/weights/step_200`, multi-turn) on
the uncond track, scored the way PLaID++ Table 1 (arXiv 2509.07150) scores it.
Source: `results/rl-mt-uncond-2500/analysis/mp20_sun.json`, produced by
`analysis/uncond_mp20_sun.py`.

## Protocol match

| | PLaID++ Table 1 | Ours |
|---|---|---|
| Judge | eSEN-30M-OAM, relax 500 steps / fmax 0.02 | same (plus orb-mpa, equflashv2 shown) |
| Hull | MP Feb-2023 + MP2020 corrections | same |
| Stable | E_hull ≤ 0 | same |
| Novelty | vs MP-20 train set, StructureMatcher | same (`data/mp20_canonical/train.csv`) |
| Uniqueness | one representative per StructureMatcher class | same (sun.py fix, 2026-09-24) |
| SUN denominator | N generated | same |
| **N** | **10,000** | **2,560** |

## Results (SUN % of N)

| Method | N | Stable (%) | S.U.N. (%) |
|---|---:|---:|---:|
| CDVAE* | 10k | 1.6 | – |
| DiffCSP* | 10k | 5.0 | 3.3 |
| FlowMM* | 10k | 4.6 | 2.8 |
| FlowLLM* | 10k | 13.9 | 4.7 |
| MatterGen-MP* | 10k | 13.0 | – |
| CrystaLLM-70B* | 10k | 5.28 | – |
| ADiT (jointly trained)* | 10k | 15.4 | 5.3 |
| PLaID++ (Wyckoff, SFT only) | 10k | 7.17 | 3.58 |
| PLaID++ (Wyckoff, DPO) | 10k | 15.59 | 6.25 |
| **PLaID++** | 10k | 22.27 | **7.74** |
| **Ours, r9 RL — eSEN judge (PLaID++'s)** | 2,560 | **33.1** | **6.13** (157) |
| Ours, r9 RL — orb-mpa judge | 2,560 | 28.6 | 4.84 (124) |
| Ours, r9 RL — equflashv2 (our training reward) | 2,560 | 22.3 | 4.30 (110) |

\* Baseline rows are copied by PLaID++ from Joshi et al. 2025 (ADiT), not
re-run by them. All versions v1–v4 of the paper say so. Only the PLaID++ rows
and ours come from an evaluation of their own.

Metastable (0 < E_hull ≤ 0.1), unique and novel vs MP-20, as a share of N (PLaID++ Table 1
does not report it): eSEN 14.8%, orb-mpa 14.3%, equflashv2 13.6%.

## Caveats (state these next to the table)

- **N = 2,560 vs 10,000.** Uniqueness falls as N grows, so our SUN % at 10k
  would likely be lower, not higher. The fair reading is "competitive with PLaID++ at
  N = 2,560", not "beats".
- **Collapse is our limit.** Our 847 eSEN-stable structures form only 163
  distinct classes. Stability (33%) is the highest in the table, but uniqueness is
  what caps SUN.
- **Held-out judges.** PLaID++ trained on eqV2 and evaluated on eSEN. We trained on
  equflashv2 and show three judges. eSEN gives our highest number.
- **Stricter novelty reference.** Against all of MP instead of MP-20, our eSEN SUN is
  151 (5.90%), almost the same, so the MP-20 choice isn't what drives the number.
- **LeMat-GenBench is harsher for everyone.** Against LeMat-Bulk, PLaID++ drops to
  1.0% SUN. Ours has not yet been scored there with the full MLIP ensemble
  (MACE failed in our GenBench run).
