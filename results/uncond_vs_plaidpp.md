# Unconditional generation vs PLaID++ Table 1

Our r9 RL model (`runs/rl/qwen35_mt_prop_r9/weights/step_200`, multi-turn) on
the uncond track, scored the way PLaID++ Table 1 (arXiv 2509.07150) scores it,
at PLaID++'s N = 10,000.
Source: `results/rl-mt-uncond-10k/n10000/analysis/mp20_sun.json`, produced by
`analysis/uncond_mp20_sun.py` on the first 10,000 reconstructed structures in
rollout order (`results/rl-mt-uncond-10k/structures/genbench_n10000/`).

## Protocol match

| | PLaID++ Table 1 | Ours |
|---|---|---|
| Judge | eSEN-30M-OAM, relax 500 steps / fmax 0.02 | same (plus orb-mpa, equflashv2 shown) |
| Hull | MP Feb-2023 + MP2020 corrections | same |
| Stable | E_hull ≤ 0 | same |
| Novelty | vs MP-20 train set, StructureMatcher | same (`data/mp20_canonical/train.csv`) |
| Uniqueness | one representative per StructureMatcher class | same (sun.py fix, 2026-09-24) |
| SUN denominator | N generated | same |
| N | 10,000 (unparseable resampled) | 10,000: 11,008 rollouts generated, 10,983 reconstructed, first 10,000 kept |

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
| **Ours, r9 RL — eSEN judge (PLaID++'s)** | 10k | **32.4** | **3.02** (302) |
| Ours, r9 RL — orb-mpa judge | 10k | 28.2 | 2.69 (269) |
| Ours, r9 RL — equflashv2 (our training reward) | 10k | 21.6 | 2.44 (244) |
| **Ours, Argon 4B r11 RL — eSEN judge** | 10k | 45.9 | **5.47** (547) |
| Ours, Argon 4B r11 RL — orb-mpa judge | 10k | 43.9 | 5.24 (524) |
| Ours, Argon 4B r11 RL — equflashv2 | 10k | 44.4 | 5.29 (529) |
| Ablation: Argon 4B plain RL — eSEN judge | 10k | 80.6 | 1.53 (153) |
| Ablation: Argon 4B plain RL — orb-mpa judge | 10k | 80.2 | 1.50 (150) |
| Ablation: Argon 4B plain RL — equflashv2 | 10k | 80.1 | 1.52 (152) |

\* Baseline rows are copied by PLaID++ from Joshi et al. 2025 (ADiT), not
re-run by them. All versions v1–v4 of the paper say so. Only the PLaID++ rows
and ours come from an evaluation of their own.

Metastable (0 < E_hull ≤ 0.1), unique and novel vs MP-20, as a share of N (PLaID++ Table 1
does not report it): eSEN 8.05%, orb-mpa 8.05%, equflashv2 7.34%.

## N = 2,560 → 10,000 (same model, same scoring)

| judge | N | stable (%) | unique stable classes | SUN vs MP-20 | SUN (%) |
|---|---:|---:|---:|---:|---:|
| eSEN | 2,560 | 33.1 | 163 | 157 | 6.13 |
| eSEN | 10,000 | 32.4 | 318 | 302 | **3.02** |
| orb-mpa | 2,560 | 28.6 | 127 | 124 | 4.84 |
| orb-mpa | 10,000 | 28.2 | 276 | 269 | **2.69** |
| equflashv2 | 2,560 | 22.3 | 113 | 110 | 4.30 |
| equflashv2 | 10,000 | 21.6 | 248 | 244 | **2.44** |

The stable rate holds at 3.9x the samples, but the number of distinct stable classes
only roughly doubles (163 → 318 on eSEN). So SUN % halves. The 2,560 number
(6.13%) was inflated by the smaller N, as expected; 10k is the comparable one.
2,560 source: `results/rl-mt-uncond-2500/analysis/mp20_sun.json`.

## Ablation: plain RL vs our RL additions (Argon 4B, step 300)

Both start from the same Argon 4B SFT checkpoint (`runs/sft/qwen35_mt_argon/weights/step_492`)
and train 300 steps with the same r11 reward. Plain RL
(`configs/rl/qwen35_mt_argon_prop_r11_plain.toml`, `scripts/run_rl_argon_r11_plain.sh`)
turns off history (`MATRL_REP_MEMORY=0`), shared-discovery feedback (`MATRL_DUP_FEEDBACK=0`),
within-group dedup (`MATRL_GROUP_DEDUP=0`) and the group-diversity reward (`group_diversity = 0.0`).
Same uncond protocol as above (`scripts/eval_uncond10k.sh`, first 10,000 reconstructed).
Sources: `results/rl-mt-argon-4b-300-uncond10k/n10000/analysis/mp20_sun.json`,
`results/rl-mt-argon-4b-plain-300-uncond10k/n10000/analysis/mp20_sun.json`.

| judge | run | stable (%) | unique stable classes | SUN vs MP-20 (%) | SUN vs full MP | metastable U∧N (%) | SUN ≤ 0.1 |
|---|---|---:|---:|---:|---:|---:|---:|
| eSEN | r11 (ours) | 45.9 | 560 | **547 (5.47)** | 540 | 15.49 | 2,086 |
| eSEN | plain RL | 80.6 | 158 | 153 (1.53) | 153 | 1.56 | 309 |
| orb-mpa | r11 (ours) | 43.9 | 532 | **524 (5.24)** | 520 | 16.04 | 2,074 |
| orb-mpa | plain RL | 80.2 | 152 | 150 (1.50) | 149 | 1.71 | 314 |
| equflashv2 | r11 (ours) | 44.4 | 533 | **529 (5.29)** | 528 | 15.74 | 2,040 |
| equflashv2 | plain RL | 80.1 | 154 | 152 (1.52) | 152 | 1.73 | 306 |

Plain RL maximises the stability reward by resubmitting a few known-good structures.
About 80% of its samples are stable, but they form only about 155 classes
(about 2% of stable are unique, against about 12% for r11). Our additions cost stable
rate but give 3.5x the SUN at E_hull ≤ 0 and 6.7x at ≤ 0.1. All three judges agree.
In-domain and out-of-domain (composition-conditioned, n = 800) the two arms are tied
(held-out consensus SUN: id 33 vs 35, ood 59 vs 57; `results/RESULTS.md`), so the
additions matter where diversity has to come from the model rather than from the prompt.

## Caveats (state these next to the table)

- **Stability leads, SUN does not.** Our eSEN stable rate (32.4%) is the highest
  in the table, but SUN (3.02%) sits below PLaID++ (7.74%), below its DPO variant (6.25%), and
  in the DiffCSP/FlowMM range. The fair reading is "most stable generator, strongly
  mode-collapsed", not "competitive on SUN".
- **Collapse is our limit.** 3,237 eSEN-stable structures form only 318 distinct
  classes (9.8% of stable are unique; PLaID++ reports 55% unique). Uniqueness,
  not stability or novelty, caps SUN.
- **Held-out judges.** PLaID++ trained on eqV2 and evaluated on eSEN. We trained on
  equflashv2 and show three judges. eSEN gives our highest number.
- **Stricter novelty reference.** Against all of MP instead of MP-20, eSEN SUN is
  291 (2.91%), almost the same, so the MP-20 choice isn't what drives the number.
- **LeMat-GenBench is harsher for everyone.** Against LeMat-Bulk, PLaID++ drops to
  1.0% SUN. Ours has not yet been scored there with the full MLIP ensemble
  (MACE failed in our GenBench run).
