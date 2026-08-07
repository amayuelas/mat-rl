# Reward speed — equflashv2 (r3 training reward)

Measured during the base-model generation phase: four equflashv2
replicas (one GPU each), serving in-rollout `relax_score`.

**Relax is now coalesced.** `relax_score` used to post one structure
per request; concurrent rollouts then had many relax requests in
flight at once, and the single-GPU server degraded ~18x under that
(measured: 1.78s alone, 23.8s each at 4 concurrent, 275-620s under a
live grid, with the GPU ~96% IDLE). `RemoteMLIPEvaluator` now drains
pending relaxes through one in-flight batched request, the same
pattern `score` already used. `requests` < `structures` below is that
batching; `p50 s/structure` is the latency the reward loop feels.

## Per-replica (relax endpoint, whole generation phase)

| replica | requests | structures | structures/s | p50 s/str | p90 s/str | GPU-s busy | peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| :8300 | 580 | 1013 | 0.354 | 2.156 | 6.440 | 2858 | 4118 |
| :8310 | 566 | 983 | 0.365 | 2.108 | 6.287 | 2693 | 4631 |
| :8320 | 358 | 567 | 0.288 | 3.125 | 6.437 | 1967 | 3280 |
| :8330 | 148 | 275 | 0.354 | 2.076 | 6.366 | 778 | 3322 |

**Fleet total:** 2838 structures relaxed, 8296 GPU-seconds busy across 4 replicas (0.34 structures/s aggregate).

## Per-sample generation time (measured)

Measured by vf-eval's own progress counter: one 'group' is one
example = R=8 rollouts. Rollouts run concurrently against one vLLM
server per grid, so these are **amortized** per-sample costs — the
number to use for planning a grid, not the latency of a single
isolated rollout. Wall includes environment setup and the one-time
Triton kernel compile.

| track | groups | rollouts | wall | s/example | s/rollout |
|---|---:|---:|---:|---:|---:|
| st_uncond | 100 | 800 | 14m41s | 8.81s | 1.101s |
| st_app | 60 | 480 | 13m10s | 13.17s | 1.646s |
| st_id | 100 | 800 | 19m50s | 11.90s | 1.488s |
| st_ood | 100 | 800 | 20m56s | 12.56s | 1.570s |
| mt_app | 60 | 480 | 35m17s | 35.28s | 4.410s |
| mt_uncond | 100 | 800 | 53m03s | 31.83s | 3.979s |
| mt_id | 100 | 800 | 81m57s | 49.17s | 6.146s |
| mt_ood | 100 | 800 | 97m45s | 58.65s | 7.331s |

**Single-turn:** 11.61s per example, 1.45s per rollout (mean of 4 tracks).
**Multi-turn:** 43.73s per example, 5.47s per rollout (mean of 4 tracks).
**MT/ST ratio:** 3.8x — multi-turn episodes make up to 8 in-rollout `evaluate` calls (each a relax) against single-turn's one terminal scoring.
