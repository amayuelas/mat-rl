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
| :8310 | 2998 | 8689 | 0.650 | 1.956 | 6.050 | 13378 | 7991 |
| :8320 | 1507 | 4210 | 0.593 | 1.989 | 6.222 | 7094 | 5513 |
| :8330 | 2300 | 3719 | 3.595 | 0.010 | 0.026 | 1034 | 3417 |

**Fleet total:** 16618 structures relaxed, 21506 GPU-seconds busy across 4 replicas (0.77 structures/s aggregate).

## Per-sample generation time (measured)

_(no track_timings.tsv yet)_
