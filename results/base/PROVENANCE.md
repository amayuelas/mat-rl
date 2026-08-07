**Model:** `Qwen/Qwen3.5-4B` (untrained base) ·
**Run:** `runs/eval-base-full-800` ·
**Date:** 2026-08-03 ·
**Protocol:** r3 (`honest_stability=true`, MT `max_turns=10` / `max_evaluations=8`,
equflashv2 in-rollout scoring) · **n=100 × r=8 = 800 per track**.

**Tracks:** in-domain, out-of-domain, unconditional — single-turn and
multi-turn. The application tracks (`st_app` / `mt_app`, lead-free
perovskites) are **deliberately deferred, not failed**: absent rows below
mean "not yet run".

Reward server: equflashv2-OAM, `relax_max_batch=1` (serial relax — batched
relax hits a device-side assert on heterogeneous cells). ST and MT grids ran
in parallel against separate equflashv2 replicas.
