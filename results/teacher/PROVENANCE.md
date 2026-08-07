**Model:** `gemini-3.1-pro-preview` (teacher) · **Run:** `runs/eval-teacher-full-800` ·
**Date:** 2026-08-04 · **Mode:** gemini (OpenAI-compat endpoint) ·
**n=100 × r=8 = 800 per track** · tracks: id / ood / uncond, single- and
multi-turn (application tracks not run).

Sampling: `max_tokens=16384` (reasoning tokens count against the completion cap;
the 2026-07-11 run used 4096 for MT and silently truncated), concurrency 32.

**Reward-path relaxation:** 20 steps / fmax 0.1 — identical to the base run, so
the two are directly comparable. Judge protocol is independent (sun_from_eval:
200 steps, fmax 0.02).
