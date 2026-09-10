# Eval runbook (LEGACY — 200-step protocol)

> **Superseded 2026-09-10 by [`evals/README.md`](../evals/README.md)** — the
> `evals/` pipeline (500 steps / fmax 0.02, orb-mpa + esen held out, E_hull ≤ 0
> headline, property-conditioned tracks, one CLI). Every hard-won rule below is
> enforced by its preflight; this file stays as the record of why.

The one documented way to evaluate a model. Written after 2026-08-03/04, where
an ad-hoc run took ~20h instead of ~4h — **almost every failure was silent**:
killed workers, failed tracks, and a judge that reconstructed nothing all look
identical to "still running" or "the model scored zero".

## TL;DR

```bash
# 0. fleet up (once per machine)
bash scripts/run_mlip_servers.sh --backends equflashv2,orb-mpa,eqv3 --gpus 7,5,6

# 1. run everything
bash scripts/eval_pipeline.sh base    Qwen/Qwen3.5-4B        local 0,1,3
bash scripts/eval_pipeline.sh teacher gemini-3.1-pro-preview gemini

# 2. watch / stop
bash scripts/eval_pipeline.sh base --status
bash scripts/eval_pipeline.sh base --stop      # atomic, kills whole process trees
```

Output: `results/RESULTS.md` (regenerated, never hand-edited), backed by
`results/<model>/raw/*.json`.

## Stages

`preflight → generate → verify → judge (parallel) → tables`

Each stage fails loudly and refuses to continue on a broken run.

## Preflight checks — and the incident each one prevents

| Check | Incident it prevents |
|---|---|
| frozen MP phase diagram present | env fails to load; grid still exits 0, producing no data |
| `worker_heartbeat_timeout >= 300s` | 30s default kills MT workers mid-rollout, silently, forever |
| no orphaned `vf-eval`/`EnvWorker` | orphans hold GPUs **and write into the output tree**, creating duplicate `results.jsonl` |
| output dir does not exist | mixing runs/protocols silently corrupts results |
| MLIP fleet healthy | a down judge renders as a column of zeros indistinguishable from real ones |
| relax protocol stamped into provenance | 500/0.02 vs 20/0.1 silently changes what is being measured |

## Hard-won rules

1. **Always launch in process groups (`setsid`) and stop with `kill -- -PGID`.**
   Killing the bash wrapper leaves `vf-eval` + its ~9GB workers alive. Nine such
   orphans accumulated in one session and cut throughput ~20x (relax 0.5/min vs
   10/min) while silently contaminating the output.
2. **Never trust exit codes from `run_eval_grid.sh`.** `cmd && echo DONE` shields
   failures from `set -e`; a grid where every track died still exits 0. Verify
   rollout counts on disk.
3. **`grep -a` on track logs.** Progress-bar CRs make them look binary, so a
   plain `grep -c 'heartbeat timeout'` silently prints nothing.
4. **Judge reference and held-out separately.** One combined pass folds the
   training reward into the consensus and erases the reward-vs-held-out gap.
5. **Parallelise judging by `eqv3` replica.** eqv3 gates every held-out pass
   (p50 10–18s/structure vs orb-mpa 2.5s) and relax is served one structure at a
   time. Serial: ~24h for a 6-track run. Two streams + a reference stream: ~4h.
6. **Check `reconstructed`, not just SUN.** The judge rebuilds MT by replaying
   tool calls and needs an explicit `submit`. Qwen3.5-4B base submitted in
   **2 of 800** `mt_id` rollouts while proposing in 781, so strict SUN measured
   submit-rate, not chemistry. The pipeline warns when reconstruction < 5%.
7. **MT fallback = LAST PROPOSED, never best-evaluated.** Choosing the candidate
   with the lowest `e_above_hull` selects on the quantity being reported. On
   base `mt_id` that inflated held-out consensus from 6 (ST) to 15 — an
   advantage largely from best-of-N selection, not better structures.
   `MATRL_FALLBACK_BEST_EVALUATED=1` exists for diagnostics only.
8. **GPU utilisation is a misleading health metric for the reward server.**
   Serial batch-1 relax blocks callers while leaving the GPU ~11% busy. Use
   `p50_s` and request counts.

## Interpreting the tables

- ST and MT always reported separately.
- `equflashv2` is the **training reward** — a reference column, not held out.
- Held-out consensus = unanimous `orb-mpa` ∩ `eqv3`.
- Headline = the gap between reference and held-out consensus. Large gap ⇒
  likely reward hacking.
- **Judges disagree more than you'd expect.** On base `st_id` they agreed on
  stability (39/45/44) but diverged on novelty (30/36/20), collapsing consensus
  to 6. Some of any model's gap is judge disagreement, not hacking.
- MT rows carry both **strict** (did it commit within budget?) and **fallback**
  (was what it built any good?). Report both; they answer different questions.

## Cost (API models)

`vf-eval` under-reports Gemini usage ~15–30x because reasoning tokens are
invisible to it. Measured: a single-turn prompt billed 10,469 output tokens
against 381 visible. Budget from the pipeline's cost probe, not from metadata.
Measured 2026-08-04: ~$0.076/rollout ⇒ ~$61 per 800-rollout ST track.
