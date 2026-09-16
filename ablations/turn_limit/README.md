# Ablation 2 — turn limit T: the final RL model evaluated at different episode budgets

**Question.** How does the multi-turn agent's S.U.N. depend on how many turns it is
given? Take the final RL model (no retraining) and evaluate it with the episode budget
`max_turns` set to T ∈ {2, 5, 10, 20}. Everything else about the eval is identical:
same prompts, same tools, same evaluation budget (8), same reward server, same judge.

| piece | path |
|---|---|
| one budget | `eval_T.sh <T>` → `results/abl-turns-T<T>/` |
| all budgets, unattended | `chain.sh` (`--plan`, `--status`, `--stop`) |
| table | `aggregate.py` → `report-results/ablations/turn_limit/RESULTS.md` + `summary.json` |
| figure | `plot.py` → `report-results/ablations/turn_limit/turn_limit.{png,pdf}` |
| lane merge helper | `merge_lanes.py` (only used when several tracks run in parallel) |

## Run it

```bash
bash ablations/turn_limit/chain.sh --plan          # what would run; which GPUs are busy right now
setsid nohup bash ablations/turn_limit/chain.sh >> runs/abl_turns_chain.log 2>&1 < /dev/null &
bash ablations/turn_limit/chain.sh --status
bash ablations/turn_limit/chain.sh --stop
```

Knobs (env): `ARMS="2 5 10 20"` (run order; T=1 is excluded — no tool ever executes there), `ABL_MODEL` (default
`runs/rl/qwen35_mt_prop_r9/weights/step_200`, the final 4B RL model),
`ABL_TRACKS=ood` (`id,ood,bandgap,bulk` = the full r9 MT set; several tracks run as
parallel lanes on `ABL_GPUS=0,1,2,3`), `ABL_HINT=0` (see below), `ABL_REPLICAS=4`.

## Setup

- **Model:** `runs/rl/qwen35_mt_prop_r9/weights/step_200` — the 4B property-conditioned
  RL model, trained with `max_turns = 10`. Only its evaluation budget changes.
- **Track:** `mt_ood` (WBM compositions never seen in training), 100 prompts × 8 = 800
  rollouts per T — the same n as one track of the main eval. Chosen over `mt_id` because
  the r9 numbers were higher and less noisy there and it is the track least exposed to
  MP-20 recall. Other tracks are one env variable away.
- **Judge:** the training reward only (`evals/run.py judge --reference-only`,
  equflashv2), as decided — one MLIP instead of three, no orb-mpa/esen servers. The
  protocol stamp is unchanged so the pipeline accepts the runs, but the `max_turns`
  deviation is recorded in every manifest and `results/RESULTS.md` flags the sections as
  non-protocol. **The numbers are comparable across T under one judge; they are not
  comparable to the held-out consensus headline and must not be quoted as such.** If
  the paper needs one T on the full protocol, `evals/run.py judge abl-turns-T<T>`
  without `--reference-only` re-judges the same rollouts with all three judges.
- **Prompt:** exactly the training prompt (`ABL_HINT=0`); the system prompt states the
  budget ("at most T turns") and the env appends the usual countdown reminder to tool
  results, both of which already scale with T. `max_evaluations` stays 8: an
  evaluation needs a turn to spend it in, so the effective evaluation budget is
  bounded by T on the short budgets — that is part of what "fewer turns" means.
- **T=10 is the protocol default**, so it doubles as a consistency check against the
  REF column of `results/rl-mt-r9-200` (36 / 800 S.U.N. ≤ 0 on `mt_ood`).

## The short budgets — read before interpreting T=1 and T=2

verifiers stops an episode at `max_turns` *before* executing the last turn's tools.
So at **T=1 no tool ever runs**: the only scorable episode is a `propose_structure`
paired with `submit` in the same (only) message. At **T=2** exactly one turn of tools
executes, then the final message must carry the submit. The model was trained at T=10
with a prompt that says a proposal on the final turn "can never be submitted", and a
smoke of the *cold start* at T=2 (2026-09-16, 16 rollouts) submitted in 0 of 16
(turn 1 retrieve, turn 2 propose, no submit) despite the countdown reminder. Expect
T=1 to be ~0 and T=2 to be dominated by submit rate rather than chemistry; the
table's `recon. (submitted)` and `episodes with a submit call` columns say which.

Two things are in place so that those points measure the agent and not an artifact:

1. `matrl/rubrics/multiturn.py` — the reward now honors a `propose_structure` paired
   with its `submit` in the final message (mirroring the tool's `c<n>` registration),
   which the offline metric (`evals/reconstruct.py`) already counted. Reward and
   metric agree; nothing else changes.
2. `ABL_HINT=1` adds a prompt sentence saying so (`final_turn_propose_hint`,
   `matrl/data/targets.py`). Off by default — the ablation's point is the budget, not
   the prompt. Use it only as a diagnostic variant (`ABL_NAME_SUFFIX=-hint`) if T=1/2
   turn out to be pure submit-rate failures.

## Cost

~45 min per T on one GPU at T=10 (generation ~30 min + judging), less for small T,
~1.5 h at T=20: **about 3.5 h for the four budgets**, reward servers on GPU 7. The chain
waits for the eval GPUs to be free of other tenants' jobs before each run.

## Reading the result

`RESULTS.md`: per T, S.U.N. ≤ 0 and < 0.1 (REF), reconstruction = explicit submits,
the stable/unique/novel funnel, and from the rollouts themselves: turns actually
used, fraction of episodes hitting the budget, `evaluate_structure` calls per episode,
fraction with a submit call. The figure: panel (a) S.U.N. vs T, panel (b) turns and
evaluations used vs the budget. The claim this supports has the form "S.U.N. rises
from X % at T=2 to Y % at T=10 and saturates by T=20 for the same policy"; panel (b)
says whether a policy given 20 turns spends them. Points are 800 rollouts: at 2–5 %
S.U.N. that is 16–40 structures, so ±1 pp is the noise floor — read the trend, not
adjacent differences.
