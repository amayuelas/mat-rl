# Reward components: the two venvs, and how the bulk-modulus reward was dead

## The short version

Before any RL run, on any machine:

```bash
bash scripts/check_reward_components.sh
```

If it reports `FAIL bulk-modulus`, install `atomistics` into **prime-rl's**
venv (not mat-rl's):

```bash
PRIME=/share/edc/home/aamayuelasfernandez/prime-rl-upgrade
~/.uv-latest/uv pip install --python "$PRIME/.venv/bin/python" --no-deps "atomistics>=0.3.8"
```

`--no-deps` is deliberate: the transitive deps are already present, and a full
resolve can move `torch`, which this venv pins deliberately.

## Why this is easy to get wrong

There are **two** virtualenvs, and the reward code runs in the one you are
least likely to check:

| venv | runs |
| --- | --- |
| `mat-rl/.venv` | data prep, eval scripts, ad-hoc analysis |
| `prime-rl-upgrade/.venv` | the trainer, the orchestrator, **and the env server** |

The env server executes the agent's tools and computes the rubric — so the
reward's dependencies must be in **prime-rl's** venv. `atomistics` is declared
in `mat-rl/pyproject.toml` (`dev` and `properties` extras), which makes
`import atomistics` succeed from `mat-rl/.venv` and gives a false all-clear.

## What it cost

`atomistics` was never installed in prime-rl's venv, so
`bulk_modulus_target_reward` failed on every call from the first RL run to
2026-09-06:

| run | elastic-fit failures |
| --- | ---: |
| 4B r9 — published as `amayuelas/Qwen3.5-4B-MatRL-MT-RL` | 2143 |
| 4B r9b | 654 |
| 9B (first attempt) | 377 |

`bulk_modulus_frac = 0.1`, so roughly a tenth of training tasks carried a dead
reward component. Those rollouts still trained against validity, novelty and
stability — the signal was partial, not corrupt — but no bulk-modulus
objective was ever optimized. **The published 4B RL model's SUN numbers are
unaffected** (SUN does not depend on bulk modulus); any bulk-modulus property
claim about that model is not supported by its training.

## Why nobody noticed

Every reward component in this project fails **softly**. A broken one logs a
warning per rollout and contributes nothing. Total reward still rises, loss
still moves, the run finishes clean. Nothing in the step line says a tenth of
the signal is missing.

The same shape bit twice more in one day:

- **band-gap head OOMing.** It shared a GPU with equflashv2, which grew to
  39.9 of 40 GiB and starved it. The head answered `/health` fine and OOMed on
  every actual prediction — 44 failures before it was moved to a card whose
  neighbour has a *fixed* allocation (vLLM at `gpu_memory_utilization=0.85`)
  rather than a greedy one.
- **`optimization_dtype = "bfloat16"`.** Not a reward bug, same failure shape:
  200 steps, zero errors, and a model identical to its init, because at
  `lr=1e-6` every Adam update rounded away in bf16.

**`/health` is not evidence of function.** `check_reward_components.sh`
therefore performs real computations — a relaxed NaCl energy, a Si band gap,
an `ElasticMatrixWorkflow` import — and is wired into the RL launcher's
preflight so a degraded reward stops the run instead of quietly halving it.

## Related

- `scripts/check_rl_is_learning.sh` — the analogous check for the optimizer:
  diffs two checkpoints and fails if the weights are not moving.
