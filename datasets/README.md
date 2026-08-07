# SFT datasets

Teacher-distilled supervised-finetuning data for the MatRL student models.

> **Every row here comes from `mp20_train`.** Nothing in this directory may be
> derived from `mp20_val` — that is the split the evaluation grids score on
> (`runs/eval-*-full-800`, `results/RESULTS.md`). Training on val rows would
> silently invalidate every base-vs-teacher-vs-student comparison, and nothing
> downstream would flag it. Provenance is asserted mechanically at conversion
> time, not just documented here.

## Contents

| file | rows | turn mode | split | teacher | est. tokens p50 / p90 / max |
|---|---:|---|---|---|---|
| `sft_st_train.jsonl` | 1856 | single-turn | `mp20_train` | `gemini-3.1-pro-preview` | 459 / 479 / 532 |
| `sft_mt_train.jsonl` | 1220 | multi-turn | `mp20_train` | `gemini-3.1-pro-preview` | 2020 / 3235 / 8120 |

Sequence lengths are covered by the configs: ST `seq_len = 2048` (max trace 532),
MT `seq_len = 12288` (max trace 8120) — **0% truncation on both**. Note the MT
traces are ~4x longer than single-turn (median 26 messages); training MT at the
ST config's 2048 would silently truncate 48% of rows.

## Provenance

**Single-turn** — 3,000 raw teacher responses on MP-20 train prompts
(`data/sft/st_traces_gemini31.jsonl`, prompt ids `train-000000`…), rejection
sampled through the matrl rubric by `scripts/filter_sft_traces.py` → 1,856 rows
(61.9% accept). Single-turn traces contain only the model's own response
(reasoning + `<structure>`), no tool results, so they are independent of the
MLIP relaxation protocol and did not need re-collection.

**Multi-turn** — fresh teacher rollouts through the r3 environment
(`scripts/collect_mt_sft.sh` → `runs/distill-mt-gemini31-r4`), converted by
`scripts/convert_rollouts_to_sft.py`. Unlike single-turn, MT traces **embed
real tool results** (`evaluate_structure` returns relaxed `e_above_hull`), so
the collection protocol must match what the student will face at RL time:

    max_turns 10 / max_evaluations 8      r3 env shape
    relax 20 steps / fmax 0.1             matrl.rubrics.stability defaults

A mismatch teaches the student to expect feedback it will never receive. This
is why the July MT collections were not simply reused after the relaxation
protocol churned.

## Quality gates (multi-turn)

`convert_rollouts_to_sft.py` keeps a trace only if it has an explicit `submit`
with a valid structure, passes validity, scores stability above the gate, and
is not a rediscovery of a known MP entry.

Actual r4 yield: **1220/1500 (81.3%)** — dropped on validity (128), submit (80),
novelty (72), stability (0). Compare the Jul-29 r3 collection: 193/451 (43%).

The zero stability drops are **not** a disabled gate: gates apply in order, and
the 128 traces with `stability_reward <= 0` are exactly the 128 that already
failed validity (an invalid structure scores zero stability by construction),
so they are attributed to the earlier gate. The real quality difference is
visible upstream — 8.5% of r4 rollouts scored zero stability versus 48% of the
r3 rollouts, which is why the yield nearly doubled.

## Sizing the SFT run

`scripts/run_sft_r3_when_ready.sh` derives `max_steps = ceil(rows / batch) * 3`
(3 epochs) and writes it into the config, so row count must be final before
training starts. It also aborts below a sanity floor (ST 600, MT 150) rather
than training on a truncated dataset.

## Publishing

The SFT configs read from the HF hub (`[data] name = "amayuelas/matrl-sft-*"`),
so these files are pushed there before training. The local copies here are the
source of truth for provenance.
