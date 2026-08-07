# S.U.N. — Qwen3.5-4B (base), r3 protocol

Source: `runs/eval-r3-base-fast/` · n=100 examples × R=8 rollouts = 800 per track.

Single-turn and multi-turn are reported **separately** (never merged).
`equflashv2` is the **training reward**, shown as an in-distribution
**reference column — not a held-out judge**. The held-out consensus is
`orb-mpa` + `eqv3` only. The headline read is the **gap** between them:
a large gap flags reward-hacking.

## Single-turn

| track | n | equflashv2 (ref) | orb-mpa | eqv3 | held-out consensus |
|---|---:|---:|---:|---:|---:|
| _(no data yet)_ | | | | | |

## Multi-turn

| track | n | equflashv2 (ref) | orb-mpa | eqv3 | held-out consensus |
|---|---:|---:|---:|---:|---:|
| mt_id | 800 | 0 (0.0%) | – | – | – |
| mt_ood | 800 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

## Reward vs held-out gap

| track | equflashv2 (reward) | held-out consensus | gap |
|---|---:|---:|---:|
| mt_ood | 0.0% | 0.0% | +0.0 pp |

## Consensus detail

With two held-out judges, `need = 2//2+1 = 2`, so **majority is
identical to unanimous**; `any` is the permissive bound. The spread
between unanimous and any is how much a claimed discovery depends on
which MLIP scored it.

- `mt_ood`: judges ['orb-mpa', 'eqv3'] — unanimous 0, majority 0, any 0 (of 800); per-judge {'orb-mpa': 0, 'eqv3': 0}

## S/U/N funnel (single-turn)

| track | judge | reconstructed | stable@0.1 | unique | novel | SUN |
|---|---|---:|---:|---:|---:|---:|
| _(no data yet)_ | | | | | | |

## S/U/N funnel (multi-turn)

| track | judge | reconstructed | stable@0.1 | unique | novel | SUN |
|---|---|---:|---:|---:|---:|---:|
| mt_id | equflashv2 | 0/800 | 0 | 0 | 0 | 0 |
| mt_ood | equflashv2 | 0/800 | 0 | 0 | 0 | 0 |
| mt_ood | orb-mpa | 0/800 | 0 | 0 | 0 | 0 |
| mt_ood | eqv3 | 0/800 | 0 | 0 | 0 | 0 |
