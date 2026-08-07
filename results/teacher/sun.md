# S.U.N. — Gemini teacher, r3 protocol

Source: `runs/eval-r3-teacher-fast/` · n=100 examples × R=8 rollouts = 800 per track.

Single-turn and multi-turn are reported **separately** (never merged).
`equflashv2` is the **training reward**, shown as an in-distribution
**reference column — not a held-out judge**. The held-out consensus is
`orb-mpa` + `eqv3` only. The headline read is the **gap** between them:
a large gap flags reward-hacking.

## Single-turn

| track | n | equflashv2 (ref) | orb-mpa | eqv3 | held-out consensus |
|---|---:|---:|---:|---:|---:|
| st_id | 800 | 4 (0.5%) | – | – | – |
| st_ood | 800 | 21 (2.6%) | – | – | – |
| st_uncond | 800 | 6 (0.8%) | – | – | – |
| st_app | 480 | 0 (0.0%) | – | – | – |

## Multi-turn

| track | n | equflashv2 (ref) | orb-mpa | eqv3 | held-out consensus |
|---|---:|---:|---:|---:|---:|
| mt_id | 800 | 0 (0.0%) | – | – | – |
| mt_ood | 800 | 0 (0.0%) | – | – | – |
| mt_uncond | 800 | 0 (0.0%) | – | – | – |
| mt_app | 480 | 0 (0.0%) | – | – | – |

## Reward vs held-out gap

_(needs both passes)_

## Consensus detail

With two held-out judges, `need = 2//2+1 = 2`, so **majority is
identical to unanimous**; `any` is the permissive bound. The spread
between unanimous and any is how much a claimed discovery depends on
which MLIP scored it.

_(no consensus rows yet)_

## S/U/N funnel (single-turn)

| track | judge | reconstructed | stable@0.1 | unique | novel | SUN |
|---|---|---:|---:|---:|---:|---:|
| st_id | equflashv2 | 793/800 | 214 | 8 | 4 | 4 |
| st_ood | equflashv2 | 790/800 | 212 | 24 | 21 | 21 |
| st_uncond | equflashv2 | 799/800 | 52 | 11 | 6 | 6 |
| st_app | equflashv2 | 480/480 | 0 | 0 | 0 | 0 |

## S/U/N funnel (multi-turn)

| track | judge | reconstructed | stable@0.1 | unique | novel | SUN |
|---|---|---:|---:|---:|---:|---:|
| mt_id | equflashv2 | 701/800 | 0 | 0 | 0 | 0 |
| mt_ood | equflashv2 | 735/800 | 0 | 0 | 0 | 0 |
| mt_uncond | equflashv2 | 671/800 | 0 | 0 | 0 | 0 |
| mt_app | equflashv2 | 446/480 | 0 | 0 | 0 | 0 |
