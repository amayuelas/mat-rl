# Pb-free perovskite protocol

## Targets

All gaps use the same tracked MatterSim head (`weights/band_gap.pt`). Do not
mix them with experimental, DFT, or legacy MEGNet values.

| Reference | Target gap | Accepted interval |
|---|---:|---:|
| CsPbI3 | 1.410437 eV | 1.210–1.610 eV |
| CsPbBr3 | 1.743295 eV | 1.543–1.943 eV |
| CsPbCl3 | 2.204570 eV | 2.005–2.405 eV |

## Full-success criteria

A candidate counts only when it:

1. contains no Pb and has reduced ternary ABX3 composition;
2. has a finite `evaluate_structure` result below `0.1 eV/atom` above hull;
3. has a MatterSim gap within `0.2 eV` of its target, predicted on the
   relaxed structure; and
4. has `max_similarity_to_known < 0.9` (a failed similarity lookup counts as
   not novel).

`strict_application_submit` enforces composition and completed measurements
(including a band gap taken after relaxation); the numerical stability, gap,
and novelty thresholds remain reported outcomes. Only the submission the
guard accepted is scored: a rollout without one fails every criterion and is
never backfilled with its best-evaluated candidate.
CHGNet and MatterSim are screening surrogates, not evidence of experimental
synthesizability.

## Minimum report

Report completed rollouts, accepted submissions, Pb-free and ABX3 rates,
stability and novelty rates, gap-hit and full-success rates, median absolute
gap error, and tool failures. Keep candidate-level rows with formula,
`e_above_hull`, similarity, predicted gap, target, and absolute error.

`scripts/pb_free_perovskite_eval.py` produces this report (`summary.json`,
overall and per reference) and the candidate rows (`candidates.jsonl`). All
rates are over all rollouts.
