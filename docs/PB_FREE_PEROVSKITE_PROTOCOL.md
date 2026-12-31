# Pb-free perovskite protocol

## Targets

`cache/applications/pb_perovskite_refs.json` holds the target gap of each lead
reference. The table in the repository is the one used in the reported run
(3 x 512 episodes). Its values are **MEGNet** predictions, while the agent's
tool and the scoring of the candidates use the MatterSim head
(`weights/band_gap.pt`). The two models differ on the references themselves:

| Reference | Target used (MEGNet) | Same structure, MatterSim head |
|---|---:|---:|
| CsPbI3 | 1.500 eV | 1.410 eV |
| CsPbBr3 | 2.156 eV | 1.743 eV |
| CsPbCl3 | 2.282 eV | 2.205 eV |

For a new study, put the targets on the scale of the tool, so that the
systematic error of the predictor cancels in the difference:

```bash
MATRL_BAND_GAP_URL=http://127.0.0.1:8306/band_gap \
    .venv/bin/python scripts/pb_free_perovskite_eval.py --build-refs
```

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
EquFlashV2 and MatterSim are screening surrogates, not evidence of experimental
synthesizability.

## Minimum report

Report completed rollouts, accepted submissions, Pb-free and ABX3 rates,
stability and novelty rates, gap-hit and full-success rates, median absolute
gap error, and tool failures. Keep candidate-level rows with formula,
`e_above_hull`, similarity, predicted gap, target, and absolute error.

`scripts/pb_free_perovskite_eval.py` produces this report (`summary.json`,
overall and per reference) and the candidate rows (`candidates.jsonl`). All
rates are over all rollouts.
