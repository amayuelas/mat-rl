# Phase 1 baseline: from-scratch evals + cold-start SFT (2026-07-10 → 07-12)

Protocol: plans/matrl_eval_conditioning_plan.md. Six tracks (ST/MT ×
ID/OOD/unconditional), n=100 prompts × r=8 rollouts = 800/track. Judges per
plan §2: raw = single-point CHGNet on as-generated geometry; MACE = held-out
MACE-relax judge (Tier 2). S.U.N. = stable(≤0.1 eV/atom) ∧ unique ∧ novel,
PLaID-aligned; `proto` = species-blind new-prototype subset of novel.
DFT certification (Tier 3) not yet run for this phase.

Models:
- **base**: Qwen/Qwen3.5-4B, no training
- **gemini**: gemini-3.1-pro-preview via OpenAI-compat API (thought-signature
  compat patch for MT; ST at MAXTOK=16384 after the truncation incident, §Notes)
- **sft-st**: runs/sft/qwen35_st_v3/weights/step_700 — 1875 Gemini ST traces
  (rubric-filtered from 3000, $12.80)
- **sft-mt**: runs/sft/qwen35_mt_v3/weights/step_180 — 477 Gemini MT tool-use
  traces (converter gates, from 1000 episodes ≈ $52)

## Rubric reward (mean/track)

| track | base | gemini | sft-st | sft-mt |
|---|---|---|---|---|
| st_id | 0.68 | 1.83 | **2.09** | — |
| st_ood | 0.66 | 2.15 | **2.38** | — |
| st_uncond | 0.30 | **2.92** | 2.89 | — |
| mt_id | 0.06 | **2.17** | — | 1.89 |
| mt_ood | ~0 | **2.31** | — | 2.07 |
| mt_uncond | −0.04 | **2.60** | — | 2.18 |

## S.U.N. per 800 (raw judge / MACE-relax judge)

| track | base | gemini | sft-st | sft-mt |
|---|---|---|---|---|
| st_id | 1 / 0 | 10 / 4 | 1 / **11** | — |
| st_ood | 1 / 0 | 21 / 16 | 6 / **16** | — |
| st_uncond | 0 / 0 | **22 / 21** | 9 / 9 | — |
| mt_id | 0 / 0 | 15 / 28 | — | 12 / **27** |
| mt_ood | 0 / 0 | 19 / 25 | — | 11 / **26** |
| mt_uncond | 0 / 0 | **46 / 39** | — | 15 / 15 |

New-prototype subset (MACE judge): gemini 3/10/1 (ST), 6/7/13 (MT);
sft-st 3/4/0; sft-mt 6/6/2. Base: 0 everywhere.

Constraint satisfaction (conditional tracks, literal/exact): base 0.78–0.84;
gemini 0.95–0.99; sft-st 0.87–0.89; sft-mt 0.89–0.90.

## Findings

1. **Base Qwen3.5-4B is a true zero baseline** — 2 S.U.N. raw across 4,800
   attempts, 0 under MACE; cannot drive the MT tool loop at all
   (0–2 reconstructed submissions per 800 episodes).
2. **Distillation transferred the protocol, not yet the full chemistry.**
   Both students recover 85–110% of teacher rubric reward. sft-mt matches or
   beats the teacher's S.U.N. on conditional MT under the held-out judge
   (27/26 vs 28/25) but reaches only 15 vs 39 on free discovery (mt_uncond) —
   expected: just 88/477 training traces were unconditional.
3. **No judge-gaming signal**: student S.U.N. counts *rise* under the MACE
   judge they were never trained against (relaxation reveals near-hull
   structures the raw single-point score misses). Gemini's ST S.U.N. drops
   slightly under MACE (its as-generated geometries flatter CHGNet slightly).
4. **The uniqueness gate is the universal bottleneck**: every model wastes
   most of its stable output on duplicates (gemini st_uncond: 390 stable → 71
   unique; sft-st st_uncond: 232 → 20). The ST lineage has stability without
   diversity; the MT lineage (check_novelty tool) has diversity discipline
   with weaker stability. Both deficits are the RL targets (group-uniqueness
   gates + S.U.N.-conjunction bonus; cf. Park & Walsh's diversity-reward
   finding, plan §1).
5. **Cheap vs deep novelty is measurable**: gemini's conditional-ST novel
   structures are prototype-rich (8/10 new prototypes on st_id raw) while its
   unconditional novel output is ~all element-swaps on known motifs (0–1/22).
   The novel_prototype column should be tracked through RL.
6. **Constraint drift exists in both students** (~0.88 vs teacher's ~0.98) —
   watch in RL; S.U.N. pressure rewards drifting off the prompted chemistry.

## Notes / incidents (affect interpretation)

- Gemini MT needed a thought-signature compat patch (matrl/gemini_compat.py);
  its MT runs use Google's dummy-signature escape hatch, which discards
  inter-turn reasoning state — Gemini MT numbers are a mild lower bound.
- First Gemini ST run was invalidated (~50% rollouts truncated at
  max_tokens=4096 by thinking tokens; truncation explained ~100% of its
  format failures). Rerun at 16384 (0–5/800 truncated). Qwen ran no-think —
  unaffected. Lesson: always check `is_truncated` before reading model deltas.
- MACE judge timeouts score as non-discovery: ≤26/800 on most tracks but
  114/800 on base st_uncond (junk cells) — base numbers there are a floor,
  which does not change any conclusion.
- ~1.4% of Gemini MT rollouts abort on MALFORMED_FUNCTION_CALL (counted as
  errors, scored as non-discovery).

## Costs (Gemini API, whole phase)

Eval grids incl. reruns + 3000 ST traces ($12.80) + 1000 MT episodes (~$52):
≈ $130–150 total.

## Next (RL stage)

Both lineages cold-started and evaluated; 8 GPUs free. RL configs: point
configs/rl/qwen35_mt_honest.toml [model].name at
runs/sft/qwen35_mt_v3/weights/step_180; create ST twin. Watch: uniqueness
(finding 4), constraint drift (finding 6), novel_prototype share (finding 5).
DFT certification (Tier 3, ~50 stratified) before any discovery claim.
