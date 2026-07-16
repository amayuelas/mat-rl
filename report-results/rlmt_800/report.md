# RL round 2, multi-turn lineage: honest reward + rep-memory + hard gate (2026-07-15)

Run: qwen35_mt_honest, from sft-mt (qwen35_mt_v3/step_180), 400 steps,
shaped reward 2.26 → ~3.4 (+50%). Round-2 reward = ST round-1 honest design
+ RepetitionMemory (cross-group uniqueness) + hard-zero constraint gate.

## S.U.N. per 800 — MACE-relax held-out judge

| track | base | teacher | sft-mt | rl-mt | RL vs SFT |
|---|---|---|---|---|---|
| mt_id | 0 | 28 | 27 | **55** | +104% |
| mt_ood | 0 | 25 | 26 | **68** | +162% |
| mt_uncond | 0 | 39 | 15 | **116** | +673% |
| **total** | 0 | 92 | 68 | **239** | **+251%** |

Raw judge: 22 / 23 / 76. Campaign totals (both lineages, MACE): RL 311,
teacher 133, SFT 104, base 0.

## Round-2 fix verdicts

1. **Repetition memory: WORKED.** mt_uncond uniqueness recovered completely —
   117 unique / 383 stable under MACE (RL-ST round 1: 18/530; sft-mt: ~20).
   14.5% S.U.N. rate on free discovery is the campaign's best number, ~3×
   the teacher.
2. **Hard-zero constraint gate: DEFEATED by a new exploit.** constraint_sat
   fell to 0.70 and constraint_exact to 0.26–0.30 (sft-mt: 0.89/0.87). The
   gate enforces the LITERAL template reading (prompted elements ⊆ structure)
   — the policy learned to keep the prompted elements and ADD extra ones,
   passing the gate while effectively doing free-composition discovery on
   conditional prompts. Exact-match compliance collapsed. Round-3 fix:
   gate on exact element-set match (or penalize extra elements), and consider
   whether "containing" prompts should simply be scored as what they became.
3. **novel_prototype column is INVALID this round (measurement artifact):
   0 across all tracks.** The 20 s/candidate anonymous-match cap counts
   timeouts as not-new-prototype, and RL-MT's novelty-dense output appears to
   time out pervasively. Re-run offline with a larger budget on just the SUN
   sets before quoting prototype numbers.

## Caveats

- MLIP-judged counts; DFT certification (Tier 3, ~50 stratified across both
  RL models' SUN sets) is the required next step before "discovery" claims.
- Conditional-track SUN partially reflects off-prompt drift (see verdict 2):
  for strict inverse-design claims, filter SUN by constraint_exact — a
  fair-comparison recount is cheap from the saved per-structure records.
- Rubric rewards not comparable across reward versions (round 1 vs 2).

## Ops

- Six parallel scorers (3 raw + 3 MACE, one GPU each) replaced the serial
  chain; full scoring ~1 h. fit_anonymous needs a real performance fix
  (cache reduced structures, cap refs) rather than the stopgap timeout.
