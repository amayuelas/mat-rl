# Reward-ablation matrix (drafted 2026-07-17)

Purpose: convert the campaign's reward claims from CONFOUNDED to CAUSAL.
Current evidence compares ST-round-1 (no rep-memory, soft/literal gate) to
MT-round-2 (rep-memory, hard/literal gate) — but those runs also differ in
lineage, cold start, prompt version, and reward version. No single mechanism
is cleanly isolated. Each ablation below toggles ONE knob, everything else
fixed, and reads the held-out MACE judge.

Do NOT launch until the DFT precision verdict is in (task #19): if precision
is low the reward changes anyway and these ablations would be run on a reward
we're about to replace.

## Controlled defaults (fixed across all arms unless it's the toggled knob)

- Lineage: **ST** (cheapest per step; the collapse is clearest single-turn).
  Mechanism claims are architecture-independent — one lineage suffices.
- Cold start: `runs/sft/qwen35_st_v3/weights/step_700` (same for all arms).
- Steps: **150** (collapse + constraint behavior appear by ~120; ablations
  establish EFFECT DIRECTION, not the peak number — full 500 is for the
  headline run only). ~3–4 h/arm on 8 GPUs, 3/4/1 layout + pooled scoring.
- Prompt mix: 60/20/20, "composed only of" wording (round-3), fixed.
- Eval: the 3 ST tracks × 800, MACE judge; headline metric = unique/stable
  ratio and S.U.N. on **st_uncond** (collapse-sensitive) + constraint_exact
  on the conditional tracks.
- Seed: fixed; ideally 2 seeds/arm for the Tier-1 pair (noise control), but
  1 seed acceptable if GPU-limited — note it.

## Tier 1 — claims we actually make (MUST run)

### A1. Repetition memory (cross-group uniqueness) — THE headline ablation
Toggle: `MATRL_REP_MEMORY` = 1 (on) vs 0 (off). **Flag already exists.**
Hypothesis: OFF reproduces the round-1 cross-group collapse (few unique per
800 despite many stable); ON recovers uniqueness.
Read: st_uncond stable→unique→SUN. Round-1 ref point: 530 stable / 18 unique
(no memory); MT round-2 with memory: 383 / 117.
Arms: 2 (+optional 2nd seed = 4).

### A2. Constraint gate mode
Toggle: {literal-soft 0.3, literal-hard 0.0, exact-hard 0.0}.
Hypothesis: literal readings leave the "keep prompted elements, add extras"
exploit open (constraint_exact collapses to ~0.27–0.30, as MT round 2);
exact-hard closes it (constraint_exact → ~1.0) at some S.U.N. cost.
Read: constraint_sat (literal) vs constraint_exact, + conditional-track SUN.
NEEDS CODE: make the gate mode + factor env-tunable (currently hardcoded
`cs["exact"]` and `CONSTRAINT_VIOLATION_FACTOR = 0.0`) — small change:
`MATRL_CONSTRAINT_MODE` ∈ {literal,exact}, `MATRL_CONSTRAINT_FACTOR` float.
Arms: 3.

## Tier 2 — design assertions (SHOULD run)

### A3. Multiplicative-conjunction vs additive reward
Toggle: gated-multiplicative (current) vs additive weighted sum of
stability+novelty+uniqueness with a matched-scale SUN term.
Hypothesis: additive lets the policy bank stability while ignoring novelty →
lower SUN at equal stable-count.
NEEDS CODE: an additive reward variant in the rubric (real change, not a
flag). Read: SUN vs raw stable-count across arms.
Arms: 2.

### A4. In-group duplicate factor sweep
Toggle: `HONEST_UNIQ_DUP_FACTOR` ∈ {1.0 (off), 0.2, 0.05}.
Hypothesis: in-group gate ALONE (even at 0.05) is insufficient without A1's
cross-group memory — motivates A1. Best shown with `MATRL_REP_MEMORY=0` so
the in-group gate is the only uniqueness pressure.
NEEDS CODE: env-tunable factor (currently hardcoded). Arms: 3.

## Tier 3 — robustness (NICE to have)

### A5. Buffer-size sensitivity
Toggle: `MATRL_REP_MEMORY_SIZE` ∈ {1024, 4096, 16384}. **Flag exists.**
Hypothesis: effect is robust to the window (~2/8/32-step memory at 512
rollouts/step), not tuned to a magic 4096. Arms: 3.

### A6. Composition-novelty factor
Toggle: `MATRL_COMPOSITION_NOVELTY` = 1 vs 0. **Flag exists.**
The one n=1-motivated piece (the DFT-caught VPt polymorph). Arms: 2.

## Cost & sequencing

Per arm ≈ 3–4 h (150 steps) + ~1 h eval/scoring. Tiers:
- **Tier 1 minimum** (A1 2-arm + A2 3-arm = 5 runs) ≈ 1 day GPU-exclusive.
- +2nd seed on A1, +Tier 2 → ~2 days.
- Full matrix (A1–A6, single seed) ≈ 20 arms ≈ 3–4 days.

Recommended: fold Tier 1 into the round-3 retrain batch (task #20) — the
matched ST/MT retrain already touches the reward, so run A1/A2 as designed
arms of that batch rather than separate work. Defer Tier 2–3 to post-headline.

## Code prep needed before launch (do once DFT verdict says "proceed")

1. `MATRL_CONSTRAINT_MODE` {literal,exact} + `MATRL_CONSTRAINT_FACTOR` float
   (A2, A4-adjacent) — small edit in `_constraint_factor`.
2. `MATRL_UNIQ_DUP_FACTOR` env override for `HONEST_UNIQ_DUP_FACTOR` (A4).
3. Additive-reward variant behind `MATRL_REWARD_MODE=additive` (A3) — larger.
Flags already live: MATRL_REP_MEMORY, MATRL_REP_MEMORY_SIZE,
MATRL_COMPOSITION_NOVELTY.

## Reporting

One table per ablation: arm | stable | unique | novel | SUN (MACE) |
unique/stable | constraint_exact. Bold the toggled knob. Each ablation gets
a one-line causal claim ("rep-memory ON lifts unique/stable from X to Y at
matched stable-count"). Aggregate into report-results/ablations/.
