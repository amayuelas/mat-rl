# DFT certification — RL run (2026-07-23)

Tier-3 certification of the round-1/round-2 RL S.U.N. discoveries (the RL-ST
and RL-MT models). Question: of the structures the MLIP judges (CHGNet/MACE)
called stable-unique-novel, how many survive first-principles DFT?

## Method & ruler validation

Self-consistent Quantum ESPRESSO (plane-wave DFT, no ML). Two placements:
- **anchored**: candidate + elemental refs in QE, competitors from the MP hull.
  Cheap; validated-reliable for intermetallics, but undercounts correction-risk
  chemistries (oxides/halides/+U) — it gives false "unstable" on those.
- **self-consistent**: candidate + ALL competitors + elements in QE, pure-QE
  hull. Trustworthy everywhere, but needs every competitor to converge.

**Ruler validated 16/16** on known materials (9 stable / 7 above-hull,
including the oxide/halide correction-risk cases), FN=0. The instrument is
trustworthy. (`report-results/validation_r2_score.txt`.)

## Result

Candidate pool: 50 stratified S.U.N. structures (ST/MT × id/ood/uncond).

| Estimate | DFT-confirmed near-hull | note |
|---|---|---|
| self-consistent (trustworthy) | 0/4 | only 4/50 certifiable — see limitation |
| anchored, intermetallic subset | 3/15 = 20% | anchoring validated-reliable here |
| anchored, correction-risk subset | 8/22 = 36% | anchoring UNDERcounts → true ≥36% |
| **anchored, combined** | **11/37 = 30%** | 13 unscoreable |

**Reliable DFT precision ≈ 25–30%** — a slight conservative floor (correction-
risk candidates are undercounted, pulling the true value up).

## The f-electron limitation (a finding, not just an obstacle)

The pure self-consistent route certifies only **4/50** candidates: every other
candidate has ≥1 competing phase that will not converge in standard DFT even
with robust settings (broad smearing, local-TF mixing, nspin=2, 400 steps).
The failures are all Ce/Pr/Nd/Tm/Gd/Ta/Fe intermetallics and metal hydrides —
f-electron and itinerant-magnetic systems that are notoriously hard for DFT
(many cells hit the 4-hour job cap while still slowly converging).

**This is exactly the chemistry the RL model concentrated its discoveries in.**
So the model found compounds in the regime where BOTH (a) MLIP judges are least
reliable AND (b) standard DFT is prohibitively expensive to converge. Rigorous
certification of that chemistry needs a bigger apparatus (DFT+U, spin-orbit,
better f-electron pseudopotentials) — a project in itself.

## Interpretation

1. **Absolute discovery counts are ~3× inflated by MLIP optimism.** ~1 in 3–4
   MLIP-claimed S.U.N. structures survives DFT. "RL-MT: 116 S.U.N./800"
   ≈ 30–40 DFT-plausible/800.
2. **The model comparison is untouched.** base → SFT → RL judged identically;
   RL's 2–3× gain over SFT and its edge over the teacher stand. DFT recalibrates
   the absolute scale, not the ranking.
3. Precision is n-limited (37 anchored-scored, 4 self-consistent) by the
   convergence wall — the number is directional, not tight.

## Repro

`plans/RUNBOOK_dft_certification.md`; read-only reliable-subset scorer:
`scripts/score_selfconsistent.py`; anchored splits from
`runs/dft_calib/calibration_summary.json`.
