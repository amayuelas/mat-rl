# MatRL evaluation & conditioning plan (July 2026)

Status: agreed plan, not yet implemented. Grew out of reading Park & Walsh
(arXiv:2511.07158, `papers/2511.07158.pdf`) and the PLaID++-motivated
conditional/unconditional discussion.

## 1. Context: Park & Walsh (2511.07158) and how we relate

They RL-finetune **Chemeleon2** (latent diffusion: VAE with 8-dim latent +
12-layer Diffusion Transformer) with **GRPO over denoising steps**, rewards =
weighted sum of creativity (AMD-smoothed unique∧novel), stability
(−clip(E_hull,0,1) from MACE-MPA-0, unrelaxed), and diversity (leave-one-out
marginal-utility MMD vs reference embeddings; compositional + structural).
Setup: G=64 rollouts/condition, 5 conditions/update (320 structures), clip
ε=1e-3, KL-to-reference β=1.0, entropy 1e-4, AdamW lr=1e-4. Task: de novo
generation conditioned only on atom count. Results (mSUN on 10k as-generated
samples, MLFF-judged): MP-20-trained 7.6%→26.0% (MatterGen 24.5%);
Alex-MP-20-trained 15.9%→61.3% (MatterGen 41.0%).

**Key differences from us**
- Policy class: latent diffusion (needs VAE to make log-probs tractable) vs
  our LLM emitting Wyckoff text (token log-probs exact — simpler action space).
- Task: unconditional DNG vs our composition-conditioned prompts (CSP-flavored
  with discovery objective).
- **Judge circularity**: they use MACE for the training reward AND the eval
  metric, unrelaxed, with only a one-time pre-RL MLFF-vs-DFT validation.
  Nothing audits whether the policy exploits MACE's errors. Our honest-reward
  + DFT-certification work exists precisely to break that loop — this is our
  differentiator and positioning against them.
- Mode collapse: they hit the same hack we saw (one composition, tiny geometric
  perturbations counting as unique+novel); their fix is the MMD diversity
  reward, ours is harsh duplicate gates + composition-novelty factor + SUN
  conjunction bonus. Even so their uniqueness fell 99.4%→88.7% at 10k samples.
- Reward shape: theirs additive; ours rewards the S.U.N. conjunction directly
  (better aligned with the metric).
- They score unrelaxed structures; we relax with CHGNet before scoring.

**Adopt from them**
1. Per-sample **marginal-utility MMD diversity reward** (leave-one-out kernel
   MMD vs reference embedding distribution, at least compositional) — dense
   coverage pressure our duplicate gate can't provide. Candidate rubric term.
2. **Continuous creativity via AMD** (`average-minimum-distance` pkg, k=100,
   Chebyshev, same-reduced-formula comparison set) to smooth our near-binary
   novelty gate.
3. GRPO stability recipe for reference: tiny clip + strong KL anchor to the
   pre-RL policy preserves validity (magnitudes are diffusion-specific).
4. Reporting: mSUN headline, novelty-vs-metastability **Pareto plot**
   (their Fig. 4c), FMD⁻¹ coverage metric, 10k-sample uniqueness check.
5. Cautionary: their "discoveries" are mostly known prototypes with element
   substitutions (compositional novelty on familiar motifs, likely disordered
   in reality). Motivates our structural-novelty split (§3).

**Do NOT adopt**: MLFF-only headline numbers (self-grading); unrelaxed-only
evaluation. Compare ONLY against their MP-20-trained rows (we train on MP-20;
quoting their Alex-MP-20 numbers would be a training-data confound).

## 2. Judge hierarchy (structural, never mixed)

- **Tier 1 — CHGNet**: training reward only. Never in headline eval
  (optimization target = contaminated by construction).
- **Tier 2 — MACE, held-out judge**: model-vs-model comparisons (RL vs SFT vs
  base vs GPT-5.4) at n=800–10k. Equally unfair to all arms. Label every
  table "MLIP-judged".
- **Tier 3 — DFT certification** (self-consistent QE via
  `scripts/dft_calibrate.py`): the only tier allowed to support the word
  "discovery". Turns MLIP-judged SUN into **certified precision**.

Headline result is the pair: mSUN (held-out MLIP, large n) × DFT-certified
precision (small n). Park & Walsh report only the first.

**DFT sizing**: ~50 certified structures ⇒ Wilson 95% CI ≈ ±13 pts on
precision — enough to distinguish "mostly real" (>70%) from "mostly hacked"
(<40%). Stratify across discovery taxonomy (new composition / new prototype /
near-hull vs comfortably stable), NOT top-k by reward (top-k oversamples
judge-error exploits). Re-run `scripts/validate_eval_method.py` whenever DFT
settings change — certify the ruler before the discoveries.

## 3. Metrics

Unconditional panel (matches the field): mSUN, uniqueness, novelty, SMACT
validity, metastability (E_hull < 0.1 eV/atom), coverage (FMD⁻¹ or MMD on
compositional embeddings). Raw and relaxed as separate columns.

Additions beyond the field:
- **Novelty split**: compositional novelty (formula absent from ref DB) vs
  **structural novelty** (no match under species-blind/anonymous
  StructureMatcher — a genuinely new prototype, not a decorated rocksalt).
  Report "novel X%, of which new-prototype Y%".
- **Constraint satisfaction** (conditional modes): fraction of outputs actually
  using the prompted elements/formula. The conditional analogue of reward
  hacking — S.U.N. pressure incentivizes drifting to easy chemistries.
- **Ground-truth match rate** (MP-20 val; WBM relaxed structure as OOD target).
- **Conditional S.U.N.**: among constraint-satisfying outputs; uniqueness
  within same-prompt groups (`_group_keys`).
- Novelty reference caveat: field defines novelty vs *training set* (MP-20);
  ours is vs *all of MP* (strictly harder). Footnote it, or add a second
  vs-MP-20-train column when comparing externally.

Multi-turn agent diagnostics (from existing rollout logs):
- **Per-turn ΔE_hull** — does the structure improve across revisions, or does
  turn 1 already contain the answer?
- **MT vs ST paired comparison on identical prompts** — the delta is the value
  of the agent loop. If MT ≈ ST the multi-turn machinery is decoration.

## 4. Datasets

| Role | Source | Notes |
|---|---|---|
| Train prompts | MP-20 (`nimashoghi/mp20`, CDVAE splits 27136/9047/9046) | sole RL training source |
| ID eval | MP-20 val split | ground-truth match meaningful |
| OOD eval | WBM initial structures (≤20 atoms, `MATRL_WBM_N=1000`) | report **two settings**: all rounds AND rounds 4–5 only (`MATRL_WBM_STEPS`) — difficulty dial |
| Hull + novelty ref | Materials Project DB (MP_API_KEY) | |

**MP-20 provenance**: no official HF release exists — MP-20 is defined by the
CDVAE paper (Xie et al.), canonical distribution = CSVs in the CDVAE repo.
`nimashoghi/mp20` is a mirror with matching split sizes (adopted in commit
`a2dc396` after `Materials-Project/MP-20` vanished from the Hub; overridable
via `MATRL_MP20_DATASET`). **VERIFIED 2026-07-10** via
`scripts/verify_mp20_mirror.py`: exact material-ID set match on all three
splits (27136/9047/9046, zero missing/extra) and identical CIF text on
spot-checks against the canonical CDVAE repo CSVs (cached under
`data/mp20_canonical/`). The mirror is a faithful copy; cite CDVAE as the
source and the script as provenance.

## 5. Conditioning: three prompt modes, one joint model

Prompts are always derived from real structures (composition of an actual
MP-20/WBM entry; mode assigned per-row by seeded coin flip; the entry's
Wyckoff text is the reference answer). Every prompt is realizable by
construction — inherits MP's chemistry biases; we never ask about unsolved
systems (synthetic element-set prompts = deliberate future experiment that
changes reward semantics).

| Mode | Template | Train share | Tests |
|---|---|---|---|
| element_set | "…containing the elements: {…}. Max 20 atoms." (stoichiometry free) | 60% | inverse design under soft constraint (main contribution) |
| formula | "…with the formula {…}." (stoichiometry pinned) | 20% | strict CSP competence |
| unconditional | "Propose a thermodynamically stable, novel inorganic crystal structure. Maximum 20 atoms per primitive cell." (NEW) | 20% | free discovery; feeds mSUN / PLaID++ / Park&Walsh comparison |

No atom-count conditioning for the unconditional mode (that's a diffusion-model
artifact; the LLM choosing its own cell is part of what we measure). An
natoms-conditioned template is a one-line eval-time variant if a reviewer wants
their exact DNG protocol.

**Training strategy: joint, not staged** (PLaID++ discussion):
- Matches PLaID++'s own single-run procedure (clean comparison).
- Staging that ends on conditional risks forgetting the unconditional
  capability — the number we most need for baseline comparison.
- GRPO groups are per-prompt, so heterogeneity is handled by within-group
  advantage normalization.
- No difficulty gradient to climb ⇒ curriculum buys nothing.
- Reconsider only on evidence: short unconditional warm-up if joint visibly
  underperforms one mode; separate models only if genuine interference.

**60/20/20 is a prior, not a tuned value.** Rationale: unconditional is
adjacent to element_set (empty constraint) so element_set donates the share;
unconditional is the baseline foil, not the product; unconditional groups are
64 identical prompts = the collapse-prone GRPO regime (per Park & Walsh), so
keep it a minority. Make it principled empirically: log rewards broken out by
`target_type` (already in `info`) in the first joint run; rebalance if one
mode lags or the uniqueness gate fires disproportionately.

Historical note: 80/20 element_set/formula was a Task-0 spec judgment call
(element_set = thesis mode with creative room; formula = 20% to preserve CSP
skill and enable match-rate evals).

## 6. Test matrix (one joint checkpoint *per agent*)

ST and MT are separate SFT + RL lineages (see §7.2), so "single checkpoint"
holds within each: all ST tracks from one ST checkpoint, all MT tracks from
one MT checkpoint. The MT-vs-ST paired comparison (§3) is therefore a
cross-lineage comparison on identical prompts, not two heads of one model.

| Track | Prompts | n | Metrics |
|---|---|---|---|
| ID conditional | MP-20 val, element_set + formula | 800 | constraint satisfaction, GT match, conditional S.U.N. (raw + relaxed) |
| OOD conditional | WBM, same modes; all-rounds AND rounds 4–5 | 800 | same, WBM relaxed structure as match target |
| Unconditional | repeated bare prompt (temperature sampling = only diversity source) | 800 routine; **5–10k at milestones** (uniqueness-at-scale check) | field panel + novelty split vs their MP-20-trained baselines |
| DFT certification | ~50 stratified Tier-2 winners pooled across tracks | ~50 | certified discovery precision |

## 7. Implementation deltas (everything else already exists)

1. `mode="unconditional"` branch in `make_row` + template + 60/20/20 mixing
   (replaces `formula_frac` with a mode-weights argument); unconditional rows
   have no reference answer.
2. Unconditional prompts folded into the SFT corpora. **SFT is separate for
   single-turn and multi-turn** (decided 2026-07-10): the ST corpus teaches the
   XML `<reasoning>/<structure>` format, the MT corpus teaches tool-call ReAct
   traces — different output distributions, one cold-start each. The
   joint-training decision (mixed prompt modes, no staging) applies *within*
   each corpus: both get their unconditional slice.
   **Distillation source: Gemini** (decided 2026-07-10, from-scratch restart —
   old GPT-5.4 traces deleted with the wipe). `distill_sft_traces.py`
   auto-routes `gemini-*` model ids through Google's OpenAI-compatible
   endpoint (`GEMINI_API_KEY`).
3. Constraint-satisfaction + anonymous-matcher structural-novelty columns in
   `scripts/sun_from_eval.py` / `scripts/aggregate_sun_metrics.py`.
4. Per-`target_type` reward logging in the RL run (breakout of existing state).
5. One milestone eval at n≈5–10k unconditional.
6. MP-20 mirror checksum vs CDVAE CSVs (§4 TODO).
7. Candidate (not committed): MMD marginal-utility diversity rubric term;
   AMD-smoothed novelty. A/B against honest reward before adopting.
