# Property-conditioned training/eval protocol (pre-registered)

**Status: FROZEN 2026-08-19 for round 6. SUPERSEDED 2026-08-25 for round 7 —
the task definition itself changed; see "Round 7 amendment" below. Everything
under "Frozen decisions" describes the r6 protocol as run, and is kept
unedited so the r6 results stay interpretable against the protocol they were
produced under.**

Changes after a run starts are limited to bug fixes, each disclosed in the run
log. Anything in "Frozen decisions" may not be retuned against test results.

## Round 7 amendment (2026-08-25): adopt the PLaID++ task definitions

**What changed.** Rounds 5-6 graded a CONTINUOUS per-row target inside a tight
window (band gap ±0.2 eV, bulk modulus ±10%). Round 7 grades the classes
PLaID++ (arXiv 2509.07150) actually optimizes:

| property | r6 task | r7 task |
|---|---|---|
| band gap | `near {x} eV, ±0.2` (target = source row's MP gap) | one of three bins: ≥3 eV / 1–3 eV / 0.1–1 eV |
| bulk modulus | `near {k} GPa, ±10%` (target = enriched fit of source row) | threshold: `at least {k} GPa`, k ∈ {150, 200, 300} |

**Why.** Two reasons, in order of weight.

1. *r6 did not train.* Over 200 steps, band-gap lift went 4.31 (SFT) → 3.29
   (RL) and bulk lift stayed flat at 2.09, while tool calls per rollout rose
   59% / 22%. The window task gives a sparse, high-precision signal that GRPO
   did not convert into controllability.
2. *Comparability.* PLaID++'s published numbers are counts of S.U.N. crystals
   satisfying a class condition per 1,000 samples. Measuring a strictly harder
   task that nobody else reports means our results cannot be placed against
   theirs in either direction.

**What the change costs.** Targets no longer come from the source row, so
prompts are no longer achievable-by-construction and the machinery enforcing
that is retired: the band-gap agreement filter (`band_gap_min_ev`,
`band_gap_agreement_max_ev`, `scripts/enrich_band_gap_agreement.py`) and the
bulk enrichment table as a *prompt* dependency. The bins are populated enough
in MP-20 for this to be moot (train pool: 30% ≥3 eV, 50% [1,3), 20% <1). The
bulk table survives as the base-rate pool for `metrics/property_baseline.py`.

**Deliberate deviations from PLaID++, both disclosed up front:**

- *Bulk thresholds stop at 300 GPa in training; 325 is eval-only.* Only 0.8%
  of the MP-20 pool clears 325. PLaID++ optimizes with DPO, which ranks a
  (high-BM, low-BM) pair whether or not either clears the bar; a GRPO group of
  8 would contain no hit and produce an advantage of exactly zero. The reward
  additionally ramps linearly below each threshold for the same reason.
- *The low band-gap bin starts at 0.1 eV, not 0.* A bin containing zero is
  satisfied by nearly anything a stability-trained policy emits — a whole
  group scores 1.0 and the advantage vanishes. It is also down-weighted in the
  sampling mix (45/45/10 wide/moderate/low).

**Three protocol additions the switch forces:**

1. *The headline metric is novel-and-in-target, not raw hit rate.* Under a
   threshold task the cheapest hit is `retrieve_materials` → submit a known
   superhard material. `hit_rate_with_lift` reports `novel_hit_rate` and
   `novel_hits_per_1000` (the PLaID++-comparable count) alongside the raw rate.
2. *The bulk reward refuses off-equilibrium fits.* An elastic fit is only a
   modulus at a minimum of the potential; off a minimum it inflates. Reward-time
   relaxation stops at 20 steps / fmax 0.1, which does not guarantee one. A
   symmetric window punished inflation automatically; a one-sided threshold
   pays for it. `MLIPBulkModulusEvaluator` now scores the unstrained cell in
   the same batch and flags `off_equilibrium` when any strained copy comes out
   lower in energy; the reward scores 0 on those and the in-rollout tool warns.
3. *The dataset cache key carries a template version (`tv3`).* The property
   fractions are unchanged between r6 and r7 and `target_type` is the same
   string, so without it a v2 cache built from the windowed task would be a
   cache hit for a bin-task run and the reward would grade windowed rows
   against bin keys they do not carry.

**Not changed:** the mode mix (50/20/10/10/10), the reward weights (0.5 each),
the consistency rule below (prompt condition = in-rollout tool = grader, one
model per property), and the init checkpoint — so r7-vs-r6 isolates the task
definition.

**Watch items for the first run, not pre-tuned:** copying pressure (novelty
0.5 + `sun_marginal` 1.0 are the only counterweights), mode collapse toward
the narrow superhard chemistry (`group_diversity` held at r6's 1.5; PLaID++
needed temperature scaling as an entropy regularizer here), and an
out-of-distribution start (the checkpoint has only seen the "near X ±tol"
wording).

---

## Round 6 protocol (as run, frozen 2026-08-19)

## Motivation

Composition-conditioned generation (element_set / formula) is validated in
this repo; PLaID++ (github.com/andaero/PLaID) demonstrates property
conditioning via plain-language prompt conditions and property-enriched
training rows. This protocol adds two property modes — band gap and bulk
modulus — under one consistency rule:

> The number in the prompt, the tool the agent can call mid-rollout, and the
> grader that pays the reward are the same model per property.

- Band gap: the served fine-tuned MatterSim head (`weights/band_gap.pt`,
  `scripts/band_gap_server.py`) = in-rollout `predict_band_gap` = grader of
  `band_gap_target_reward`. Targets are MP PBE gaps; the head is fine-tuned
  on that scale.
- Bulk modulus: the reward engine's elastic fit
  (`matrl/evaluators/elastic.py`) = in-rollout `calculate_bulk_modulus` =
  grader of `bulk_modulus_target_reward` = the enrichment source
  (`scripts/enrich_bulk_modulus_targets.py`). Target rows record the backend;
  the grader warns on scale mismatch.

## Frozen decisions

### Training mix (per-row draw, MP-20 train split, seed 0)

| mode | fraction | anchor |
|---|---|---|
| element_set | 50% | remainder |
| formula | 20% | the historically validated share (all prior runs: 80/20 element_set/formula) |
| unconditional | 10% | equal auxiliary share |
| band_gap | 10% | equal auxiliary share |
| bulk_modulus | 10% | equal auxiliary share |

Allocation rule (stated once, applies to any future auxiliary mode):
**composition-conditioned prompts dominate (70%) to preserve the stability
objective and comparability with prior runs; every auxiliary mode receives an
equal 10% share.** The 10% floor is also the GRPO signal floor: at 512
rollouts/step it yields ~51 mode-rollouts/step, of which an expected 15–30
clear the validity+stability gate mid-training.

Alternatives considered and rejected before the first run (2026-08-19):
uniform scale-down of the documented 60/20/20 plan plus a 20% property
carve-out (48/16/16/10/10 — rejected to keep formula at its validated 20%);
conservative 60/20/10/5/5 (rejected: 5% sits below the GRPO signal floor);
property-forward 40/20/10/15/15 (rejected: cuts the stability workhorse
further than comparability with prior runs warrants).

Training `band_gap_min_ev = 0.0` (prompting for metals is legitimate
conditioning); eval tracks use 0.5 (below, with rationale).

### Reward weights

`rubric_weight_overrides = { band_gap_target = 0.5, bulk_modulus_target = 0.5 }`.
Rule: property-target rewards enter at the same tier as the other secondary
objectives (novelty 0.5, submission 0.5), an order of magnitude below
stability (4.0). Reward shape (frozen in code): 1.0 anywhere inside the
tolerance window, linear to 0 at 3× tolerance; gated on validity + finite
relaxed e_above_hull; computed on the relaxed structure.

### Target definitions

| property | target source | tolerance ("hit") | scale |
|---|---|---|---|
| band gap | source row's MP PBE `band_gap` | ±0.20 eV (= application track) | MP PBE / band-gap head |
| bulk modulus | reward-MLIP elastic fit on the source structure | ±max(5 GPa, 10% of target) | the reward engine (recorded per row) |

Targets always come from the prompt's own source structure, so every prompt
is achievable by construction (PLaID++'s enrichment argument). Enrichment
pools are deterministic: the first N usable rows in dataset order (test pool
N=500; train pool N=5000), enriched against the production reward engine
(equflashv2), backend recorded per row.

### Data splits (leakage rules)

- MP-20 canonical CDVAE splits (27136/9047/9046), dataset seed 0 — unchanged.
- Train targets from train rows only; test-track targets from test rows only;
  separate enrichment tables per split.
- WBM remains the composition-OOD test only. Property-OOD (WBM enriched with
  the same head/fit) is a declared extension, not part of the primary claims.

### Eval protocol

- Reported numbers: `n=100, r=8` per track, standard grid seeds — identical
  to the existing eval pipeline. Interim monitoring may use `r=4` and is
  never reported.
- Tracks: existing six (id/ood/uncond × st/mt) unchanged; property tracks
  `st_prop`/`mt_prop` (band_gap_frac=1.0, band_gap_min_ev=0.5) and
  `st_bulk`/`mt_bulk` (bulk_modulus_frac=1.0). The 0.5 eV eval floor exists
  because ~55% of MP-20 is metallic and "gap near 0.00" is a trivial target;
  the floored track measures nontrivial controllability.
- Judge fan-out (orb-mpa/eqv3/esen) stays confined to id/ood/uncond, as
  today. Property hit-rates are graded inline by the head/elastic fit; no
  judge passes are added.

### Metrics (property tracks)

1. **hit@tol** — fraction of valid submissions with |pred − target| ≤ tol.
2. **S.U.N.-hit@tol** — hits that are also stable+unique+novel (the headline
   number: a hit on a junk structure is not a materials win).
3. **median |error|** — scale-free controllability, reported alongside.
4. **lift over base rate** — hit@tol divided by the prompt-matched base rate
   (`matrl/metrics/property_baseline.py`): the fraction of the property's
   empirical MP-20 distribution that already falls inside each prompt's own
   window. Raw hit@tol is confounded — measured on the enriched pool
   (n=5005), an unconditioned proposal lands inside the window 10.9% of the
   time for a 100 GPa target and 0.3% for a 1 GPa one, so a policy that only
   ever emits mid-range materials scores double digits with no
   controllability. Every reported hit@tol is accompanied by its lift.

### Why bulk modulus takes no target floor (band gap does)

Measured 2026-08-19 on the equflashv2-enriched MP-20 train pool: soft targets
are rare (p1 = 15 GPa; 0.2% of targets below 5 GPa) AND the hardest (base rate
0.3–0.7% below 10 GPa, versus 10.9–13.7% at 100–150 GPa). A floor would
therefore discard the hardest ~2% of prompts and leave the real
non-uniformity — free mid-range targets — untouched; the lift metric above
addresses that instead. Band gap is the opposite case: its trivial region
(metals at ~0 eV, ~55% of MP-20) is the DENSE part of the distribution, so
`band_gap_min_ev = 0.5` on eval tracks removes free wins rather than hard
prompts. The asymmetry is a property of the two distributions, not a tuning
choice.

Baseline for every property claim: the pre-property checkpoint (same lineage)
evaluated on the same tracks — zero-shot controllability vs trained.

## Disclosed limitations (stated up front, not discovered by reviewers)

- Both properties are graded by surrogates (fine-tuned head; MLIP elastic
  fit), not DFT. DFT certification of a sample of property hits follows the
  existing certification runbook.
- Property tracks are in-distribution only (MP-20 test) in v1.
- The bulk-modulus scale is engine-specific; all v1 numbers are on the
  equflashv2 scale and say so.

## What would trigger a (disclosed) protocol revision

- Band-gap or bulk hit-rate reward column ~all-zero for >25% of training
  (signal floor misjudged) → raise that mode's fraction; document.
- Stability regression >2 points on id/ood vs the matched baseline → drop
  property fractions to 5% each; document.
