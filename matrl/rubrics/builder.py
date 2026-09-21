"""Shared rubric assembly for single-turn and multi-turn envs (May 26 phase 1).

Both envs score with the SAME components and weights so total rewards are
directly comparable. ``submission_reward`` / ``efficiency_reward`` are
env-agnostic (see :mod:`matrl.rubrics.multiturn`): in single-turn, submission
means emitting a parseable structure and a viable one-shot answer earns the
full efficiency bonus.
"""

from __future__ import annotations

from typing import Any

import verifiers as vf

from matrl.rubrics.diversity import group_diversity_reward
from matrl.rubrics.global_diversity import (
    composition_diversity_reward,
    global_diversity_reward,
)
from matrl.rubrics.multiturn import efficiency_reward, submission_reward
from matrl.rubrics.properties import (
    band_gap_target_reward,
    bulk_modulus_reward,
    bulk_modulus_target_reward,
    hhi_reward,
)
from matrl.rubrics.stability import (
    mace_consistency,
    novelty_reward,
    stability_reward,
    stability_reward_honest,
    sun_group_marginal_bonus,
    stability_reward_relaxed_ensemble,
    stability_reward_sun_gated,
    sun_conjunction_bonus,
)
from matrl.rubrics.validity import validity_reward

# Phase 1 weights: stability-first; bulk/HHI computed but weight 0.
PHASE1_WEIGHTS = {
    "validity": 1.0,
    "stability": 4.0,
    "bulk_modulus": 0.0,
    "hhi": 0.0,
    # Per-row band-gap-target closeness (make_row mode="band_gap"). Inert on
    # every other prompt mode; needs a band-gap evaluator (served head via
    # MATRL_BAND_GAP_URL, or the property_tools one). Enable via
    # rubric_weight_overrides once a run carries band_gap_frac > 0.
    "band_gap_target": 0.0,
    # Per-row bulk-modulus-target closeness (make_row mode="bulk_modulus").
    # Graded by the reward engine's own elastic fit — the same potential that
    # enriched the targets. Enable alongside bulk_modulus_frac > 0.
    "bulk_modulus_target": 0.0,
    "novelty": 0.5,
    "mace": 1.0,
    "group_diversity": 0.5,
    "submission": 0.5,
    # 0.3 → 0.0 (2026-07): on eval-rlmt-800 the bonus fired in 25/800
    # rollouts (mean 0.016) — dead weight whose only pressure ("evaluate
    # less") points against the measured value of evaluations. Kept
    # registered at weight 0 so the results column stays for monitoring.
    "efficiency": 0.0,
    "sun_bonus": 0.0,  # terminal S.U.N.-conjunction bonus (honest reward only)
    # Round-4 successor to sun_bonus: marginal credit, group sum == distinct-
    # S.U.N. count (the offline metric). See sun_group_marginal_bonus. Enable
    # with rubric_weight_overrides = { sun_marginal = 1.0, sun_bonus = 0 }.
    "sun_marginal": 0.0,
    # Round-10. group_diversity only sees a rollout's 16 siblings, and measured
    # on rl-mt-uncond-2500 (orb-mpa, E_hull<0.1) 11,199 of 11,233
    # matcher-duplicate pairs (99.7%) are ACROSS groups while 97% of rollouts
    # are already unique within their own. These two terms pay run-wide
    # marginal credit -- 1/(1+prior count) -- for a structure
    # (global_diversity) and for its anonymized formula
    # (composition_diversity, targeting the 698/736-stable ABC collapse).
    # Default 0.0 so every existing config and eval is bit-identical; enable
    # with rubric_weight_overrides. See matrl/rubrics/global_diversity.py.
    "global_diversity": 0.0,
    "composition_diversity": 0.0,
}


class MatRLRubric(vf.Rubric):
    """Rubric that never converts missing MLIP measurements into rewards.

    Verifiers deliberately catches reward-function exceptions and substitutes
    zero. That is appropriate for ordinary reward bugs, but an exhausted MLIP
    outage is missing data rather than evidence that a structure is unstable.
    Promote the structured failure after Verifiers finishes its bookkeeping so
    PRIME emits error-marker rollouts; its train sink excludes the whole GRPO
    group whenever any member has an error.
    """

    @staticmethod
    def _raise_mlip_infrastructure_failure(states: list[dict[str, Any]]) -> None:
        for state in states:
            result = state.get("chgnet") or {}
            if result.get("failure_kind") != "infrastructure":
                continue
            raise vf.InfraError(
                "MLIP infrastructure failure after request replay: "
                f"{result.get('error_code', 'unknown')}: "
                f"{result.get('error', '')}"
            )

    async def score_rollout(self, state):
        await super().score_rollout(state)
        self._raise_mlip_infrastructure_failure([state])

    async def score_group(self, states):
        await super().score_group(states)
        self._raise_mlip_infrastructure_failure(states)


def build_phase1_rubric(
    *,
    chgnet: Any,
    mace: Any,
    ref_db: Any,
    parser: Any,
    weight_overrides: dict[str, float] | None = None,
    sun_gated_stability: bool = False,
    relaxed_ensemble_stability: bool = False,
    honest_stability: bool = False,
    band_gap_evaluator: Any = None,
    bulk_modulus_evaluator: Any = None,
) -> vf.Rubric:
    """Assemble the May 26 phase-1 rubric (stability-first).

    Order constraints: ``submission_reward`` first (bridges the rollout's
    final candidate into ``state``); ``novelty_reward`` before
    ``stability_reward`` (the v4 novelty gate reads ``state["novelty"]``);
    ``stability_reward`` before ``mace_consistency`` / ``efficiency_reward``
    (both read ``state["chgnet"]``).
    """
    # Training-time shaping knob (e.g. boost group_diversity to fight GRPO
    # mode collapse). Evals must NOT pass overrides so rows stay comparable.
    w = dict(PHASE1_WEIGHTS)
    if weight_overrides:
        unknown = set(weight_overrides) - set(w)
        if unknown:
            raise ValueError(f"unknown rubric weights: {sorted(unknown)}")
        w.update(weight_overrides)
    # v6 training-only: group-aware stability that pays duplicates a fraction.
    # relaxed_ensemble (earlier A/B) supersedes it: relaxed + MACE-gated. honest
    # (2026) supersedes that: relaxed, NO MACE gate, + composition-novelty +
    # harsher uniqueness + a terminal S.U.N.-conjunction bonus (see stability.py).
    if honest_stability:
        stability_fn = stability_reward_honest
    elif relaxed_ensemble_stability:
        stability_fn = stability_reward_relaxed_ensemble
    elif sun_gated_stability:
        stability_fn = stability_reward_sun_gated
    else:
        stability_fn = stability_reward
    funcs = [submission_reward, validity_reward, novelty_reward, stability_fn]
    weights = [w["submission"], w["validity"], w["novelty"], w["stability"]]
    if honest_stability:
        # terminal conjunction bonus; runs right after stability + novelty.
        funcs.append(sun_conjunction_bonus)
        weights.append(w["sun_bonus"])
        if w["sun_marginal"] != 0.0:
            funcs.append(sun_group_marginal_bonus)
            weights.append(w["sun_marginal"])
    # Zero-weight property rewards are skipped entirely, not just weighted 0:
    # bulk_modulus_reward runs a MACE evaluation per rollout, which at 512
    # rollouts/step kept MACE resident on the reward GPU for nothing — and
    # contributed to the GPU-7 OOM that poisoned stability scoring (2026-07-13).
    if w["bulk_modulus"] != 0.0:
        funcs.append(bulk_modulus_reward)
        weights.append(w["bulk_modulus"])
    if w["hhi"] != 0.0:
        funcs.append(hhi_reward)
        weights.append(w["hhi"])
    if w["band_gap_target"] != 0.0:
        # Same skip-if-zero rationale as bulk_modulus above: a model forward
        # per rollout must not run for a permanently-zero column. The env
        # passes its property_tools evaluator when it has one; otherwise build
        # the served client here (MATRL_BAND_GAP_URL) so training envs with the
        # mace-torch e3nn pin never import MatterSim.
        if band_gap_evaluator is None:
            from matrl.evaluators.remote_band_gap import build_band_gap_evaluator

            band_gap_evaluator = build_band_gap_evaluator()
        funcs.append(band_gap_target_reward)
        weights.append(w["band_gap_target"])
    if w["bulk_modulus_target"] != 0.0:
        # Grader = the reward engine's elastic fit, built from the SAME
        # `chgnet` object the stability reward uses — target, tool and grade
        # share one potential by construction.
        if bulk_modulus_evaluator is None:
            from matrl.evaluators.elastic import MLIPBulkModulusEvaluator

            bulk_modulus_evaluator = MLIPBulkModulusEvaluator(chgnet)
        funcs.append(bulk_modulus_target_reward)
        weights.append(w["bulk_modulus_target"])
    if not honest_stability:
        # MACE consistency penalty — dropped in honest mode (DFT-shown unreliable
        # judge; also skips per-rollout MACE scoring for speed).
        funcs.append(mace_consistency)
        weights.append(w["mace"])
    # efficiency stays registered at weight 0 (measured within-group SD
    # contribution 0.0000, so it moves no advantage) because it is pure
    # arithmetic over state and the results column is used for monitoring.
    funcs += [group_diversity_reward, efficiency_reward]
    weights += [w["group_diversity"], w["efficiency"]]
    # Round-10 cross-group diversity. Registered only when weighted, like the
    # property rewards: each carries a SQLite round-trip per group, and a
    # zero-weight term would pay that for nothing. group_diversity above only
    # sees the 16 siblings, and 99.7% of duplicate pairs are across groups.
    if w["global_diversity"] != 0.0:
        funcs.append(global_diversity_reward)
        weights.append(w["global_diversity"])
    if w["composition_diversity"] != 0.0:
        funcs.append(composition_diversity_reward)
        weights.append(w["composition_diversity"])

    rubric = MatRLRubric(funcs=funcs, weights=weights, parser=parser)
    rubric.add_class_object("chgnet", chgnet)
    rubric.add_class_object("mace", mace)
    rubric.add_class_object("ref_db", ref_db)
    rubric.add_class_object("band_gap_evaluator", band_gap_evaluator)
    rubric.add_class_object("bulk_modulus_evaluator", bulk_modulus_evaluator)
    rubric.add_metric(parser.get_format_reward_func())
    return rubric
