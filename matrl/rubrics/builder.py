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
from matrl.rubrics.multiturn import efficiency_reward, submission_reward
from matrl.rubrics.properties import bulk_modulus_reward, hhi_reward
from matrl.rubrics.stability import (
    mace_consistency,
    novelty_reward,
    stability_reward,
    stability_reward_relaxed_ensemble,
    stability_reward_sun_gated,
)
from matrl.rubrics.validity import validity_reward

# Phase 1 weights: stability-first; bulk/HHI computed but weight 0.
PHASE1_WEIGHTS = {
    "validity": 1.0,
    "stability": 4.0,
    "bulk_modulus": 0.0,
    "hhi": 0.0,
    "novelty": 0.5,
    "mace": 1.0,
    "group_diversity": 0.5,
    "submission": 0.5,
    "efficiency": 0.3,
}


def build_phase1_rubric(
    *,
    chgnet: Any,
    mace: Any,
    ref_db: Any,
    parser: Any,
    weight_overrides: dict[str, float] | None = None,
    sun_gated_stability: bool = False,
    relaxed_ensemble_stability: bool = False,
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
    # relaxed_ensemble (A/B treatment) supersedes it: relaxed + MACE-gated +
    # the same uniqueness gate.
    if relaxed_ensemble_stability:
        stability_fn = stability_reward_relaxed_ensemble
    elif sun_gated_stability:
        stability_fn = stability_reward_sun_gated
    else:
        stability_fn = stability_reward
    funcs = [
        submission_reward,
        validity_reward,
        novelty_reward,
        stability_fn,
        bulk_modulus_reward,
        hhi_reward,
        mace_consistency,
        group_diversity_reward,
        efficiency_reward,
    ]
    weights = [
        w["submission"],
        w["validity"],
        w["novelty"],
        w["stability"],
        w["bulk_modulus"],
        w["hhi"],
        w["mace"],
        w["group_diversity"],
        w["efficiency"],
    ]

    rubric = vf.Rubric(funcs=funcs, weights=weights, parser=parser)
    rubric.add_class_object("chgnet", chgnet)
    rubric.add_class_object("mace", mace)
    rubric.add_class_object("ref_db", ref_db)
    rubric.add_metric(parser.get_format_reward_func())
    return rubric
