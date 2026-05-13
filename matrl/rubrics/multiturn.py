"""Task 1 rubric additions: submission bridge + efficiency bonus.

Spec §7.1. ``submission_reward`` MUST be registered first in the rubric — it
populates ``state["structure"]`` / ``state["valid"]`` / ``state["chgnet"]``
that the inherited Task 0 rewards (`validity_reward`, `stability_reward`,
etc.) consume.
"""

from __future__ import annotations

from typing import Any


async def submission_reward(state: dict[str, Any], **kwargs) -> float:
    """Bridge multi-turn tool state into the shape Task 0 rewards expect.

    Returns:
        +1.0 if a valid candidate was explicitly submitted.
         0.0 if no submit but a best-evaluated fallback exists (the candidate
              is promoted into ``state["structure"]`` so the rest of the
              rubric can score it).
        -0.5 if no valid candidate exists at all (rollout produced no usable
              output).
    """
    sub_id = state.get("submission")
    sub_struct = state.get("submission_structure")
    evaluations: dict[str, Any] = state.get("evaluations") or {}

    if sub_struct is not None:
        state["structure"] = sub_struct
        state["valid"] = True
        # Propagate the in-rollout CHGNet result when present, so the rubric's
        # `stability_reward` doesn't double-score the same structure.
        if sub_id is not None and sub_id in evaluations:
            state["chgnet"] = evaluations[sub_id]
        return 1.0

    # No explicit submit: fall back to the best-so-far evaluated candidate.
    best_id = state.get("best_evaluated")
    candidates: dict[str, Any] = state.get("candidates") or {}
    if best_id is not None and best_id in candidates:
        cand = candidates[best_id]
        struct = cand.get("structure")
        if struct is not None:
            state["structure"] = struct
            state["valid"] = True
            if best_id in evaluations:
                state["chgnet"] = evaluations[best_id]
            return 0.0  # neutral: no submission bonus, but still scored

    return -0.5  # no usable output


async def efficiency_reward(state: dict[str, Any], **kwargs) -> float:
    """Bonus for using fewer evaluations — only when submission also scored well.

    Gating prevents rewarding "fast failure": only fires when an explicit
    submission exists AND its CHGNet result is in the viable band
    (``e_above_hull <= 0.1``).

    Returns ``(budget - used) / budget`` in [0, 1], or 0.0 if gated out.
    """
    if state.get("submission") is None:
        return 0.0
    chgnet = state.get("chgnet")
    if not chgnet:
        return 0.0
    e_hull = chgnet.get("e_above_hull")
    try:
        e_hull_f = float(e_hull)
    except (TypeError, ValueError):
        return 0.0
    if e_hull_f != e_hull_f or e_hull_f > 0.1:  # NaN or unviable
        return 0.0

    used = int(state.get("evaluations_used", 0))
    budget = int(state.get("evaluation_budget", 0))
    if budget <= 0:
        return 0.0
    return max(0.0, (budget - used) / budget)
