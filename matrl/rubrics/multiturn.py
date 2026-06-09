"""Submission bridge + efficiency bonus (shared by single- and multi-turn).

Spec §7.1. ``submission_reward`` MUST be registered first in the rubric — it
populates ``state["structure"]`` / ``state["valid"]`` / ``state["chgnet"]``
that the inherited Task 0 rewards (`validity_reward`, `stability_reward`,
etc.) consume.

Both rewards are env-agnostic so the single- and multi-turn rubrics stay on
one scale:

- Multi-turn (``state`` has ``candidates`` from ``setup_state``): submission
  means an explicit ``submit`` tool call; efficiency scales with unused
  ``evaluate_structure`` budget.
- Single-turn: submission means emitting a parseable structure (the act of
  answering *is* the submit); efficiency pays the full bonus — a viable
  one-shot answer used zero evaluations, which is maximal efficiency by
  definition. The multi-turn agent must earn back the cost of its CHGNet
  calls with better stability.
"""

from __future__ import annotations

from typing import Any

from matrl.wyckoff.parse import wyckoff_to_structure

# Submitted e_above_hull (eV/atom) at or below which the efficiency bonus
# can fire — prevents rewarding "fast failure".
EFFICIENCY_E_HULL_GATE = 0.1


async def submission_reward(
    state: dict[str, Any], parser: Any = None, completion: Any = None, **kwargs
) -> float:
    """Bridge the rollout's final candidate into the shape Task 0 rewards expect.

    Multi-turn returns:
        +1.0 if a valid candidate was explicitly submitted.
         0.0 if no submit but a best-evaluated fallback exists (the candidate
              is promoted into ``state["structure"]`` so the rest of the
              rubric can score it).
        -0.5 if no valid candidate exists at all (rollout produced no usable
              output).

    Single-turn returns +1.0 if the completion contains a parseable structure
    (charge balance / space group are judged by ``validity_reward``, mirroring
    the multi-turn split where ``submit`` guards parseability but validity is
    scored separately), else -0.5. ``state["structure"]`` is left for
    ``validity_reward`` to populate after its full checks.
    """
    if state.get("candidates") is not None:
        sub_id = state.get("submission")
        sub_struct = state.get("submission_structure")
        evaluations: dict[str, Any] = state.get("evaluations") or {}

        if sub_struct is not None:
            state["structure"] = sub_struct
            state["valid"] = True
            state["submitted"] = True
            # Propagate the in-rollout CHGNet result when present, so the
            # rubric's `stability_reward` doesn't double-score the same
            # structure.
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

    # Single-turn: submitting == emitting a parseable structure block.
    if parser is None or completion is None:
        return -0.5
    wyckoff = parser.parse_answer(completion)
    if not wyckoff:
        return -0.5
    try:
        wyckoff_to_structure(str(wyckoff).strip())
    except Exception:
        return -0.5
    state["submitted"] = True
    return 1.0


async def efficiency_reward(state: dict[str, Any], **kwargs) -> float:
    """Bonus for using fewer evaluations — only when submission also scored well.

    Gating prevents rewarding "fast failure": only fires when a submission
    exists AND its CHGNet result is in the viable band
    (``e_above_hull <= 0.1``).

    Returns ``(budget - used) / budget`` in [0, 1], or 0.0 if gated out.
    Single-turn rollouts have no evaluation budget; a viable submission there
    used zero evaluations and gets the full bonus.
    """
    if state.get("submission") is None and not state.get("submitted"):
        return 0.0
    chgnet = state.get("chgnet")
    if not chgnet:
        return 0.0
    e_hull = chgnet.get("e_above_hull")
    try:
        e_hull_f = float(e_hull)
    except (TypeError, ValueError):
        return 0.0
    if e_hull_f != e_hull_f or e_hull_f > EFFICIENCY_E_HULL_GATE:  # NaN or unviable
        return 0.0

    used = int(state.get("evaluations_used", 0))
    budget = int(state.get("evaluation_budget", 0))
    if budget <= 0:
        return 1.0 if used == 0 else 0.0
    return max(0.0, (budget - used) / budget)
