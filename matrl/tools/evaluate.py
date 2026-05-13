"""`evaluate_structure` tool: CHGNet scoring + ref-DB similarity in one call.

Spec §6.2. Counts against the per-rollout evaluation budget. MACE is
intentionally not exposed as a tool — see spec §6.2 rationale.
"""

from __future__ import annotations

from typing import Any, Callable


def make_evaluate_tool(*, chgnet: Any, ref_db: Any, budget: int) -> Callable:
    """Build the ``evaluate_structure`` tool.

    Args:
        chgnet: A ``CHGNetEvaluator``-shaped object with ``async score(structure)``.
        ref_db: A ``ReferenceDB``-shaped object with ``async max_similarity(structure)``.
        budget: Default per-rollout evaluation budget (used only when the
            rollout state didn't seed one — the env's ``setup_state`` should
            always seed it).
    """

    async def evaluate_structure(candidate_id: str, state: dict[str, Any]) -> dict:
        """Score a previously proposed candidate with CHGNet + novelty.

        EXPENSIVE — each successful call consumes one unit of the per-rollout
        evaluation budget. Returns ``{"error": ...}`` (and does not consume
        budget) for unknown / invalid candidates and when the budget is
        exhausted.

        Args:
            candidate_id: Identifier returned by a prior ``propose_structure``.

        Returns:
            ``{"candidate_id", "formation_energy", "e_above_hull",
              "max_similarity_to_known", "nearest_known", "evaluations_remaining"}``
            on success; ``{"error", "evaluations_remaining"}`` on failure.
        """
        used = int(state.get("evaluations_used", 0))
        total_budget = int(state.get("evaluation_budget", budget))
        remaining = total_budget - used
        if remaining <= 0:
            return {"error": "evaluation budget exhausted", "evaluations_remaining": 0}

        candidates: dict[str, Any] = state.setdefault("candidates", {})
        cand = candidates.get(candidate_id)
        if cand is None:
            return {
                "error": f"unknown candidate_id {candidate_id!r}",
                "evaluations_remaining": remaining,
            }
        if not cand.get("valid") or cand.get("structure") is None:
            reason = cand.get("reason") or "invalid candidate"
            return {
                "error": f"candidate {candidate_id} is invalid: {reason}",
                "evaluations_remaining": remaining,
            }

        try:
            chgnet_res = await chgnet.score(cand["structure"])
        except Exception as e:
            return {
                "error": f"chgnet score failed: {e}",
                "evaluations_remaining": remaining,
            }

        try:
            sim, nearest = await ref_db.max_similarity(cand["structure"])
        except Exception as e:
            # Novelty lookup is best-effort; don't block the evaluation on it.
            sim, nearest = 0.0, None
            chgnet_res = {**chgnet_res, "similarity_error": str(e)}

        state["evaluations_used"] = used + 1
        evaluations: dict[str, Any] = state.setdefault("evaluations", {})
        record = {
            **chgnet_res,
            "max_similarity_to_known": float(sim),
            "nearest_known": nearest,
        }
        evaluations[candidate_id] = record

        # Track best-so-far (lowest e_above_hull) for the no-submit fallback.
        best_id = state.get("best_evaluated")
        e_hull = record.get("e_above_hull", float("nan"))
        if e_hull == e_hull:  # not NaN
            if best_id is None:
                state["best_evaluated"] = candidate_id
            else:
                best_e = evaluations.get(best_id, {}).get("e_above_hull", float("nan"))
                if not (best_e == best_e) or e_hull < best_e:
                    state["best_evaluated"] = candidate_id

        return {
            "candidate_id": candidate_id,
            "formation_energy": record.get("formation_energy"),
            "e_above_hull": record.get("e_above_hull"),
            "max_similarity_to_known": float(sim),
            "nearest_known": nearest,
            "evaluations_remaining": total_budget - state["evaluations_used"],
        }

    return evaluate_structure
