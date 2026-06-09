"""`evaluate_structure` tool: CHGNet scoring + ref-DB similarity + properties."""

from __future__ import annotations

from typing import Any, Callable

from matrl.evaluators.properties import structure_properties


def make_evaluate_tool(
    *,
    chgnet: Any,
    ref_db: Any,
    budget: int,
    mace: Any | None = None,
) -> Callable:
    """Build the ``evaluate_structure`` tool."""

    async def evaluate_structure(candidate_id: str, state: dict[str, Any]) -> dict:
        """Score a previously proposed candidate with CHGNet + property readout.

        EXPENSIVE — each successful call consumes one unit of the per-rollout
        evaluation budget.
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

        struct = cand["structure"]
        try:
            chgnet_res = await chgnet.score(struct)
        except Exception as e:
            return {
                "error": f"chgnet score failed: {e}",
                "evaluations_remaining": remaining,
            }

        try:
            sim, nearest = await ref_db.max_similarity(struct)
        except Exception as e:
            sim, nearest = 0.0, None
            chgnet_res = {**chgnet_res, "similarity_error": str(e)}

        props = await structure_properties(struct, mace=mace)
        hhi = props.get("hhi")
        bulk = props.get("bulk_modulus_gpa")

        state["evaluations_used"] = used + 1
        evaluations: dict[str, Any] = state.setdefault("evaluations", {})
        record = {
            **chgnet_res,
            "max_similarity_to_known": float(sim),
            "nearest_known": nearest,
            "hhi": hhi,
            "bulk_modulus_gpa": bulk,
        }
        evaluations[candidate_id] = record

        best_id = state.get("best_evaluated")
        e_hull = record.get("e_above_hull", float("nan"))
        if e_hull == e_hull:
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
            "hhi": hhi,
            "bulk_modulus_gpa": bulk,
            "evaluations_remaining": total_budget - state["evaluations_used"],
        }

    return evaluate_structure
