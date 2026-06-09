"""`check_novelty` tool: cheap StructureMatcher screen against known materials.

v2 tool-surface addition (post rubric v4): the novelty gate makes similarity
to known MP entries the make-or-break condition for the stability payout, so
the agent needs to observe it WITHOUT spending the CHGNet evaluation budget.
The same `ref_db.max_similarity` readout was previously only reachable
through `evaluate_structure`.
"""

from __future__ import annotations

from typing import Any, Callable

# Mirrors the StructureMatcher binary regime (see matrl/rubrics/stability.py):
# a fit to a known entry yields similarity 0.9 -> novelty 0.1, which the
# rubric's novelty gate closes on.
SIMILARITY_KNOWN_MATCH = 0.9


def make_check_novelty_tool(*, ref_db: Any) -> Callable:
    async def check_novelty(candidate_id: str, state: dict[str, Any]) -> dict:
        """Check how similar a candidate is to known Materials Project entries.

        Cheap — does NOT consume the evaluation budget. A candidate that
        matches a known entry earns almost no stability reward, so screen
        here before spending evaluations.

        Args:
            candidate_id: Identifier returned by a prior ``propose_structure``.

        Returns:
            ``{"candidate_id", "max_similarity_to_known", "nearest_known",
              "novel": bool}`` where ``novel`` is False when the structure
            matches a known entry.
        """
        candidates: dict[str, Any] = state.setdefault("candidates", {})
        cand = candidates.get(candidate_id)
        if cand is None:
            return {"error": f"unknown candidate_id {candidate_id!r}"}
        if not cand.get("valid") or cand.get("structure") is None:
            reason = cand.get("reason") or "invalid candidate"
            return {"error": f"candidate {candidate_id} is invalid: {reason}"}

        try:
            sim, nearest = await ref_db.max_similarity(cand["structure"])
        except Exception as e:
            return {"error": f"novelty check failed: {e}"}

        sim_f = float(sim)
        cand["max_similarity_to_known"] = sim_f
        cand["nearest_known"] = nearest
        return {
            "candidate_id": candidate_id,
            "max_similarity_to_known": sim_f,
            "nearest_known": nearest,
            "novel": sim_f < SIMILARITY_KNOWN_MATCH,
        }

    return check_novelty
