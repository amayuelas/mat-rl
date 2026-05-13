"""`submit` tool: finalize the rollout with one of the registered candidates.

Spec §6.4. Cannot submit an unknown or invalid candidate (returns
``{"submitted": False, ...}``; the episode continues so the agent can fix it).
On a successful submit, ``state["submission"]`` is set; the env's
``@vf.stop submission_made`` predicate then terminates the rollout.
"""

from __future__ import annotations

from typing import Any, Callable


def make_submit_tool() -> Callable:
    async def submit(candidate_id: str, state: dict[str, Any]) -> dict:
        """Submit a previously proposed candidate as the final answer.

        Ends the episode on success. Submitting an invalid candidate fails and
        the episode continues — you must re-propose to fix it.

        Args:
            candidate_id: Identifier returned by a prior ``propose_structure``.

        Returns:
            ``{"submitted": bool, "candidate_id", "reason": str | None}``.
        """
        candidates: dict[str, Any] = state.setdefault("candidates", {})
        cand = candidates.get(candidate_id)
        if cand is None:
            return {
                "submitted": False,
                "candidate_id": candidate_id,
                "reason": f"unknown candidate_id {candidate_id!r}",
            }
        if not cand.get("valid") or cand.get("structure") is None:
            reason = cand.get("reason") or "invalid candidate"
            return {
                "submitted": False,
                "candidate_id": candidate_id,
                "reason": f"candidate {candidate_id} is invalid: {reason}",
            }

        state["submission"] = candidate_id
        state["submission_structure"] = cand["structure"]
        return {"submitted": True, "candidate_id": candidate_id, "reason": None}

    return submit
