"""`submit` tool: finalize the rollout with one of the registered candidates.

Spec §6.4. Cannot submit an unknown or invalid candidate (returns
``{"submitted": False, ...}``; the episode continues so the agent can fix it).
On a successful submit, ``state["submission"]`` is set; the env's
``@vf.stop submission_made`` predicate then terminates the rollout.
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable


def _application_info(state: dict[str, Any]) -> dict[str, Any]:
    """Return normalized row metadata without making submit depend on vf."""
    info = state.get("info") or {}
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (TypeError, json.JSONDecodeError):
            return {}
    return info if isinstance(info, dict) else {}


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def submission_rejection_reason(
    candidate_id: str,
    state: dict[str, Any],
    *,
    strict_application_submit: bool = False,
) -> str | None:
    """Return why a candidate cannot be submitted, or ``None`` if allowed.

    This is the single policy used by both the live tool and the rubric's
    final-turn submit bridge. Keeping it side-effect free prevents the latter
    from silently bypassing application-only requirements.
    """
    cand = state.get("candidates", {}).get(candidate_id)
    if cand is None:
        return f"unknown candidate_id {candidate_id!r}"
    if not cand.get("valid") or cand.get("structure") is None:
        reason = cand.get("reason") or "invalid candidate"
        return f"candidate {candidate_id} is invalid: {reason}"

    info = _application_info(state)
    if not (
        strict_application_submit
        and info.get("target_type") == "pb_free_perovskite"
    ):
        return None

    # Imports stay local so the default/general-purpose submit tool remains
    # lightweight and has no application-layer dependency at import time.
    from matrl.metrics.application import is_abx3, is_pb_free

    structure = cand["structure"]
    forbidden = set(info.get("forbidden_elements") or ["Pb"])
    if not is_pb_free(structure, forbidden):
        return (
            "Pb-free perovskite submission rejected: candidate contains a "
            f"forbidden element ({', '.join(sorted(forbidden))})"
        )
    if not is_abx3(structure):
        formula = getattr(
            getattr(structure, "composition", None),
            "reduced_formula",
            "unknown",
        )
        return (
            "Pb-free perovskite submission rejected: parsed composition "
            f"{formula} is not ternary ABX3"
        )

    evaluation = state.get("evaluations", {}).get(candidate_id, {})
    if not _finite_number(evaluation.get("e_above_hull")):
        return (
            "Pb-free perovskite submission rejected: call evaluate_structure "
            "for this candidate successfully before submitting"
        )

    properties = state.get("properties", {}).get(candidate_id, {})
    if not _finite_number(properties.get("band_gap_ev")):
        return (
            "Pb-free perovskite submission rejected: call predict_band_gap "
            "for this candidate successfully before submitting"
        )
    # The gap must describe the same cell whose stability and novelty were
    # measured. predict_band_gap reads the relaxed cell only once
    # evaluate_structure has produced one; a gap taken earlier is for the
    # unrelaxed proposal.
    if evaluation.get("relaxed") and properties.get("band_gap_structure") != "relaxed":
        return (
            "Pb-free perovskite submission rejected: the band gap was "
            "predicted before relaxation; call predict_band_gap again now "
            "that evaluate_structure has relaxed this candidate"
        )
    return None


def make_submit_tool(*, strict_application_submit: bool = False) -> Callable:
    """Build the submission tool.

    ``strict_application_submit`` is deliberately opt-in.  When enabled it
    adds pre-submission evidence checks only to the Pb-free-perovskite
    application rows; all other tasks keep the historical submit behavior.
    """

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
        reason = submission_rejection_reason(
            candidate_id,
            state,
            strict_application_submit=strict_application_submit,
        )
        if reason is not None:
            return {
                "submitted": False,
                "candidate_id": candidate_id,
                "reason": reason,
            }
        cand = candidates[candidate_id]

        state["submission"] = candidate_id
        state["submission_structure"] = cand["structure"]
        return {"submitted": True, "candidate_id": candidate_id, "reason": None}

    return submit
