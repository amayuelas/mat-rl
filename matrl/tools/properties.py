"""Optional, in-process property tools for registered candidates."""

from __future__ import annotations

from typing import Any, Callable


def _candidate_structure(candidate_id: str, state: dict[str, Any]):
    candidate = state.setdefault("candidates", {}).get(candidate_id)
    if candidate is None:
        return None, f"unknown candidate_id {candidate_id!r}", None
    if not candidate.get("valid") or candidate.get("structure") is None:
        reason = candidate.get("reason") or "invalid candidate"
        return None, f"candidate {candidate_id} is invalid: {reason}", candidate
    relaxed = candidate.get("relaxed_structure")
    structure = relaxed if relaxed is not None else candidate["structure"]
    source = "relaxed" if relaxed is not None else "proposed"
    return structure, None, (candidate, source)


async def _predict(
    *, candidate_id: str, state: dict[str, Any], evaluator: Any,
    property_name: str, budget_name: str, default_budget: int,
) -> dict[str, Any]:
    used_key = f"{budget_name}_used"
    limit_key = f"{budget_name}_budget"
    used = int(state.get(used_key, 0))
    limit = int(state.get(limit_key, default_budget))
    if used >= limit:
        return {"error": f"{property_name} budget exhausted", "calls_remaining": 0}

    structure, error, candidate_info = _candidate_structure(candidate_id, state)
    if error:
        return {"error": error, "calls_remaining": limit - used}
    candidate, source = candidate_info
    try:
        result = await evaluator.score(structure)
    except Exception as exc:
        return {
            "error": f"{property_name} prediction failed: {exc}",
            "calls_remaining": limit - used,
        }

    state[used_key] = used + 1
    record = state.setdefault("properties", {}).setdefault(candidate_id, {})
    record.update(result)
    record[f"{property_name}_structure"] = source
    candidate.setdefault("properties", {}).update(result)
    return {
        "candidate_id": candidate_id,
        **result,
        "structure": source,
        "calls_remaining": limit - used - 1,
    }


def make_band_gap_tool(*, evaluator: Any, budget: int = 8) -> Callable:
    async def predict_band_gap(candidate_id: str, state: dict[str, Any]) -> dict:
        """Predict a candidate's electronic band gap in eV using MatterSim.

        Uses the relaxed structure when the candidate has already been
        evaluated for stability. Each successful call consumes one band-gap
        budget unit.
        """
        return await _predict(
            candidate_id=candidate_id, state=state, evaluator=evaluator,
            property_name="band_gap", budget_name="band_gap", default_budget=budget,
        )

    return predict_band_gap


def make_bulk_modulus_tool(*, evaluator: Any, budget: int = 2) -> Callable:
    async def calculate_bulk_modulus(
        candidate_id: str, state: dict[str, Any]
    ) -> dict:
        """Calculate a candidate's Hill bulk modulus in GPa using MatterSim.

        This runs an expensive multi-strain elastic workflow. Uses the relaxed
        structure when available. Each successful call consumes one bulk-
        modulus budget unit.
        """
        return await _predict(
            candidate_id=candidate_id, state=state, evaluator=evaluator,
            property_name="bulk_modulus", budget_name="bulk_modulus",
            default_budget=budget,
        )

    return calculate_bulk_modulus
