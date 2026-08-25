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
    # Same overlap guard `evaluate_structure` applies before MLIP scoring:
    # `propose_structure` only checks parsing and charge balance, so a
    # parseable cell with atoms on top of each other reaches here otherwise.
    # Both predictors happily extrapolate on one (measured: -66 eV band gap,
    # -2e5 GPa bulk modulus), and that number becomes agent feedback.
    # Read-only: unlike `evaluate_structure` this does not flip the
    # candidate's validity — a property readout should not decide it.
    from matrl.rubrics.validity import geometry_ok

    if not geometry_ok(structure):
        return (
            None,
            f"candidate {candidate_id} is invalid: atoms_overlap "
            f"({source} structure)",
            candidate,
        )
    return structure, None, (candidate, source)


async def _predict(
    *, candidate_id: str, state: dict[str, Any], evaluator: Any,
    property_name: str, budget_name: str, default_budget: int,
    unrelaxed_warning: str | None = None,
    result_warning: Callable[[dict[str, Any]], str | None] | None = None,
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
    out = {
        "candidate_id": candidate_id,
        **result,
        "structure": source,
        "calls_remaining": limit - used - 1,
    }
    warning = unrelaxed_warning if (unrelaxed_warning and source == "proposed") else None
    if warning is None and result_warning is not None:
        warning = result_warning(result)
    if warning:
        out["warning"] = warning
    return out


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
        """Calculate a candidate's Hill bulk modulus in GPa.

        This runs an expensive multi-strain elastic workflow with the same
        potential that scores stability. Uses the relaxed structure when
        available. Each successful call consumes one bulk-modulus budget unit.
        """
        return await _predict(
            candidate_id=candidate_id, state=state, evaluator=evaluator,
            property_name="bulk_modulus", budget_name="bulk_modulus",
            default_budget=budget,
            # An elastic matrix is the curvature of the energy surface at a
            # minimum. On a candidate that was never evaluated there is no
            # relaxed cell, so the fit is taken around an arbitrary geometry
            # and the modulus can come out negative. Say so rather than
            # letting the agent read it as a material property.
            unrelaxed_warning=(
                "this candidate has not been relaxed — the elastic fit is "
                "around a non-equilibrium geometry; call evaluate_structure "
                "first for a meaningful modulus"
            ),
            # The same failure the reward gates on, told to the agent in the
            # episode where it can still act: a relaxed-but-not-converged cell
            # produces an inflated modulus that scores zero at grading time.
            result_warning=lambda r: (
                "this cell is not at an energy minimum for the potential "
                "(straining it LOWERS the energy), so this number is not a "
                "bulk modulus and will not be credited — relax further or "
                "propose a different candidate"
                if r.get("off_equilibrium")
                else None
            ),
        )

    return calculate_bulk_modulus
