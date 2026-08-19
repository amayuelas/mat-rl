"""`evaluate_structure` tool: stability scoring + ref-DB similarity + properties.

Feedback–reward alignment (2026-07): the honest reward pays on the RELAXED
e_above_hull (``relax_score``, 500 steps, fmax 0.02), but this tool used to
return the single-point score — the agent ranked its candidates by a different
number than it was paid on (raw vs relaxed SUN diverged 22 vs 55 on rlmt_800).
The tool now runs the same short relax as the reward, so in-rollout selection
optimizes the actual objective. ``MATRL_EVALUATE_RELAX=0`` restores the old
single-point behavior (A/B ablation knob).
"""

from __future__ import annotations

import os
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
        """Score a previously proposed candidate: short geometry relaxation +
        stability readout (relaxed e_above_hull) + property readout.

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
        # ``propose_structure`` validates parsing and charge balance, but an
        # otherwise parseable generated cell can still contain overlapping
        # atoms. PLaID rejects those before MLIP relaxation; do the same here
        # so an out-of-domain energy cannot become agent feedback. Terminal
        # validity uses this exact guard as well.
        from matrl.rubrics.validity import geometry_ok

        if not geometry_ok(struct):
            cand["valid"] = False
            cand["reason"] = "atoms_overlap"
            return {
                "error": (
                    f"candidate {candidate_id} is invalid: atoms_overlap"
                ),
                "evaluations_remaining": remaining,
            }
        use_relax = (
            os.environ.get("MATRL_EVALUATE_RELAX", "1") != "0"
            and hasattr(chgnet, "relax_score")
        )
        try:
            if use_relax:
                # Same full relaxation protocol as the reward, so
                # the number the agent sees is the number it is paid on.
                # Imported lazily to keep tools free of rubric imports at
                # module load.
                from matrl.rubrics.stability import RELAX_FMAX, RELAX_STEPS

                res = await chgnet.relax_score(
                    struct, steps=RELAX_STEPS, fmax=RELAX_FMAX
                )
                relaxed_structure = res.get("relaxed_structure")
                if relaxed_structure is not None:
                    cand["relaxed_structure"] = relaxed_structure
                # Keep the record structure-free: it is propagated into
                # state["chgnet"] by submission_reward and serialized with
                # rollout state.
                chgnet_res = {
                    k: res[k]
                    for k in ("formation_energy", "e_above_hull", "valid")
                    if k in res
                }
                chgnet_res["relaxed"] = True
                chgnet_res["relax_steps"] = RELAX_STEPS
                chgnet_res["relax_fmax"] = RELAX_FMAX
            else:
                chgnet_res = await chgnet.score(struct)
                chgnet_res = {**chgnet_res, "relaxed": False}
        except Exception as e:
            return {
                "error": f"stability scoring failed: {e}",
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
            "relaxed": bool(record.get("relaxed", False)),
            "max_similarity_to_known": float(sim),
            "nearest_known": nearest,
            "hhi": hhi,
            "bulk_modulus_gpa": bulk,
            "evaluations_remaining": total_budget - state["evaluations_used"],
        }

    return evaluate_structure
