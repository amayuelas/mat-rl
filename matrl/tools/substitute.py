"""`substitute_element` tool: cheap local edit on a registered candidate."""

from __future__ import annotations

from typing import Any, Callable

from matrl.wyckoff.parse import is_charge_balanced


def make_substitute_tool() -> Callable:
    async def substitute_element(
        candidate_id: str,
        site_index: int,
        new_element: str,
        state: dict[str, Any],
    ) -> dict:
        """Replace one species site on an existing candidate structure.

        Cheap — does not consume the evaluation budget. Re-validates charge
        balance after the substitution.

        Args:
            candidate_id: Identifier from ``propose_structure``.
            site_index: Index into ``structure.species`` (0-based).
            new_element: Element symbol, e.g. ``"Fe"``.
        """
        candidates: dict[str, Any] = state.setdefault("candidates", {})
        cand = candidates.get(candidate_id)
        if cand is None:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": f"unknown candidate_id {candidate_id!r}",
                "composition": None,
                "n_atoms": None,
            }

        struct = cand.get("structure")
        if struct is None:
            reason = cand.get("reason") or "invalid candidate"
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": reason,
                "composition": None,
                "n_atoms": None,
            }

        try:
            idx = int(site_index)
        except (TypeError, ValueError):
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": f"invalid site_index {site_index!r}",
                "composition": None,
                "n_atoms": None,
            }

        new_el = str(new_element or "").strip()
        if not new_el:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": "new_element is empty",
                "composition": None,
                "n_atoms": None,
            }

        n_sites = len(struct)
        if idx < 0 or idx >= n_sites:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": f"site_index {idx} out of range [0, {n_sites})",
                "composition": None,
                "n_atoms": None,
            }

        try:
            new_struct = struct.copy()
            new_struct.replace(idx, new_el)
        except Exception as e:
            return {
                "candidate_id": candidate_id,
                "valid": False,
                "reason": f"substitution failed: {e}",
                "composition": None,
                "n_atoms": None,
            }

        valid = is_charge_balanced(new_struct)
        reason = None if valid else "charge imbalance after substitution"
        cand["structure"] = new_struct
        cand["valid"] = valid
        cand["reason"] = reason
        cand["substituted"] = True

        # Every structure-dependent result belongs to the pre-substitution
        # geometry and chemistry. Retaining any of it lets the edited material
        # inherit another material's stability, band gap, or novelty evidence.
        for key in (
            "relaxed_structure",
            "properties",
            "max_similarity_to_known",
            "nearest_known",
        ):
            cand.pop(key, None)
        state.setdefault("evaluations", {}).pop(candidate_id, None)
        state.setdefault("properties", {}).pop(candidate_id, None)
        if state.get("best_evaluated") == candidate_id:
            remaining = state["evaluations"]
            finite = [
                (float(record["e_above_hull"]), cid)
                for cid, record in remaining.items()
                if record.get("e_above_hull") is not None
                and _is_finite(record.get("e_above_hull"))
            ]
            state["best_evaluated"] = min(finite)[1] if finite else None

        try:
            comp = new_struct.composition.reduced_formula
            n_atoms = len(new_struct)
        except Exception:
            comp = None
            n_atoms = None

        return {
            "candidate_id": candidate_id,
            "valid": valid,
            "reason": reason,
            "composition": comp,
            "n_atoms": n_atoms,
            "site_index": idx,
            "new_element": new_el,
        }

    return substitute_element


def _is_finite(value: Any) -> bool:
    try:
        import math

        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False
