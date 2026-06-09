"""`retrieve_materials` tool: cheap MP composition lookup with property fields."""

from __future__ import annotations

from typing import Any, Callable

from matrl.evaluators.properties import bulk_modulus_from_mp_entry, hhi_from_composition


def make_retrieve_tool(*, ref_db: Any) -> Callable:
    async def retrieve_materials(
        query: str,
        state: dict[str, Any],
        top_k: int = 5,
    ) -> dict:
        """Retrieve known Materials Project entries for planning.

        Cheap and unbounded — does not consume the evaluation budget.

        Args:
            query: Reduced formula ``"LiFePO4"`` OR element list ``"Li, Fe, P, O"``.
            top_k: Maximum matches to return (default 5).

        Returns:
            ``{"matches": [{mp_id, formula, e_above_hull, spacegroup_number,
              bulk_modulus_gpa, band_gap, hhi}, ...]}``.
        """
        try:
            results = await ref_db.lookup(query)
        except Exception as e:
            return {"error": f"retrieve failed: {e}", "matches": []}

        try:
            k = max(0, int(top_k))
        except (TypeError, ValueError):
            k = 5

        matches: list[dict[str, Any]] = []
        for r in results[:k]:
            struct = r.get("structure")
            hhi = None
            if struct is not None:
                try:
                    hhi = round(hhi_from_composition(struct.composition), 4)
                except Exception:
                    hhi = None
            bulk = bulk_modulus_from_mp_entry(r)
            matches.append(
                {
                    "mp_id": r.get("mp_id"),
                    "formula": r.get("formula"),
                    "e_above_hull": r.get("e_above_hull"),
                    "spacegroup_number": r.get("spacegroup_number"),
                    "bulk_modulus_gpa": bulk,
                    "band_gap": r.get("band_gap"),
                    "hhi": hhi,
                }
            )
        return {"matches": matches}

    return retrieve_materials
