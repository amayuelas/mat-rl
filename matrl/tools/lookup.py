"""`lookup_similar` tool: cheap, unbounded MP composition lookup.

Spec §6.3. Wraps ``ReferenceDB.lookup`` (formula OR element-list query,
spec §10.1) and trims the response to the JSON-serializable subset.
"""

from __future__ import annotations

from typing import Any, Callable


def make_lookup_tool(*, ref_db: Any) -> Callable:
    async def lookup_similar(
        query: str,
        state: dict[str, Any],
        top_k: int = 5,
    ) -> dict:
        """Look up known stable materials with similar composition.

        Cheap and unbounded — does not consume the evaluation budget. Use this
        liberally for grounding before proposing a structure.

        Args:
            query: A reduced chemical formula like ``"LiFePO4"`` OR a
                comma-separated element list like ``"Li, Fe, P, O"``.
            top_k: Maximum number of matches to return (default 5).

        Returns:
            ``{"matches": [{"mp_id", "formula", "e_above_hull",
              "spacegroup_number"}, ...]}`` or ``{"error": ...}`` on failure.
        """
        try:
            results = await ref_db.lookup(query)
        except Exception as e:
            return {"error": f"lookup failed: {e}", "matches": []}

        try:
            k = max(0, int(top_k))
        except (TypeError, ValueError):
            k = 5

        matches: list[dict[str, Any]] = []
        for r in results[:k]:
            matches.append(
                {
                    "mp_id": r.get("mp_id"),
                    "formula": r.get("formula"),
                    "e_above_hull": r.get("e_above_hull"),
                    "spacegroup_number": r.get("spacegroup_number"),
                }
            )
        return {"matches": matches}

    return lookup_similar
