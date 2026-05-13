"""`propose_structure` tool: cheap parse + charge-balance validity check.

Spec §6.1. Invalid candidates are still registered so the agent can reference
them by id in subsequent reasoning, but they cannot be evaluated or submitted.
"""

from __future__ import annotations

from typing import Any, Callable


def make_propose_tool() -> Callable:
    async def propose_structure(wyckoff_text: str, state: dict[str, Any]) -> dict:
        """Register a candidate inorganic crystal structure.

        Cheap: parses the Wyckoff text and runs a heuristic charge-balance
        check. Does NOT score stability — call ``evaluate_structure`` for that.

        Args:
            wyckoff_text: Wyckoff-format structure (one line per unique site).

        Returns:
            ``{"candidate_id", "valid", "reason", "composition", "n_atoms"}``.
            ``valid=False`` rows include a ``reason`` string and can be
            re-proposed; invalid candidates cannot be evaluated or submitted.
        """
        from matrl.wyckoff.parse import is_charge_balanced, wyckoff_to_structure

        candidates: dict[str, Any] = state.setdefault("candidates", {})
        cid = f"c{len(candidates)}"

        try:
            struct = wyckoff_to_structure(str(wyckoff_text or "").strip())
        except Exception as e:
            reason = f"parse error: {e}"
            candidates[cid] = {
                "wyckoff": wyckoff_text,
                "structure": None,
                "valid": False,
                "reason": reason,
            }
            return {
                "candidate_id": cid,
                "valid": False,
                "reason": reason,
                "composition": None,
                "n_atoms": None,
            }

        try:
            balanced = is_charge_balanced(struct)
        except Exception as e:  # defensive: BV guess can throw on odd inputs
            balanced = False
            reason: str | None = f"charge balance failed: {e}"
        else:
            reason = None if balanced else "not charge balanced"

        candidates[cid] = {
            "wyckoff": wyckoff_text,
            "structure": struct,
            "valid": bool(balanced),
            "reason": reason,
        }
        try:
            composition = struct.composition.reduced_formula
        except Exception:
            composition = None
        return {
            "candidate_id": cid,
            "valid": bool(balanced),
            "reason": reason,
            "composition": composition,
            "n_atoms": int(struct.num_sites),
        }

    return propose_structure
