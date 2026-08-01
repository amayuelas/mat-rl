"""Validity chain: Wyckoff parse, charge balance, declared space group."""

from __future__ import annotations

from typing import Any

from matrl.wyckoff.parse import (
    is_charge_balanced,
    parse_declared_spacegroup,
    wyckoff_to_structure,
)

# Physically-implausible geometries (overlapping atoms) are a cheap reward-hack
# surface — an MLIP can read a fake near-hull energy off garbage. Reject any
# structure with a nearest-neighbour distance below this (well under any real
# bond length). Conservative so it never rejects a genuine structure.
MIN_INTERATOMIC_DIST_ANG = 0.5


def geometry_ok(struct) -> bool:
    """Return whether a structure passes the PLaID 0.5 A overlap guard."""
    try:
        n = len(struct)
        if n < 2:
            return True
        dm = struct.distance_matrix  # minimum-image distances (respects PBC)
        return min(dm[i][j] for i in range(n) for j in range(i + 1, n)) >= MIN_INTERATOMIC_DIST_ANG
    except Exception:
        return True


async def validity_reward(parser, completion, state, **kwargs) -> float:
    """1.0 if Wyckoff parses, is charge-balanced, and space group is consistent."""
    # Multi-turn: ``submission_reward`` already bridged ``state["structure"]``.
    if state.get("candidates") is not None and state.get("structure") is not None:
        struct = state["structure"]
        if not is_charge_balanced(struct):
            state["valid"] = False
            state["validity_reason"] = "charge_imbalance"
            return 0.0
        if not geometry_ok(struct):
            state["valid"] = False
            state["validity_reason"] = "atoms_overlap"
            return 0.0
        state["valid"] = True
        state.pop("validity_reason", None)
        return 1.0

    wyckoff = parser.parse_answer(completion)
    if not wyckoff:
        state["valid"] = False
        return 0.0

    text = str(wyckoff).strip()
    declared_sg = parse_declared_spacegroup(text)

    try:
        struct = wyckoff_to_structure(text)
    except Exception:
        state["valid"] = False
        state["validity_reason"] = "parse_error"
        return 0.0

    if not is_charge_balanced(struct):
        state["valid"] = False
        state["validity_reason"] = "charge_imbalance"
        return 0.0

    if declared_sg is not None:
        try:
            actual_sg = int(struct.get_space_group_info()[1])
        except Exception:
            state["valid"] = False
            state["validity_reason"] = "spacegroup_unknown"
            return 0.0
        if actual_sg != declared_sg:
            state["valid"] = False
            state["validity_reason"] = "spacegroup_mismatch"
            state["declared_spacegroup"] = declared_sg
            state["actual_spacegroup"] = actual_sg
            return 0.0

    state["structure"] = struct
    state["valid"] = True
    state.pop("validity_reason", None)
    return 1.0


async def spacegroup_reward(state: dict[str, Any], **kwargs) -> float:
    """Alias metric: 1.0 when validity passed with consistent space group."""
    if not state.get("valid"):
        return 0.0
    return 1.0
