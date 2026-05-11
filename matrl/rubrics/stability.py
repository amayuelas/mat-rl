"""Task 0 stability rubric components (ordered; validity must run first)."""

from __future__ import annotations

import math

# TODO(decision): sweep τ on val after first training run (spec §9.2)
TAU_E_HULL = 0.05  # eV/atom
# TODO(decision): calibrate δ from CHGNet–MACE gap distribution on MP-20 (spec §9.3)
DELTA_MACE_EV_PER_ATOM = 0.1


async def validity_reward(parser, completion, state, **kwargs) -> float:
    """1.0 if Wyckoff parses and is charge-balanced; populates state for downstream."""
    # parse_answer returns the XML `answer_field` text (see XMLParser.answer_field).
    wyckoff = parser.parse_answer(completion)
    if not wyckoff:
        state["valid"] = False
        return 0.0
    from matrl.wyckoff.parse import is_charge_balanced, wyckoff_to_structure

    try:
        struct = wyckoff_to_structure(str(wyckoff).strip())
    except Exception:
        state["valid"] = False
        return 0.0
    if not is_charge_balanced(struct):
        state["valid"] = False
        return 0.0
    state["structure"] = struct
    state["valid"] = True
    return 1.0


async def stability_reward(state, chgnet, **kwargs) -> float:
    """Bounded transform of e_above_hull from CHGNet (spec §6.2)."""
    if not state.get("valid"):
        return 0.0
    result = await chgnet.score(state["structure"])
    state["chgnet"] = result
    e_hull = result.get("e_above_hull", float("nan"))
    if e_hull != e_hull:
        return 0.0
    return max(0.0, math.exp(-max(e_hull, 0.0) / TAU_E_HULL))


async def novelty_reward(state, ref_db, **kwargs) -> float:
    """1 - max structural similarity to known materials in ref DB."""
    if not state.get("valid"):
        return 0.0
    sim, nearest = await ref_db.max_similarity(state["structure"])
    state["novelty"] = {"max_sim": sim, "nearest": nearest}
    return max(0.0, min(1.0, 1.0 - sim))


async def mace_consistency(state, mace, **kwargs) -> float:
    """Penalty if CHGNet and MACE disagree on formation energy (eV/atom)."""
    if "chgnet" not in state:
        return 0.0
    chg = state["chgnet"].get("formation_energy", float("nan"))
    if chg != chg:
        return 0.0
    mace_result = await mace.score(state["structure"])
    mace_e = mace_result.get("formation_energy", float("nan"))
    if mace_e != mace_e:
        return 0.0
    gap = abs(chg - mace_e)
    state["chgnet_mace_gap"] = gap
    return -1.0 if gap > DELTA_MACE_EV_PER_ATOM else 0.0


async def group_uniqueness(states, **kwargs) -> list[float]:
    """Group-level bonus if structure key (formula, space group int) is unique in group."""
    keys: list[tuple[str, int] | None] = []
    for s in states:
        struct = s.get("structure")
        if struct is None:
            keys.append(None)
        else:
            try:
                spg_num = int(struct.get_space_group_info()[1])
            except Exception:
                keys.append(None)
                continue
            keys.append((struct.composition.reduced_formula, spg_num))
    return [0.2 if k is not None and keys.count(k) == 1 else 0.0 for k in keys]
