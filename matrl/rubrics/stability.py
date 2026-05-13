"""Task 0 stability rubric components (ordered; validity must run first)."""

from __future__ import annotations

import math

# Calibration on 165 real MP-20 train structures (scripts/calibrate_rubric_thresholds.py):
# CHGNet-predicted e_above_hull tracks MP-stored within ~0.01 eV/atom at the
# median (CHGNet p50=0.031 vs MP p50=0.034).
#
# v1 stability_reward = exp(-e_hull / 0.05) gave near-zero output (and so
# zero gradient) for any e_hull >~ 0.25 eV/atom, which is where generated
# structures land — so RL couldn't actually learn to move toward the hull.
# v2 is a hybrid: a sharp exp peak at the hull (kept from v1) plus a smooth
# soft term that provides nonzero gradient everywhere.
#   sharp = exp(-e_hull / TAU_SHARP)   # 1.0 at hull, fast decay
#   soft  = 1 / (1 + e_hull / TAU_SOFT) # 1.0 at hull, slow decay everywhere
#   reward = 0.5*sharp + 0.5*soft
TAU_SHARP_EV_PER_ATOM = 0.05
TAU_SOFT_EV_PER_ATOM = 0.3
# Back-compat: kept so older notebooks / scripts that import this still work.
TAU_E_HULL = TAU_SHARP_EV_PER_ATOM
# Calibration also showed CHGNet and MACE genuinely disagree by ~0.23 eV/atom
# (median) on real MP-20 structures. The original 0.1 threshold fired on 61 %
# of MP-20; 0.5 fires on ~20 % — still flags the tail of disagreement without
# false-positive flooding the reward. p95 of MP-20 gap is 0.89 eV/atom; consider
# loosening to that if 0.5 turns out to over-penalize during RL.
DELTA_MACE_EV_PER_ATOM = 0.5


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
    """Bounded transform of e_above_hull from CHGNet.

    Hybrid sharp+soft: keeps the spec's near-hull peak while supplying a
    nonzero gradient at typical generated e_hull values so RL can climb
    toward the hull from far away.
    """
    if not state.get("valid"):
        return 0.0
    result = await chgnet.score(state["structure"])
    state["chgnet"] = result
    e_hull = result.get("e_above_hull", float("nan"))
    if e_hull != e_hull:
        return 0.0
    e_hull = max(e_hull, 0.0)
    sharp = math.exp(-e_hull / TAU_SHARP_EV_PER_ATOM)
    soft = 1.0 / (1.0 + e_hull / TAU_SOFT_EV_PER_ATOM)
    return 0.5 * sharp + 0.5 * soft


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
