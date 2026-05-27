"""Group-level structural diversity reward (PLaID StructureMatcher)."""

from __future__ import annotations

from typing import Any

from pymatgen.analysis.structure_matcher import StructureMatcher

# PLaID novelty.py default matcher (MatterGen settings).
_PLAID_MATCHER = StructureMatcher()


async def group_diversity_reward(states: list[dict[str, Any]], **kwargs) -> list[float]:
    """Reward structurally unique submissions within a rollouts_per_example group.

    Replaces the weaker (formula, spacegroup) key used by ``group_uniqueness``.
    - 0.5 if the submitted structure has no StructureMatcher match to any other
      submission in the group.
    - 0.0 if a near-duplicate exists (addresses mode collapse to one structure).
    """
    structs: list[Any | None] = [s.get("structure") for s in states]
    n = len(structs)
    if n == 0:
        return []

    duplicate_of_other: list[bool] = [False] * n
    for i in range(n):
        si = structs[i]
        if si is None:
            continue
        for j in range(n):
            if i == j:
                continue
            sj = structs[j]
            if sj is None:
                continue
            try:
                if _PLAID_MATCHER.fit(si, sj):
                    duplicate_of_other[i] = True
                    break
            except Exception:
                continue

    rewards: list[float] = []
    for i in range(n):
        if structs[i] is None:
            rewards.append(0.0)
        elif duplicate_of_other[i]:
            rewards.append(0.0)
        else:
            rewards.append(0.5)
    return rewards
