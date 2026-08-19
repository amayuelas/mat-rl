"""Property rubric components (bulk modulus, HHI).

Phase 1: included in rubric with weight 0.0 — computes and logs values.
Phase 2: enable non-zero weights after stability baseline.
"""

from __future__ import annotations

import os
from typing import Any

from matrl.evaluators.properties import (
    bulk_modulus_from_structure,
    hhi_from_structure,
)

# Phase 2 defaults (calibrate on MP-20 val before enabling weights).
TARGET_BULK_MODULUS_GPA = 150.0
TARGET_HHI = 0.45


def _phase2_enabled() -> bool:
    return os.environ.get("MATRL_PROPERTY_RUBRIC", "").strip() in ("1", "true", "yes")


async def bulk_modulus_reward(state, mace, **kwargs) -> float:
    """Reward closeness to target bulk modulus (GPa). Weight 0 in phase 1."""
    if not state.get("valid"):
        return 0.0
    struct = state.get("structure")
    if struct is None:
        return 0.0

    # Historically an MP-sourced modulus on the evaluation record. That key is
    # gone — evaluate_structure never filled it. When phase 2 turns this weight
    # on, the value to read is state["properties"][cid]["bulk_modulus_gpa"]:
    # the reward MLIP's own elastic fit, written by calculate_bulk_modulus.
    mp_k = None
    chgnet = state.get("chgnet") or {}
    if isinstance(chgnet, dict):
        mp_k = chgnet.get("bulk_modulus_gpa")

    bulk = await bulk_modulus_from_structure(struct, mace=mace, mp_bulk_modulus=mp_k)
    state["bulk_modulus_gpa"] = bulk
    if bulk is None:
        return 0.0

    # Normalize: 1.0 at target, decays linearly below target (maximize K).
    score = min(1.0, max(0.0, bulk / TARGET_BULK_MODULUS_GPA))
    if not _phase2_enabled():
        return 0.0
    return score


async def hhi_reward(state, **kwargs) -> float:
    """Lower HHI → higher reward. Weight 0 in phase 1."""
    if not state.get("valid"):
        return 0.0
    struct = state.get("structure")
    if struct is None:
        return 0.0

    hhi = hhi_from_structure(struct)
    state["hhi"] = hhi
    # Map [0, 1] HHI → reward 1 at 0, 0 at 1; bonus below target HHI.
    score = max(0.0, min(1.0, 1.0 - hhi / max(TARGET_HHI, 1e-6)))
    if not _phase2_enabled():
        return 0.0
    return score
