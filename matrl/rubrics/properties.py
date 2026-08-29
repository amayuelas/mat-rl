"""Property rubric components (bulk modulus, HHI, per-row band-gap targets).

Phase 1: included in rubric with weight 0.0 — computes and logs values.
Phase 2: enable non-zero weights after stability baseline.

``band_gap_target_reward`` differs from the fixed-target components above it:
its target comes from the ROW (``info["target_band_gap"]``, written by
``make_row`` mode="band_gap"), so it is inert on every other prompt mode.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from matrl.evaluators.properties import (
    bulk_modulus_from_structure,
    hhi_from_structure,
)

logger = logging.getLogger(__name__)

# Phase 2 defaults (calibrate on MP-20 val before enabling weights).
TARGET_BULK_MODULUS_GPA = 150.0
TARGET_HHI = 0.45

# Fallback when a band_gap row predates the tolerance key. Matches
# targets.DEFAULT_BAND_GAP_TOL_EV / applications.DEFAULT_TOLERANCE_EV.
DEFAULT_BAND_GAP_TOL_EV = 0.2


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


def _rollout_info(state: Any) -> dict[str, Any]:
    """The row's ``info`` as a dict; verifiers hands it through either parsed
    or as the original JSON string depending on the path."""
    info = state.get("info")
    if isinstance(info, str):
        try:
            info = json.loads(info)
        except (TypeError, ValueError):
            return {}
    return info if isinstance(info, dict) else {}


_warned_no_band_gap_evaluator = False


async def band_gap_target_reward(
    state, band_gap_evaluator: Any = None, **kwargs
) -> float:
    """Closeness to the prompt's band-gap target, on the relaxed structure.

    Runs after the stability component, so in honest mode ``state["structure"]``
    is already the relaxed geometry — the SAME structure the stability reward
    paid on, scored by the SAME served head the multi-turn agent can query with
    ``predict_band_gap``. Prompt target, in-rollout tool and grader are one
    model, so the agent's in-episode readout is the number it is paid on.

    Gates: parseable+valid structure, and a finite relaxed e_above_hull — a
    target hit on a structure the MLIP could not even score is not a materials
    win. Deliberately NOT gated on e_above_hull magnitude: stability has its
    own (much larger) weight, and double-gating would hide the controllability
    signal this component exists to measure.

    Shape: 1.0 anywhere inside +/-tol (no pressure to over-fit the surrogate
    inside the window the task defines as success), then linear to 0.0 at
    3*tol. Zero-weight metrics land as ``band_gap_pred`` / ``band_gap_hit``
    columns via state.
    """
    info = _rollout_info(state)
    if info.get("target_type") != "band_gap":
        return 0.0
    if not state.get("valid"):
        return 0.0
    struct = state.get("structure")
    if struct is None:
        return 0.0
    chg = state.get("chgnet") or {}
    e_hull = chg.get("e_above_hull")
    try:
        if e_hull is None or float(e_hull) != float(e_hull):
            return 0.0
    except (TypeError, ValueError):
        return 0.0

    if band_gap_evaluator is None:
        global _warned_no_band_gap_evaluator
        if not _warned_no_band_gap_evaluator:
            _warned_no_band_gap_evaluator = True
            logger.warning(
                "band_gap_target_reward: no band-gap evaluator wired "
                "(set MATRL_BAND_GAP_URL / enable property_tools); returning 0"
            )
        return 0.0
    try:
        pred = float((await band_gap_evaluator.score(struct))["band_gap_ev"])
    except Exception as e:  # noqa: BLE001 — a grading outage must not crash scoring
        logger.warning("band_gap_target_reward: prediction failed: %s", e)
        return 0.0

    target = float(info["target_band_gap"])
    tol = float(info.get("band_gap_tolerance") or DEFAULT_BAND_GAP_TOL_EV)
    err = abs(pred - target)
    state["band_gap_pred"] = pred
    state["band_gap_target_abs_err"] = err
    state["band_gap_hit"] = err <= tol
    if err <= tol:
        return 1.0
    return max(0.0, 1.0 - (err - tol) / (2.0 * tol))


_warned_no_bulk_evaluator = False
_warned_bulk_scale_mismatch = False


async def bulk_modulus_target_reward(
    state, bulk_modulus_evaluator: Any = None, **kwargs
) -> float:
    """Closeness to the prompt's bulk-modulus target, on the relaxed structure.

    Mirror of ``band_gap_target_reward`` for rows with
    ``target_type == "bulk_modulus"`` (make_row mode="bulk_modulus"). The
    evaluator is the reward engine's own elastic fit
    (``MLIPBulkModulusEvaluator``), the same workflow behind the in-rollout
    ``calculate_bulk_modulus`` tool AND the enrichment script that produced
    the target — one potential end to end. Cost note: each grade is ~13
    single-point scores on the reward server, batched into one round trip.

    The row records which backend enriched its target (``info["k_scale"]``);
    grading with a different engine means a different scale (MgO: equflashv2
    162 vs CHGNet 111 GPa), so a mismatch is warned once and the score still
    computed — zeroing would silently kill the signal for a whole run.
    """
    info = _rollout_info(state)
    if info.get("target_type") != "bulk_modulus":
        return 0.0
    if not state.get("valid"):
        return 0.0
    struct = state.get("structure")
    if struct is None:
        return 0.0
    chg = state.get("chgnet") or {}
    e_hull = chg.get("e_above_hull")
    try:
        if e_hull is None or float(e_hull) != float(e_hull):
            return 0.0
    except (TypeError, ValueError):
        return 0.0

    if bulk_modulus_evaluator is None:
        global _warned_no_bulk_evaluator
        if not _warned_no_bulk_evaluator:
            _warned_no_bulk_evaluator = True
            logger.warning(
                "bulk_modulus_target_reward: no elastic evaluator wired "
                "(reward engine lacks total_energies?); returning 0"
            )
        return 0.0
    try:
        result = await bulk_modulus_evaluator.score(struct)
        pred = float(result["bulk_modulus_gpa"])
    except Exception as e:  # noqa: BLE001 — a grading outage must not crash scoring
        logger.warning("bulk_modulus_target_reward: elastic fit failed: %s", e)
        return 0.0

    target_scale = str(info.get("k_scale") or "")
    grader_scale = str(result.get("mlip") or "")
    if target_scale and grader_scale and target_scale != grader_scale:
        global _warned_bulk_scale_mismatch
        if not _warned_bulk_scale_mismatch:
            _warned_bulk_scale_mismatch = True
            logger.warning(
                "bulk_modulus_target_reward: target enriched with %r but "
                "graded by %r — different potentials, different scales. "
                "Re-run scripts/enrich_bulk_modulus_targets.py with the "
                "current reward engine.",
                target_scale,
                grader_scale,
            )

    target = float(info["target_bulk_modulus_gpa"])
    tol = float(info.get("bulk_modulus_tolerance_gpa") or max(5.0, 0.1 * target))
    err = abs(pred - target)
    state["bulk_modulus_pred_gpa"] = pred
    state["bulk_modulus_target_abs_err"] = err
    state["bulk_modulus_hit"] = err <= tol
    if err <= tol:
        return 1.0
    return max(0.0, 1.0 - (err - tol) / (2.0 * tol))
