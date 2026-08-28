"""Property rubric components (bulk modulus, HHI, per-row property targets).

Phase 1: included in rubric with weight 0.0 — computes and logs values.
Phase 2: enable non-zero weights after stability baseline.

``band_gap_target_reward`` and ``bulk_modulus_target_reward`` differ from the
fixed-target components above them: their condition comes from the ROW (the
bin bounds / threshold ``make_row`` wrote), so each is inert on every other
prompt mode.

Task definition (2026-08-25): PLaID++ (arXiv 2509.07150) classes, replacing
the continuous +/-tol windows of rounds 5-6. Band gap is graded against a BIN,
bulk modulus against a one-sided THRESHOLD. See matrl/data/targets.py for why.
"""

from __future__ import annotations

import json
import logging
import math
import os
from typing import Any

from matrl.evaluators.properties import (
    bulk_modulus_from_structure,
    hhi_from_structure,
)
from matrl.rubrics.stability import NOVELTY_GATE_TAU

logger = logging.getLogger(__name__)

# Phase 2 defaults (calibrate on MP-20 val before enabling weights).
TARGET_BULK_MODULUS_GPA = 150.0
TARGET_HHI = 0.45

# Outside its bin, the band-gap reward decays linearly over this distance to
# the nearest bin edge. One bin width, so a miss into the neighbouring bin
# still carries gradient and a wildly wrong gap carries none.
BAND_GAP_SHOULDER_EV = 1.0

# Convex reward below a bulk-modulus threshold. k=1 keeps a usable gradient
# across the range while making genuinely high-modulus candidates much more
# valuable than weak candidates (at 25% / 75% of the bar: ~0.17 / ~0.65).
BULK_MODULUS_REWARD_CURVATURE = 1.0

# Novelty, as the in-rollout signal defines it (NOVELTY_GATE_TAU). The offline
# S.U.N. judge uses StructureMatcher against the training set, far too
# expensive per rollout; ``novelty_reward`` already computes max structural
# similarity, so reuse ITS threshold rather than inventing a second definition.


def _is_novel(state: Any) -> bool | None:
    """Whether the rollout looks novel, or None when novelty was not scored.

    Logged next to every property hit so the headline metric can be
    novel-AND-in-target. Under a threshold task the shortest path to a hit is
    to copy a known superhard material out of ``retrieve_materials``, so a raw
    hit rate is not a measure of generation ability — the conjunction is.
    """
    nov = state.get("novelty")
    if not nov:
        return None
    try:
        sim = float(nov.get("max_sim"))
    except (TypeError, ValueError):
        return None
    if sim != sim:  # NaN
        return None
    return (1.0 - sim) >= NOVELTY_GATE_TAU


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
    """Whether the relaxed structure's band gap lands in the prompt's BIN.

    Runs after the stability component, so in honest mode ``state["structure"]``
    is already the relaxed geometry — the SAME structure the stability reward
    paid on, scored by the SAME served head the multi-turn agent can query with
    ``predict_band_gap``. Prompt condition, in-rollout tool and grader are one
    model, so the agent's in-episode readout is the number it is paid on.

    Gates: parseable+valid structure, and a finite relaxed e_above_hull — a
    target hit on a structure the MLIP could not even score is not a materials
    win. Deliberately NOT gated on e_above_hull magnitude: stability has its
    own (much larger) weight, and double-gating would hide the controllability
    signal this component exists to measure.

    Shape: 1.0 anywhere inside the bin, then linear to 0.0 one
    ``BAND_GAP_SHOULDER_EV`` beyond the nearest edge. Metrics land as
    ``band_gap_pred`` / ``band_gap_bin_hit`` / ``band_gap_bin_hit_novel``
    columns via state.
    """
    info = _rollout_info(state)
    if info.get("target_type") != "band_gap":
        return 0.0
    if "target_band_gap_min" not in info:
        # A row from the pre-2026-08-25 windowed task (``target_band_gap`` +
        # tolerance). The dataset cache key was bumped to tv3 so a build
        # cannot serve these, but say so loudly rather than paying 0 silently
        # for a whole run if one ever reaches here.
        global _warned_legacy_band_gap_row
        if not _warned_legacy_band_gap_row:
            _warned_legacy_band_gap_row = True
            logger.warning(
                "band_gap_target_reward: row has no bin bounds (keys: %s) — "
                "this is a windowed-task row from before the PLaID++ task "
                "switch. Rebuild the dataset (MATRL_REBUILD_CACHE=1); "
                "scoring 0 meanwhile.",
                sorted(info),
            )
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

    lo = float(info["target_band_gap_min"])
    hi_raw = info.get("target_band_gap_max")
    hi = float("inf") if hi_raw is None else float(hi_raw)
    # Distance to the bin, 0 inside it. The upper edge is exclusive in the
    # prompt's phrasing but graded inclusively — a gap sitting exactly on a
    # bin boundary satisfies the sentence the model was shown either way, and
    # the surrogate's own resolution is far coarser than the boundary.
    dist = max(lo - pred, pred - hi, 0.0)
    state["band_gap_pred"] = pred
    state["band_gap_bin"] = info.get("band_gap_bin")
    state["band_gap_bin_dist_ev"] = dist
    hit = dist <= 0.0
    state["band_gap_bin_hit"] = hit
    novel = _is_novel(state)
    state["band_gap_bin_hit_novel"] = None if novel is None else (hit and novel)
    if hit:
        return 1.0
    return max(0.0, 1.0 - dist / BAND_GAP_SHOULDER_EV)


_warned_legacy_band_gap_row = False
_warned_legacy_bulk_row = False


_warned_no_bulk_evaluator = False
_warned_bulk_scale_mismatch = False


async def bulk_modulus_target_reward(
    state, bulk_modulus_evaluator: Any = None, **kwargs
) -> float:
    """Whether the relaxed structure clears the prompt's bulk-modulus THRESHOLD.

    Mirror of ``band_gap_target_reward`` for rows with
    ``target_type == "bulk_modulus"``. The evaluator is the reward engine's own
    elastic fit (``MLIPBulkModulusEvaluator``), the same workflow behind the
    in-rollout ``calculate_bulk_modulus`` tool — one potential end to end. Cost
    note: each grade is ~14 single-point scores on the reward server, batched
    into one round trip.

    Shape: 1.0 at or above the threshold, with a normalized exponential curve
    down to 0 at zero modulus. The shaped reward is not cosmetic. PLaID++
    optimizes this task with DPO,
    which ranks a (high-modulus, low-modulus) pair whether or not either side
    clears the bar; GRPO has no such luxury — on a 300 GPa prompt only ~1% of
    real materials qualify, so an all-or-nothing reward would hand almost every
    group of 8 rollouts an identical 0 and an advantage of exactly zero. The
    ramp is what keeps a gradient pointing uphill.

    Capped at 1.0 on purpose: "bigger is always better" would pay for pushing
    the surrogate past where it is trustworthy, and the equilibrium gate below
    exists for the same reason.
    """
    info = _rollout_info(state)
    if info.get("target_type") != "bulk_modulus":
        return 0.0
    if "target_bulk_modulus_min_gpa" not in info:
        # Windowed-task row (``target_bulk_modulus_gpa`` + tolerance); see the
        # matching branch in band_gap_target_reward.
        global _warned_legacy_bulk_row
        if not _warned_legacy_bulk_row:
            _warned_legacy_bulk_row = True
            logger.warning(
                "bulk_modulus_target_reward: row has no threshold (keys: %s) "
                "— this is a windowed-task row from before the PLaID++ task "
                "switch. Rebuild the dataset (MATRL_REBUILD_CACHE=1); "
                "scoring 0 meanwhile.",
                sorted(info),
            )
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
                "bulk_modulus_target_reward: thresholds are calibrated on %r "
                "but graded by %r — different potentials read the same "
                "material tens of GPa apart (MgO: equflashv2 162 vs CHGNet "
                "111), so the bar being enforced is not the bar that was set.",
                target_scale,
                grader_scale,
            )

    threshold = float(info["target_bulk_modulus_min_gpa"])
    state["bulk_modulus_pred_gpa"] = pred
    state["bulk_modulus_threshold_gpa"] = threshold
    state["bulk_modulus_off_equilibrium"] = result.get("off_equilibrium")
    state["bulk_modulus_energy_drop"] = result.get("energy_drop_ev_per_atom")

    # Equilibrium gate. An elastic fit is only a modulus if it is taken around
    # a minimum of the potential; off a minimum the quadratic term absorbs the
    # missing linear one and the number comes out inflated. Reward-time
    # relaxation stops at 20 steps / fmax 0.1 (stability.RELAX_STEPS/FMAX),
    # which does not guarantee one. That was harmless while the task was a
    # symmetric window — an inflated modulus missed the window in the same way
    # a deflated one did — but a one-sided "clear the bar" reward pays for
    # exactly that inflation, so refuse to score a cell the strain series
    # proves is not at a minimum.
    if result.get("off_equilibrium"):
        state["bulk_modulus_threshold_hit"] = False
        state["bulk_modulus_threshold_hit_novel"] = False
        return 0.0

    hit = pred >= threshold
    state["bulk_modulus_threshold_hit"] = hit
    novel = _is_novel(state)
    state["bulk_modulus_threshold_hit_novel"] = (
        None if novel is None else (hit and novel)
    )
    if hit:
        return 1.0
    if threshold <= 0:
        return 0.0
    ratio = max(0.0, min(1.0, pred / threshold))
    k = BULK_MODULUS_REWARD_CURVATURE
    return math.expm1(k * ratio) / math.expm1(k)
