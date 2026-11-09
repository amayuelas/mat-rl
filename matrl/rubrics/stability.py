"""Task 0 stability rubric components (ordered; validity must run first)."""

from __future__ import annotations

import logging
import math
import os
from typing import Any

logger = logging.getLogger(__name__)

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

# Rubric v4: novelty-gated stability. RL v2 collapsed novelty (18/80 valid
# eval rollouts rediscovered known MP structures, vs 2-3/80 for SFT / RL v1)
# because the additive rubric let the policy buy stability_reward by
# generating near-known compositions. Gating stability on novelty makes that
# trade impossible: rediscoveries earn ~no stability payout.
#
# Calibration (per-rollout novelty on the 4 saved eval runs): the signal is
# effectively binary — StructureMatcher gives novelty 0.1 (match to a known
# MP entry) or 1.0 (no match) — so the sigmoid midpoint sits between the
# modes. gate(0.1) ~= 0.011, gate(1.0) ~= 0.989. The soft slope (rather than
# a step) keeps the gate well-behaved on the continuous exp(-rms) similarity
# branch and on any future continuous novelty signal.
NOVELTY_GATE_TAU = 0.55
NOVELTY_GATE_SLOPE = 0.1

# Re-export validity from dedicated module (includes space group check).
from matrl.rubrics.validity import validity_reward  # noqa: E402,F401


def _novelty_gate(state) -> float:
    """Sigmoid gate in [0, 1] from the rollout's novelty score.

    Open (1.0) when novelty has not been scored — standalone callers like
    scripts/filter_sft_traces.py run stability without novelty and must keep
    the ungated behavior.
    """
    nov = state.get("novelty")
    if not nov:
        return 1.0
    try:
        sim = float(nov.get("max_sim"))
    except (TypeError, ValueError):
        return 1.0
    if sim != sim:  # NaN
        return 1.0
    novelty = max(0.0, min(1.0, 1.0 - sim))
    return 1.0 / (1.0 + math.exp(-(novelty - NOVELTY_GATE_TAU) / NOVELTY_GATE_SLOPE))


def _require_mlip_measurement(result: dict) -> None:
    """Do not turn an exhausted service outage into a training label.

    Deterministically invalid structures (including unsupported elements) are
    legitimate reward-zero examples. Infrastructure failures are missing
    measurements. ``MatRLRubric`` promotes this failure past Verifiers'
    exception-to-zero boundary so PRIME records error-marker rollouts and
    excludes their GRPO group from training.
    """
    if result.get("failure_kind") == "infrastructure":
        import verifiers as vf

        raise vf.InfraError(
            "MLIP infrastructure failure after retries: "
            f"{result.get('error_code', 'unknown')}: {result.get('error', '')}"
        )


async def _settle_group_calls(calls) -> list[float]:
    """Await every per-structure call before propagating any failure.

    Indexed structure failures normally return reward zero rather than raising.
    Infrastructure and programming failures still propagate, but only after
    sibling MLIP work has settled so it is not abandoned in the shared queue.
    """
    import asyncio

    settled = await asyncio.gather(*calls, return_exceptions=True)
    failures = [item for item in settled if isinstance(item, BaseException)]
    if failures:
        raise failures[0]
    return list(settled)


async def stability_reward(state, chgnet, **kwargs) -> float:
    """Bounded transform of e_above_hull from CHGNet, gated on novelty.

    Hybrid sharp+soft: keeps the spec's near-hull peak while supplying a
    nonzero gradient at typical generated e_hull values so RL can climb
    toward the hull from far away. The novelty gate requires
    ``novelty_reward`` to run first (rubric order in builder.py).
    """
    if not state.get("valid"):
        return 0.0
    result = await chgnet.score(state["structure"])
    state["chgnet"] = result
    _require_mlip_measurement(result)
    e_hull = result.get("e_above_hull", float("nan"))
    if e_hull != e_hull:
        return 0.0
    e_hull = max(e_hull, 0.0)
    sharp = math.exp(-e_hull / TAU_SHARP_EV_PER_ATOM)
    soft = 1.0 / (1.0 + e_hull / TAU_SOFT_EV_PER_ATOM)
    gate = _novelty_gate(state)
    state["stability_gate"] = gate
    return (0.5 * sharp + 0.5 * soft) * gate


# Rubric v6 (training-only): duplicating a groupmate's structure slashes the
# stability payout. S.U.N. analysis showed the per-rollout objective drove
# duplication — models repeat one confident near-hull answer, which the
# offline S.U.N. metric counts as a single (or zero) discovery. Factor is
# nonzero so duplicates keep a little gradient instead of a cliff.
UNIQ_GATE_DUP_FACTOR = 0.2


def _group_keys(states) -> list[tuple | None]:
    keys: list[tuple | None] = []
    for s in states:
        struct = s.get("structure")
        if struct is None:
            keys.append(None)
            continue
        try:
            spg = int(struct.get_space_group_info()[1])
        except Exception:
            keys.append(None)
            continue
        keys.append((struct.composition.reduced_formula, spg))
    return keys


async def stability_reward_sun_gated(states, chgnet, **kwargs) -> list[float]:
    """Group-aware v6 stability: per-rollout stability × uniqueness gate.

    Same base transform + novelty gate as ``stability_reward``; additionally,
    rollouts whose (formula, space group) duplicates a groupmate's earn only
    ``UNIQ_GATE_DUP_FACTOR`` of the payout.
    """
    bases: list[float] = []
    for state in states:
        bases.append(await stability_reward(state, chgnet, **kwargs))
    keys = _group_keys(states)
    out: list[float] = []
    for i, (base, key) in enumerate(zip(bases, keys)):
        dup = key is not None and keys.count(key) > 1
        gate = UNIQ_GATE_DUP_FACTOR if dup else 1.0
        states[i]["uniq_stability_gate"] = gate
        out.append(base * gate)
    return out


# Relaxed + ensemble-agreement stability (PLaID++-aligned, anti-reward-hacking).
# Relax the submitted structure with CHGNet, score the RELAXED e_above_hull
# (the property the offline S.U.N. metric measures), and gate on MACE — a
# *held-out* MLIP — also seeing the relaxed geometry as near-hull. A geometry
# that hacks CHGNet into a fake minimum reads as high-energy under MACE
# single-point, so the gate closes. Composable with the v6 uniqueness gate.
# Relaxation depth of the REWARD path. Configurable again (2026-08-03) after
# b0329b4 hardcoded the full PLaID protocol (500 / 0.02).
#
# The argument for the deep protocol is real: the judge relaxes to fmax 0.02
# (sun_from_eval: steps=200, fmax=0.02), so a reward that stops at fmax 0.1
# after 20 steps pays on a different quantity than the one being scored.
#
# The argument against is throughput. Even with a deep client/server work list
# and TorchSim choosing the GPU-resident set dynamically, measured
# per-structure work at 500/0.02 is much higher than at 20/0.1. The deeper
# protocol must therefore be benchmarked as an end-to-end offered-load test,
# not enabled merely because a single resident set fits GPU memory.
#
# Defaults therefore restore the pre-b0329b4 protocol, which is also what
# every eval run through 2026-07-30 used, so numbers stay comparable to
# results/ and to the A/B decision. Raise these only after the mixed-structure
# load test demonstrates stable throughput and bounded queueing.
#
# NOTE: the JUDGE protocol is unaffected by these — sun_from_eval always
# relaxes at steps=200, fmax=0.02. SUN numbers stay comparable across runs
# regardless of what the reward path does.
RELAX_STEPS = int(os.environ.get("MATRL_RELAX_STEPS", "20"))
RELAX_FMAX = float(os.environ.get("MATRL_RELAX_FMAX", "0.1"))
ENS_THRESH_EV_PER_ATOM = 0.1   # metastable threshold (matches the S.U.N. metric)
ENS_SLOPE_EV_PER_ATOM = 0.05


async def _relaxed_ensemble_single(state, chgnet, mace) -> float:
    if not state.get("valid"):
        return 0.0
    res = await chgnet.relax_score(
        state["structure"], steps=RELAX_STEPS, fmax=RELAX_FMAX
    )
    relaxed = res.get("relaxed_structure")
    if relaxed is not None:
        state["structure"] = relaxed  # rest of the rubric scores the relaxed geom
    state["chgnet"] = {k: res[k] for k in (
        "formation_energy", "e_above_hull", "valid",
        "failure_kind", "error_code", "error",
    ) if k in res}
    _require_mlip_measurement(res)
    e_hull = res.get("e_above_hull", float("nan"))
    if e_hull != e_hull:
        return 0.0
    mace_res = await mace.score(state["structure"])
    mace_e_hull = mace_res.get("e_above_hull", float("nan"))
    state["mace_relaxed"] = mace_res
    if mace_e_hull != mace_e_hull:
        ens_gate = 0.5  # MACE failed: don't fully trust CHGNet alone
    else:
        # clamp the exponent: a huge MACE energy (the reward-hacking case)
        # correctly drives the gate to ~0 without overflowing math.exp.
        z = min((mace_e_hull - ENS_THRESH_EV_PER_ATOM) / ENS_SLOPE_EV_PER_ATOM, 50.0)
        ens_gate = 1.0 / (1.0 + math.exp(z))
    state["ensemble_gate"] = ens_gate
    e_hull = max(e_hull, 0.0)
    sharp = math.exp(-e_hull / TAU_SHARP_EV_PER_ATOM)
    soft = 1.0 / (1.0 + e_hull / TAU_SOFT_EV_PER_ATOM)
    nov_gate = _novelty_gate(state)
    state["stability_gate"] = nov_gate
    return (0.5 * sharp + 0.5 * soft) * nov_gate * ens_gate


async def stability_reward_relaxed_ensemble(states, chgnet, mace, **kwargs) -> list[float]:
    """v6 uniqueness gate applied on top of relaxed + MACE-ensemble stability.

    Drop-in for ``stability_reward_sun_gated`` but (a) scores the CHGNet-relaxed
    geometry and (b) multiplies by an ensemble gate requiring MACE to agree the
    relaxed structure is near-hull. Reward = relaxed CHGNet stability shaping
    × novelty gate × ensemble gate × uniqueness gate.
    """
    bases = await _settle_group_calls(
        _relaxed_ensemble_single(state, chgnet, mace) for state in states
    )
    keys = _group_keys(states)
    out: list[float] = []
    for i, (base, key) in enumerate(zip(bases, keys)):
        dup = key is not None and keys.count(key) > 1
        gate = UNIQ_GATE_DUP_FACTOR if dup else 1.0
        states[i]["uniq_stability_gate"] = gate
        out.append(base * gate)
    return out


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


# --------------------------------------------------------------------------- #
# Honest reward (2026). The DFT calibration (self-consistent QE, corrections
# confirmed to cancel) showed: (a) MACE is an unreliable second judge — it
# over-rejects real halide/oxide discoveries — so DROP the MACE ensemble gate;
# (b) the one real reward-hack DFT caught was a worse polymorph of an already-
# solved (on-hull) composition (VPt), so down-weight known-composition polymorphs;
# (c) hacking is rare, so lean toward genuine-discovery pressure (harsher
# uniqueness + a terminal S.U.N.-conjunction bonus). DFT stays the backstop
# (periodic certification via scripts/dft_calibrate.py), not a second MLIP.
HONEST_UNIQ_DUP_FACTOR = 0.05          # harsher than v6's 0.2
COMPOSITION_KNOWN_FACTOR = 0.3         # polymorph of an on-hull composition earns less


def _group_dedup_on() -> bool:
    """Plain-RL ablation knob (2026-11). MATRL_GROUP_DEDUP=0 removes every
    IN-GROUP duplicate price baked into the honest reward: the stability
    dup gate (HONEST_UNIQ_DUP_FACTOR) and sun_group_marginal_bonus's 1/k split
    of S.U.N. credit across a duplicate cluster. Pair with group_diversity = 0
    in the config to strip all within-group diversity pressure. Default on, so
    every existing config is bit-identical."""
    return os.environ.get("MATRL_GROUP_DEDUP", "1") != "0"
# Phase-1 (2026-07) measured constraint drift in both SFT students (~0.88 vs
# teacher ~0.98), and S.U.N. pressure rewards drifting off the prompted
# chemistry — the conditional-mode reward hack. Gate on the literal reading
# (prompted elements ⊆ generated; exact formula for formula prompts).
# Round 2: 0.3 → 0.0. The ST round-1 eval showed drift WORSENED under the
# soft gate (0.81 vs SFT's 0.88): keeping 30% of stability + SUN bonus on
# off-prompt chemistry still netted positive. Hard zero removes the arbitrage;
# in GRPO a zero is a clean bottom-of-group advantage signal.
CONSTRAINT_VIOLATION_FACTOR = 0.0


class RepetitionMemory:
    """Round-2 fix for the measured cross-group uniqueness hack.

    ST round 1: the in-group duplicate gate can't see across GRPO groups, and
    the policy recycled a small stable portfolio between groups (st_uncond:
    530/800 MACE-stable but 18 unique). This ring-buffer registry remembers
    the last ``size`` scored structure keys ACROSS rubric calls; a key already
    in memory earns the duplicate factor and no S.U.N. bonus. Keys reuse the
    in-group coarseness (reduced_formula, spacegroup). At 512 rollouts/step,
    4096 keys ≈ an 8-step memory.

    Known limits: per-process (multiple env workers each keep their own);
    rewards become mildly history-dependent (standard for exploration-style
    penalties; called out in writeups). Disable via MATRL_REP_MEMORY=0.
    """

    def __init__(self, size: int | None = None) -> None:
        import collections
        import threading

        self._size = size or int(os.environ.get("MATRL_REP_MEMORY_SIZE", "4096"))
        self._order: collections.deque = collections.deque()
        self._seen: set = set()
        self._lock = threading.Lock()

    def peek(self, key) -> bool:
        """Read-only membership test — for AGENT FEEDBACK, not scoring.

        Round-4 addition: the memory silently zeroed the S.U.N. bonus of
        recycled structures while the policy had no way to know it was
        recycling (r4b funnel: ~430/786 stable, ~89 unique). Tools call peek
        so the tool response can SAY "this repeats a recent proposal" —
        turning duplicate-avoidance into learnable behavior. peek never
        mutates: only scored submissions may enter the memory, otherwise a
        merely-proposed candidate would mark itself as a repeat by the time
        it is scored.
        """
        if key is None:
            return False
        with self._lock:
            return key in self._seen

    def check_and_add(self, keys) -> list[bool]:
        """For each key: True if seen recently (before this call). None keys
        are never 'seen' and never stored. Duplicate keys within one call are
        marked seen only from their second occurrence (in-group logic already
        handles same-call duplicates; we still report them for consistency)."""
        out: list[bool] = []
        with self._lock:
            for k in keys:
                if k is None:
                    out.append(False)
                    continue
                out.append(k in self._seen)
                if k not in self._seen:
                    self._seen.add(k)
                    self._order.append(k)
                    if len(self._order) > self._size:
                        self._seen.discard(self._order.popleft())
        return out


_rep_memory: RepetitionMemory | None = None


def _repetition_memory() -> RepetitionMemory | None:
    if os.environ.get("MATRL_REP_MEMORY", "1") == "0":
        return None
    global _rep_memory
    if _rep_memory is None:
        _rep_memory = RepetitionMemory()
    return _rep_memory


def _constraint_factor(state) -> float:
    """1.0 if the prompt constraint is honored (or unconditional), else the
    violation factor. Reads the row's info; stores the factor on state."""
    import json as _json

    from matrl.metrics.sun import constraint_satisfied

    info = state.get("info") or {}
    if isinstance(info, str):
        try:
            info = _json.loads(info)
        except _json.JSONDecodeError:
            info = {}
    cs = constraint_satisfied(state.get("structure"), info) if isinstance(info, dict) else None
    # Round 3: gate on the EXACT reading. Round 2 gated the literal one
    # (prompted ⊆ generated) and the policy exploited it — kept the prompted
    # elements, added extras, and did free-composition discovery on
    # conditional prompts (constraint_exact collapsed to 0.26-0.30). The
    # prompt template now says "composed only of" to match this contract.
    factor = 1.0 if (cs is None or cs["exact"]) else CONSTRAINT_VIOLATION_FACTOR
    state["constraint_factor"] = factor
    return factor


def _composition_is_known_stable(struct) -> bool:
    """True if the structure's composition is already an on-hull (stable) MP entry
    — i.e. a new polymorph of a solved composition, not a genuinely new one."""
    try:
        from matrl.evaluators.mp_convex_hull import global_hull_cache

        pd = global_hull_cache().phase_diagram(struct)
        if pd is None:
            return False
        target = struct.composition.reduced_formula
        return any(e.composition.reduced_formula == target for e in pd.stable_entries)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Round 11 (2026-11-04): two env-gated changes aimed at the HEADLINE metric
# (stable S.U.N., E_hull <= 0), both OFF by default so r9-r10 stay reproducible.
#
# Diagnosis they answer (report-results/analysis/rl_scale_diagnosis.md): across
# 4B/9B/27B, RL moved the held-out e_hull mass from 0.1-0.5 to <0.1 (+10 pp at
# every scale) and left <=0 nearly untouched (+1.5 pp), because (a) the score
# above saturates at e<=0 and the S.U.N. bonuses fire at 0.1, and (b) more
# steps on the 9B bought equflashv2-only stability (ref 18->34, held-out 14->14).
#
#   MATRL_SUN_TIER=1      S.U.N. bonuses pay 1.0 at e<=0, 0.5 at e<0.1, else 0
#                         (today: 1.0 at e<=0.1). A gradient AT the headline.
#   MATRL_MLIP2_SCORE_URL second-opinion MLIP (held-out judge, e.g. orb-mpa):
#                         single-point score of the engine-relaxed geometry; the
#                         reward uses the WORSE hull energy of the two. The policy
#                         cannot climb by finding one potential's blind spots,
#                         which is what a longer run needs to mean something.
SUN_STABLE_EV_PER_ATOM = 0.0       # the eval protocol's "stable" line
SUN_TIER_METASTABLE_CREDIT = 0.5   # credit for 0 < e_hull < ENS_THRESH under MATRL_SUN_TIER


def _sun_tier(e_hull: float) -> float:
    """Credit multiplier the S.U.N. bonuses apply for a hull energy.

    Default (no MATRL_SUN_TIER): the historical boolean, 1.0 iff
    e_hull <= ENS_THRESH_EV_PER_ATOM. With MATRL_SUN_TIER=1: 1.0 at the
    protocol's stable line, SUN_TIER_METASTABLE_CREDIT in the metastable band
    (strict <, matching the eval's `metastable < 0.1`), 0 above it.
    """
    if e_hull != e_hull:  # NaN
        return 0.0
    if os.environ.get("MATRL_SUN_TIER", "0") != "1":
        return 1.0 if e_hull <= ENS_THRESH_EV_PER_ATOM else 0.0
    if e_hull <= SUN_STABLE_EV_PER_ATOM:
        return 1.0
    if e_hull < ENS_THRESH_EV_PER_ATOM:
        return SUN_TIER_METASTABLE_CREDIT
    return 0.0


def _reward_e_hull(state) -> float:
    """Hull energy the bonuses judge: the second-opinion-adjusted value when
    ``_honest_single`` recorded one, else the reward engine's own."""
    v = state.get("e_hull_reward")
    if v is None:
        v = (state.get("chgnet") or {}).get("e_above_hull", float("nan"))
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


_SECOND_OPINION: Any = None
_SECOND_OPINION_MISSING = 0


def _second_opinion():
    """Lazily built held-out MLIP client (MATRL_MLIP2_SCORE_URL), or None.

    Shares the frozen MP hull with the reward engine, so both hull energies
    are on the same reference. Backend is verified against
    MATRL_MLIP2_EXPECT_BACKEND (default orb-mpa) so a misrouted URL fails the
    first reward instead of quietly double-counting equflashv2.
    """
    global _SECOND_OPINION
    url = os.environ.get("MATRL_MLIP2_SCORE_URL", "").strip()
    if not url:
        return None
    if _SECOND_OPINION is None:
        from matrl.evaluators.mp_convex_hull import global_hull_cache
        from matrl.evaluators.remote_mlip import RemoteMLIPEvaluator

        ev = RemoteMLIPEvaluator(
            score_url=url,
            # Never let a stray relax fall through to the ENGINE's replicas.
            relax_url=url.replace("/score", "/relax"),
            hull_cache=global_hull_cache(),
            expect_backend=os.environ.get("MATRL_MLIP2_EXPECT_BACKEND", "orb-mpa").strip() or None,
        )
        served = ev.check_backend()
        logger.info("stability second opinion: %s at %s", served, url)
        _SECOND_OPINION = ev
    return _SECOND_OPINION


async def _apply_second_opinion(state, e_hull: float, floor: float | None) -> float:
    """Return the hull energy the reward should use after the second opinion.

    max(engine, second) when both measured; the engine's value when the second
    opinion could not score the structure (logged, counted, flagged on the
    state — the rail stays up, the hack-guard lapses for that one structure);
    NaN when the second opinion is below the blow-up floor (failed measurement,
    scored 0 like an engine blow-up).
    """
    ev = _second_opinion()
    if ev is None:
        return e_hull
    global _SECOND_OPINION_MISSING
    res = await ev.score(state["structure"])
    state["mlip2"] = {k: res[k] for k in (
        "formation_energy", "e_above_hull", "valid",
        "failure_kind", "error_code", "error",
    ) if k in res}
    e2 = res.get("e_above_hull", float("nan"))
    try:
        e2 = float(e2)
    except (TypeError, ValueError):
        e2 = float("nan")
    if e2 != e2:
        _SECOND_OPINION_MISSING += 1
        state["mlip2_missing"] = True
        n = _SECOND_OPINION_MISSING
        if n in (1, 10, 100) or n % 1000 == 0:
            logger.warning(
                "second-opinion MLIP returned no hull energy (%d so far; %s: %s) — "
                "falling back to the reward engine's value for this structure",
                n, res.get("error_code"), res.get("error"),
            )
        return e_hull
    if floor is not None and e2 < floor:
        logger.warning(
            "second-opinion e_above_hull %.3f eV/atom (< floor %.3f) — scoring 0; "
            "relax/score blow-up, not a discovery", e2, floor,
        )
        state["hull_rejected_mlip2"] = e2
        return float("nan")
    state["e_hull_components"] = {"engine": float(e_hull), "second": e2}
    return max(e_hull, e2)


async def _honest_single(state, chgnet, use_composition_novelty: bool) -> float:
    if not state.get("valid"):
        return 0.0
    res = await chgnet.relax_score(
        state["structure"], steps=RELAX_STEPS, fmax=RELAX_FMAX
    )
    relaxed = res.get("relaxed_structure")
    if relaxed is not None:
        state["structure"] = relaxed  # score the relaxed geometry (the S.U.N. property)
    state["chgnet"] = {k: res[k] for k in (
        "formation_energy", "e_above_hull", "valid",
        "failure_kind", "error_code", "error",
    ) if k in res}
    _require_mlip_measurement(res)
    e_hull = res.get("e_above_hull", float("nan"))
    if e_hull != e_hull:
        return 0.0
    # Round 10: reject physically impossible hull energies instead of clamping
    # them to the BEST possible score. `max(e_hull, 0.0)` below treats any
    # negative value as perfectly on-hull, so an equflashv2 relaxation blow-up
    # earns the maximum stability reward. Measured on the 27B eval (2026-09-21):
    # readings down to -10.6 eV/atom (mt_id) and -30.9 (mt_ood) — 0.4% and 1.0%
    # of episodes, but ALL THREE of mt_id's worst cases tie for the single
    # highest reward in the track (6.21, stability 0.989), i.e. the artifact
    # owns the top of the reward distribution, which is exactly where GRPO's
    # group-relative advantage concentrates. The policy is not fooled — the top
    # rollout's own closing message calls it "likely ... an ML artifact" and
    # submits it anyway over a plausible candidate at +0.30.
    # Held-out judges rejected all three, so the published SUN numbers are
    # clean; this only removes the training-time incentive.
    # A blow-up is a FAILED MEASUREMENT, so return 0.0 rather than routing it
    # through _require_mlip_measurement: that promotes infrastructure failures
    # and would drop the whole GRPO group for what is a per-structure result.
    floor_raw = os.environ.get("MATRL_HULL_FLOOR", "-1.0")
    floor: float | None = None
    if floor_raw.strip():
        try:
            floor = float(floor_raw)
        except ValueError:
            floor = -1.0
        if e_hull < floor:
            logger.warning(
                "implausible e_above_hull %.3f eV/atom (< floor %.3f) — scoring 0; "
                "relax blow-up, not a discovery", e_hull, floor,
            )
            state["hull_rejected"] = float(e_hull)
            return 0.0
    # Round 11: held-out second opinion on the relaxed geometry (no-op unless
    # MATRL_MLIP2_SCORE_URL is set). The bonuses below read e_hull_reward.
    e_hull = await _apply_second_opinion(state, e_hull, floor)
    if e_hull != e_hull:
        return 0.0
    state["e_hull_reward"] = float(e_hull)
    e_hull = max(e_hull, 0.0)
    sharp = math.exp(-e_hull / TAU_SHARP_EV_PER_ATOM)
    soft = 1.0 / (1.0 + e_hull / TAU_SOFT_EV_PER_ATOM)
    nov_gate = _novelty_gate(state)
    state["stability_gate"] = nov_gate
    comp_factor = 1.0
    if use_composition_novelty and _composition_is_known_stable(state["structure"]):
        comp_factor = COMPOSITION_KNOWN_FACTOR
    state["composition_known_factor"] = comp_factor
    return (0.5 * sharp + 0.5 * soft) * nov_gate * comp_factor * _constraint_factor(state)


async def stability_reward_honest(states, chgnet, **kwargs) -> list[float]:
    """Honest stability: relaxed CHGNet score × novelty × composition-novelty ×
    harsher uniqueness. NO MACE gate (DFT-shown unreliable). ``composition_novelty``
    is on by default; set env MATRL_COMPOSITION_NOVELTY=0 to ablate it (it is the
    one n=1-motivated piece of the design)."""
    use_cn = os.environ.get("MATRL_COMPOSITION_NOVELTY", "1") != "0"
    # Settle instead of fail-fast gather: a deterministic error in one
    # structure must not abandon the other MLIP calls sharing its GRPO group.
    bases = await _settle_group_calls(
        _honest_single(s, chgnet, use_cn) for s in states
    )
    keys = _group_keys(states)
    memory = _repetition_memory()
    # check_and_add still runs when the GATE is off: the memory must stay
    # populated so propose_structure's `peek` can keep telling the agent
    # in-episode that it is repeating itself (MATRL_DUP_FEEDBACK, round 4).
    # That feedback is what makes duplicate-avoidance learnable rather than
    # merely punished, and it is independent of how repeats are scored.
    rep_hits = memory.check_and_add(keys) if memory else [False] * len(keys)
    n_hits = sum(rep_hits)
    if n_hits:
        logger.info("repetition memory: %d/%d structures seen recently", n_hits, len(keys))
    # Round 10: MATRL_REP_MEMORY_GATE=0 stops CROSS-group repeats from gating
    # stability, because global_diversity_reward now prices them properly.
    # Measured, the ring-buffer gate is worse on every axis: a flat 0.05 cliff
    # (no GRPO gradient once a whole group repeats) vs marginal 1/(1+k);
    # per-process across 8 env workers vs a shared registry; a ~8-step ring
    # buffer vs whole-run history. Leaving both on penalised a cross-group
    # repeat THREE times (this gate, the sun freshness check, and the new
    # marginal term) and pushed diversity's share of the reward past
    # stability's -- so this REPLACES rather than stacks.
    # IN-GROUP duplicates keep the gate: that is the 0.3%-of-pairs case, it is
    # cheap, and group_diversity already prices it.
    gate_on = os.environ.get("MATRL_REP_MEMORY_GATE", "1") != "0"
    dedup_on = _group_dedup_on()
    out: list[float] = []
    for i, (base, key) in enumerate(zip(bases, keys)):
        dup = key is not None and keys.count(key) > 1 and dedup_on
        cross = rep_hits[i] if gate_on else False
        gate = HONEST_UNIQ_DUP_FACTOR if (dup or cross) else 1.0
        states[i]["uniq_stability_gate"] = gate
        # `repetition_hit` drives the `fresh` check in sun_conjunction_bonus and
        # sun_group_marginal_bonus. Under the replacement it must not zero those
        # too, or the cross-group repeat is still double-priced.
        states[i]["repetition_hit"] = bool(rep_hits[i]) if gate_on else False
        states[i]["repetition_seen"] = bool(rep_hits[i])  # observability, unused in scoring
        out.append(base * gate)
    return out


async def sun_conjunction_bonus(states, **kwargs) -> list[float]:
    """Terminal bonus rewarding the actual metric: fires only when a submission is
    simultaneously Stable (relaxed e_hull <= threshold) AND Novel AND Unique in its
    group — the S.U.N. conjunction, not its additive parts. Scaled by the
    composition-novelty factor so known-composition polymorphs earn a reduced bonus.
    Runs after stability (sets state['chgnet']) and novelty (sets state['novelty'])."""
    keys = _group_keys(states)
    out: list[float] = []
    for i, state in enumerate(states):
        # Round 11: tiered credit on the second-opinion-adjusted hull energy
        # (both default to the historical e<=0.1 boolean on the engine value).
        tier = _sun_tier(_reward_e_hull(state))
        novel = _novelty_gate(state) >= 0.5
        key = keys[i]
        unique = key is not None and keys.count(key) == 1
        # Round 2: a structure recycled from recent groups (repetition memory,
        # set by stability) is not a fresh discovery — no terminal bonus.
        fresh = not state.get("repetition_hit", False)
        bonus = tier if (novel and unique and fresh) else 0.0
        # Constraint-gated like the stability term: an off-prompt discovery
        # must not collect the terminal bonus (state factor set by stability;
        # recompute if stability didn't run on this state).
        cf = state.get("constraint_factor")
        if cf is None and state.get("structure") is not None:
            cf = _constraint_factor(state)
        constraint_scale = 1.0 if cf is None else cf
        out.append(
            bonus
            * state.get("composition_known_factor", 1.0)
            * constraint_scale
        )
    return out


async def sun_group_marginal_bonus(states, **kwargs) -> list[float]:
    """Marginal-credit S.U.N. bonus: the group's summed reward EQUALS its
    distinct-S.U.N. count, the quantity the offline metric reports.

    Round-4 motivation: the r4b funnel showed ~430/786 stable but only ~89
    unique — duplication, not stability, is where discoveries die. Two defects
    in ``sun_conjunction_bonus`` blunt the gradient against that:

    1. It pays 0 to EVERY rollout whose S.U.N. structure duplicates a
       groupmate's. The metric counts that structure once, not zero, so group
       reward diverges from the metric exactly in the failure mode we are
       trying to train away. Worse, under GRPO a group that all found the
       *same* S.U.N. structure gets uniform 0 -> zero advantage -> no gradient,
       even though one deviating rollout would have doubled the group's
       distinct count.
    2. Its uniqueness key is (formula, spacegroup) while the metric uses
       StructureMatcher — polymorph-adjacent duplicates slip the key.

    Here: cluster the group's submissions with the PLaID StructureMatcher,
    decide S.U.N. per cluster, and pay each member of a S.U.N. cluster 1/k
    (k = cluster size), scaled by the same composition-novelty / constraint /
    freshness factors as the old bonus. A rollout that deviates from a
    duplicated cluster to a NEW S.U.N. structure raises the group total by
    (1 - 1/k) + its own 1 — the marginal value of being different, which is
    the gradient the 0/0 cliff could not express.

    Enable via rubric_weight_overrides = { sun_marginal = 1.0, sun_bonus = 0 }.
    """
    from matrl.rubrics.diversity import _PLAID_MATCHER

    n = len(states)
    structs = [s.get("structure") for s in states]

    # Union-find over pairwise StructureMatcher fits (n<=8 per group -> <=28 fits).
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        if structs[i] is None:
            continue
        for j in range(i + 1, n):
            if structs[j] is None or find(i) == find(j):
                continue
            try:
                if _PLAID_MATCHER.fit(structs[i], structs[j]):
                    parent[find(j)] = find(i)
            except Exception:  # noqa: BLE001 — a failed match is "not a duplicate"
                continue

    cluster_size: dict[int, int] = {}
    for i in range(n):
        if structs[i] is not None:
            r = find(i)
            cluster_size[r] = cluster_size.get(r, 0) + 1

    out: list[float] = []
    for i, state in enumerate(states):
        if structs[i] is None:
            out.append(0.0)
            continue
        # Round 11: tiered credit on the second-opinion-adjusted hull energy
        # (both default to the historical e<=0.1 boolean on the engine value).
        tier = _sun_tier(_reward_e_hull(state))
        novel = _novelty_gate(state) >= 0.5
        fresh = not state.get("repetition_hit", False)
        if tier == 0.0 or not (novel and fresh):
            out.append(0.0)
            continue
        k = cluster_size[find(i)] if _group_dedup_on() else 1
        cf = state.get("constraint_factor")
        if cf is None:
            cf = _constraint_factor(state)
        constraint_scale = 1.0 if cf is None else cf
        out.append(
            (tier / k)
            * state.get("composition_known_factor", 1.0)
            * constraint_scale
        )
    return out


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
