"""Rubric unit tests (mocks; no GPU)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.rubrics import stability as stab
from matrl.rubrics.builder import MatRLRubric
from matrl.rubrics.diversity import group_diversity_reward
from matrl.rubrics.multiturn import efficiency_reward, submission_reward
from matrl.wyckoff.parse import is_charge_balanced
from matrl.wyckoff.serialize import structure_to_wyckoff_text


def _na_cl() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


def test_charge_balance_na_cl():
    assert is_charge_balanced(_na_cl())


def test_charge_balance_unphysical_rare_earth_mix():
    # Deliberately odd stoichiometry unlikely to get balanced BV assignment
    s = Structure(Lattice.cubic(4.0), ["La", "O"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    # Not asserting False universally — only that the helper runs without crash
    _ = is_charge_balanced(s)


@pytest.mark.asyncio
async def test_group_uniqueness_keys():
    a = _na_cl()
    states = [
        {"structure": a},
        {"structure": a},
        {"structure": a.copy()},
        {"structure": a},
    ]
    out = await stab.group_uniqueness(states)
    assert out == [0.0, 0.0, 0.0, 0.0]


@pytest.mark.asyncio
async def test_group_diversity_one_unique():
    a = _na_cl()
    b = Structure.from_spacegroup(
        225, Lattice.cubic(6.0), ["K", "Br"], [[0, 0, 0], [0.5, 0, 0]]
    )
    states = [{"structure": a}, {"structure": a}, {"structure": b}, {"structure": a}]
    out = await group_diversity_reward(states)
    assert out[2] == 0.5
    assert out[0] == 0.0


@pytest.mark.asyncio
async def test_group_diversity_duplicates_zero():
    a = _na_cl()
    states = [{"structure": a}, {"structure": a}]
    out = await group_diversity_reward(states)
    assert out == [0.0, 0.0]


@pytest.mark.asyncio
async def test_group_uniqueness_one_unique():
    a = _na_cl()
    b = Structure.from_spacegroup(
        225, Lattice.cubic(6.0), ["K", "Br"], [[0, 0, 0], [0.5, 0, 0]]
    )
    states = [{"structure": a}, {"structure": a}, {"structure": b}, {"structure": a}]
    out = await stab.group_uniqueness(states)
    assert out[2] == 0.2
    assert out[0] == 0.0


@pytest.mark.asyncio
async def test_validity_and_stability_with_mocks():
    class P:
        def parse_answer(self, completion):
            return structure_to_wyckoff_text(_na_cl())

    class Chg:
        async def score(self, structure):
            return {"formation_energy": -1.0, "e_above_hull": 0.0, "valid": True}

    parser = P()
    completion = [{"role": "assistant", "content": "<structure>x</structure>"}]
    state: dict[str, Any] = {}
    v = await stab.validity_reward(parser, completion, state)
    assert v == 1.0
    assert state.get("valid") is True
    chg = Chg()
    r = await stab.stability_reward(state, chgnet=chg)
    assert r > 0.99


@pytest.mark.asyncio
async def test_unsupported_reward_backend_element_gets_zero_reward():
    class UnsupportedBackend:
        async def relax_score(self, structure, **kwargs):
            return {
                "formation_energy": float("nan"),
                "e_above_hull": float("nan"),
                "valid": False,
                "relaxed_structure": structure,
                "failure_kind": "invalid_structure",
                "error_code": "unsupported_element",
                "error": "unsupported element Z=[92] (backend supports Z<=89)",
            }

    state = {
        "valid": True,
        "structure": _na_cl(),
        "novelty": {"max_sim": 0.0},
    }
    reward = await stab._honest_single(
        state, UnsupportedBackend(), use_composition_novelty=False
    )

    assert reward == 0.0
    assert state["chgnet"]["error_code"] == "unsupported_element"


@pytest.mark.asyncio
async def test_reward_does_not_translate_infrastructure_failure_to_zero():
    class FailedBackend:
        async def relax_score(self, structure, **kwargs):
            return {
                "formation_energy": float("nan"),
                "e_above_hull": float("nan"),
                "valid": False,
                "relaxed_structure": structure,
                "failure_kind": "infrastructure",
                "error_code": "relax_failed",
                "error": "connection refused after retries",
            }

    state = {
        "valid": True,
        "structure": _na_cl(),
        "novelty": {"max_sim": 0.0},
    }
    import verifiers as vf

    with pytest.raises(vf.InfraError, match="infrastructure failure"):
        await stab._honest_single(
            state, FailedBackend(), use_composition_novelty=False
        )


@pytest.mark.asyncio
async def test_honest_group_settles_siblings_before_raising_infrastructure():
    import asyncio
    import verifiers as vf

    completed = []

    class MixedBackend:
        def __init__(self):
            self.calls = 0

        async def relax_score(self, structure, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "formation_energy": float("nan"),
                    "e_above_hull": float("nan"),
                    "valid": False,
                    "relaxed_structure": structure,
                    "failure_kind": "infrastructure",
                    "error_code": "worker_failed",
                    "error": "server unavailable after replay",
                }
            await asyncio.sleep(0.01)
            completed.append(structure)
            return {
                "formation_energy": -1.0,
                "e_above_hull": 0.0,
                "valid": True,
                "relaxed_structure": structure,
            }

    states = [
        {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}},
        {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}},
    ]

    with pytest.raises(vf.InfraError, match="infrastructure failure"):
        await stab.stability_reward_honest(states, MixedBackend())

    assert len(completed) == 1
    assert states[1]["chgnet"]["valid"] is True


@pytest.mark.asyncio
async def test_honest_group_keeps_sibling_reward_for_structure_error():
    class MixedBackend:
        def __init__(self):
            self.calls = 0

        async def relax_score(self, structure, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return {
                    "formation_energy": float("nan"),
                    "e_above_hull": float("nan"),
                    "valid": False,
                    "relaxed_structure": structure,
                    "failure_kind": "structure_error",
                    "error_code": "relax_failed",
                    "error": "model rejected this structure",
                }
            return {
                "formation_energy": -1.0,
                "e_above_hull": 0.0,
                "valid": True,
                "relaxed_structure": structure,
            }

    states = [
        {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}},
        {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}},
    ]

    rewards = await stab.stability_reward_honest(states, MixedBackend())

    assert rewards[0] == 0.0
    assert rewards[1] > 0.0


@pytest.mark.asyncio
async def test_rubric_promotes_swallowed_mlip_outage_to_error_group():
    import verifiers as vf

    async def failed_group_reward(states):
        states[0]["chgnet"] = {
            "failure_kind": "infrastructure",
            "error_code": "relax_failed",
            "error": "server unavailable after replay",
        }
        # This is the behavior under review: base Rubric catches the exception
        # and assigns [0.0] * len(states). MatRLRubric must promote the state
        # metadata after that catch instead of returning fabricated rewards.
        raise vf.InfraError("MLIP infrastructure failure")

    rubric = MatRLRubric(funcs=[failed_group_reward], weights=[1.0])
    states = [
        {
            "prompt": [],
            "completion": [],
            "answer": "",
            "trajectory": [],
        }
        for _ in range(2)
    ]

    with pytest.raises(vf.InfraError, match="after request replay"):
        await rubric.score_group(states)


# ---------------------------------------------------------------------------
# Rubric v4: stability payout is gated on novelty (anti-rediscovery).
# ---------------------------------------------------------------------------


class _ChgOnHull:
    async def score(self, structure):
        return {"formation_energy": -1.0, "e_above_hull": 0.0, "valid": True}


@pytest.mark.asyncio
async def test_stability_gated_on_novelty():
    # Rediscovery of a known MP entry (sim 0.9 -> novelty 0.1): gate ~closed.
    s1 = {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.9}}
    r1 = await stab.stability_reward(s1, chgnet=_ChgOnHull())
    assert r1 < 0.02
    assert 0.0 < s1["stability_gate"] < 0.02

    # Novel structure (sim 0.0 -> novelty 1.0): gate ~open.
    s2 = {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}}
    r2 = await stab.stability_reward(s2, chgnet=_ChgOnHull())
    assert r2 > 0.95


@pytest.mark.asyncio
async def test_stability_sun_gated_group():
    # Two duplicates + one distinct structure: dups pay UNIQ_GATE_DUP_FACTOR.
    a = _na_cl()
    b = Structure.from_spacegroup(
        225, Lattice.cubic(6.6), ["K", "Br"], [[0, 0, 0], [0.5, 0, 0]]
    )
    states = [
        {"valid": True, "structure": a, "novelty": {"max_sim": 0.0}},
        {"valid": True, "structure": a.copy(), "novelty": {"max_sim": 0.0}},
        {"valid": True, "structure": b, "novelty": {"max_sim": 0.0}},
    ]
    out = await stab.stability_reward_sun_gated(states, chgnet=_ChgOnHull())
    assert out[2] > 0.95  # unique: full payout
    assert out[0] == pytest.approx(out[2] * stab.UNIQ_GATE_DUP_FACTOR, rel=1e-6)
    assert out[1] == pytest.approx(out[0], rel=1e-6)
    assert states[0]["uniq_stability_gate"] == stab.UNIQ_GATE_DUP_FACTOR
    assert states[2]["uniq_stability_gate"] == 1.0


@pytest.mark.asyncio
async def test_stability_gate_open_without_novelty():
    # Standalone use (e.g. filter_sft_traces.py scores stability before
    # novelty): missing state["novelty"] must keep the ungated behavior.
    s = {"valid": True, "structure": _na_cl()}
    r = await stab.stability_reward(s, chgnet=_ChgOnHull())
    assert r > 0.99
    assert s["stability_gate"] == 1.0


# ---------------------------------------------------------------------------
# Unified rubric: single-turn branches of submission_reward / efficiency_reward.
# ---------------------------------------------------------------------------


class _ParseOK:
    def parse_answer(self, completion):
        return structure_to_wyckoff_text(_na_cl())


class _ParseEmpty:
    def parse_answer(self, completion):
        return None


class _ParseGarbage:
    def parse_answer(self, completion):
        return "not a wyckoff text"


_COMPLETION = [{"role": "assistant", "content": "<structure>x</structure>"}]


@pytest.mark.asyncio
async def test_submission_reward_single_turn_parseable():
    state: dict[str, Any] = {}
    r = await submission_reward(state, parser=_ParseOK(), completion=_COMPLETION)
    assert r == 1.0
    assert state.get("submitted") is True
    # Structure population is left to validity_reward (full checks live there).
    assert "structure" not in state


@pytest.mark.asyncio
async def test_submission_reward_single_turn_unparseable():
    for parser in (_ParseEmpty(), _ParseGarbage()):
        state: dict[str, Any] = {}
        r = await submission_reward(state, parser=parser, completion=_COMPLETION)
        assert r == -0.5
        assert "submitted" not in state


@pytest.mark.asyncio
async def test_efficiency_reward_single_turn():
    # Viable one-shot answer, no evaluation budget: full bonus.
    s1 = {"submitted": True, "chgnet": {"e_above_hull": 0.02}}
    assert await efficiency_reward(s1) == 1.0

    # Unviable (>0.1): no bonus.
    s2 = {"submitted": True, "chgnet": {"e_above_hull": 0.5}}
    assert await efficiency_reward(s2) == 0.0

    # Not submitted (unparseable completion): no bonus.
    s3 = {"chgnet": {"e_above_hull": 0.02}}
    assert await efficiency_reward(s3) == 0.0

    # Submitted but CHGNet never scored (invalid structure): no bonus.
    s4 = {"submitted": True}
    assert await efficiency_reward(s4) == 0.0


@pytest.mark.asyncio
async def test_mace_consistency_penalty(monkeypatch):
    class Chg:
        async def score(self, structure):
            return {"formation_energy": 0.0, "e_above_hull": 0.0, "valid": True}

    class Mac:
        async def score(self, structure):
            return {"formation_energy": 0.51}

    state = {"valid": True, "structure": _na_cl(), "chgnet": {"formation_energy": 0.0}}
    pen = await stab.mace_consistency(state, mace=Mac())
    assert pen == -1.0


# ---------------------------------------------------------------------------
# Round 11: tiered S.U.N. credit and the held-out second opinion (both env-gated).


def test_sun_tier_default_is_the_historical_boolean(monkeypatch):
    monkeypatch.delenv("MATRL_SUN_TIER", raising=False)
    assert stab._sun_tier(-0.05) == 1.0
    assert stab._sun_tier(0.0) == 1.0
    assert stab._sun_tier(0.05) == 1.0
    assert stab._sun_tier(0.1) == 1.0          # historical `<=`
    assert stab._sun_tier(0.11) == 0.0
    assert stab._sun_tier(float("nan")) == 0.0


def test_sun_tier_pays_full_at_hull_and_half_in_metastable_band(monkeypatch):
    monkeypatch.setenv("MATRL_SUN_TIER", "1")
    assert stab._sun_tier(-0.05) == 1.0
    assert stab._sun_tier(0.0) == 1.0
    assert stab._sun_tier(0.05) == 0.5
    assert stab._sun_tier(0.1) == 0.0          # strict `<`, like the eval's metastable
    assert stab._sun_tier(0.3) == 0.0


@pytest.mark.asyncio
async def test_honest_single_rewards_the_worse_of_two_hull_energies(monkeypatch):
    class Engine:
        async def relax_score(self, structure, **kwargs):
            return {"formation_energy": -1.0, "e_above_hull": 0.0, "valid": True,
                    "relaxed_structure": structure}

    class Second:
        async def score(self, structure):
            return {"formation_energy": -0.5, "e_above_hull": 0.08, "valid": True}

    monkeypatch.setattr(stab, "_second_opinion", lambda: Second())
    state = {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}}
    reward = await stab._honest_single(state, Engine(), False)
    assert state["e_hull_reward"] == pytest.approx(0.08)
    assert state["e_hull_components"] == {"engine": 0.0, "second": pytest.approx(0.08)}
    assert state["chgnet"]["e_above_hull"] == 0.0            # engine's own reading kept
    expected = 0.5 * math.exp(-0.08 / stab.TAU_SHARP_EV_PER_ATOM) + 0.5 / (1 + 0.08 / stab.TAU_SOFT_EV_PER_ATOM)
    assert reward == pytest.approx(expected * stab._novelty_gate(state), rel=1e-6)


@pytest.mark.asyncio
async def test_honest_single_falls_back_to_engine_when_second_opinion_cannot_score(monkeypatch):
    class Engine:
        async def relax_score(self, structure, **kwargs):
            return {"formation_energy": -1.0, "e_above_hull": 0.02, "valid": True,
                    "relaxed_structure": structure}

    class Second:
        async def score(self, structure):
            return {"e_above_hull": float("nan"), "valid": False,
                    "failure_kind": "invalid_structure", "error_code": "unsupported_element"}

    monkeypatch.setattr(stab, "_second_opinion", lambda: Second())
    state = {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}}
    await stab._honest_single(state, Engine(), False)
    assert state["mlip2_missing"] is True
    assert state["e_hull_reward"] == pytest.approx(0.02)


@pytest.mark.asyncio
async def test_honest_single_scores_zero_when_second_opinion_blows_up(monkeypatch):
    class Engine:
        async def relax_score(self, structure, **kwargs):
            return {"formation_energy": -1.0, "e_above_hull": 0.0, "valid": True,
                    "relaxed_structure": structure}

    class Second:
        async def score(self, structure):
            return {"e_above_hull": -12.0, "valid": True}

    monkeypatch.setattr(stab, "_second_opinion", lambda: Second())
    monkeypatch.setenv("MATRL_HULL_FLOOR", "-1.0")
    state = {"valid": True, "structure": _na_cl(), "novelty": {"max_sim": 0.0}}
    assert await stab._honest_single(state, Engine(), False) == 0.0
    assert state["hull_rejected_mlip2"] == -12.0


@pytest.mark.asyncio
async def test_marginal_bonus_uses_tier_on_reward_hull_energy(monkeypatch):
    monkeypatch.setenv("MATRL_SUN_TIER", "1")
    s1 = {"structure": _na_cl(), "chgnet": {"e_above_hull": 0.0}, "e_hull_reward": 0.0,
          "novelty": {"max_sim": 0.0}}
    s2 = {"structure": _na_cl(), "chgnet": {"e_above_hull": 0.0}, "e_hull_reward": 0.06,
          "novelty": {"max_sim": 0.0}}
    # Same structure twice -> one cluster of k=2: credit tier/k each.
    out = await stab.sun_group_marginal_bonus([s1, s2])
    assert out[0] == pytest.approx(1.0 / 2)
    assert out[1] == pytest.approx(0.5 / 2)
    monkeypatch.delenv("MATRL_SUN_TIER")
    out = await stab.sun_group_marginal_bonus([s1, s2])
    assert out == [pytest.approx(0.5), pytest.approx(0.5)]   # r9 behaviour: both "stable", 1/k
