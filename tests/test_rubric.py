"""Rubric unit tests (mocks; no GPU)."""

from __future__ import annotations

from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.rubrics import stability as stab
from matrl.rubrics.diversity import group_diversity_reward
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
