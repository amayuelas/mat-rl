"""Tests for substitute_element tool."""

from __future__ import annotations

from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.tools.propose import make_propose_tool
from matrl.tools.substitute import make_substitute_tool
from matrl.wyckoff.serialize import structure_to_wyckoff_text


def _na_cl() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


@pytest.mark.asyncio
async def test_substitute_unknown_candidate():
    sub = make_substitute_tool()
    out = await sub("c99", 0, "K", state={"candidates": {}})
    assert out["valid"] is False
    assert "unknown" in (out.get("reason") or "")


@pytest.mark.asyncio
async def test_substitute_valid_site():
    propose = make_propose_tool()
    sub = make_substitute_tool()
    state: dict[str, Any] = {"candidates": {}}
    wyckoff = structure_to_wyckoff_text(_na_cl())
    r = await propose(wyckoff, state=state)
    cid = r["candidate_id"]
    # Replace Na (site 0) with K — still charge balanced for rock-salt-like.
    out = await sub(cid, 0, "K", state=state)
    assert out["valid"] is True
    assert "K" in (out.get("composition") or "")


@pytest.mark.asyncio
async def test_substitute_invalidates_structure_dependent_evidence():
    propose = make_propose_tool()
    sub = make_substitute_tool()
    state: dict[str, Any] = {
        "candidates": {},
        "evaluations": {},
        "properties": {},
        "best_evaluated": None,
    }
    r = await propose(structure_to_wyckoff_text(_na_cl()), state=state)
    cid = r["candidate_id"]
    cand = state["candidates"][cid]
    cand.update(
        {
            "relaxed_structure": cand["structure"].copy(),
            "properties": {"band_gap_ev": 2.1},
            "max_similarity_to_known": 0.9,
            "nearest_known": "mp-test",
        }
    )
    state["evaluations"][cid] = {"e_above_hull": 0.02}
    state["properties"][cid] = {"band_gap_ev": 2.1}
    state["best_evaluated"] = cid

    out = await sub(cid, 0, "K", state=state)

    assert out["valid"] is True
    assert "relaxed_structure" not in cand
    assert "properties" not in cand
    assert "max_similarity_to_known" not in cand
    assert "nearest_known" not in cand
    assert cid not in state["evaluations"]
    assert cid not in state["properties"]
    assert state["best_evaluated"] is None


@pytest.mark.asyncio
async def test_substitute_reselects_best_remaining_evaluation():
    propose = make_propose_tool()
    sub = make_substitute_tool()
    state: dict[str, Any] = {
        "candidates": {},
        "evaluations": {},
        "properties": {},
        "best_evaluated": None,
    }
    wyckoff = structure_to_wyckoff_text(_na_cl())
    c0 = (await propose(wyckoff, state=state))["candidate_id"]
    c1 = (await propose(wyckoff, state=state))["candidate_id"]
    c2 = (await propose(wyckoff, state=state))["candidate_id"]
    state["evaluations"].update(
        {
            c0: {"e_above_hull": 0.01},
            c1: {"e_above_hull": 0.03},
            c2: {"e_above_hull": float("nan")},
        }
    )
    state["best_evaluated"] = c0

    await sub(c0, 0, "K", state=state)

    assert state["best_evaluated"] == c1


@pytest.mark.asyncio
async def test_substitute_bad_site_index():
    propose = make_propose_tool()
    sub = make_substitute_tool()
    state: dict[str, Any] = {"candidates": {}}
    wyckoff = structure_to_wyckoff_text(_na_cl())
    r = await propose(wyckoff, state=state)
    out = await sub(r["candidate_id"], 999, "K", state=state)
    assert out["valid"] is False
