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
async def test_substitute_bad_site_index():
    propose = make_propose_tool()
    sub = make_substitute_tool()
    state: dict[str, Any] = {"candidates": {}}
    wyckoff = structure_to_wyckoff_text(_na_cl())
    r = await propose(wyckoff, state=state)
    out = await sub(r["candidate_id"], 999, "K", state=state)
    assert out["valid"] is False
