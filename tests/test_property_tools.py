from __future__ import annotations

from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.tools.properties import make_band_gap_tool, make_bulk_modulus_tool


class _Evaluator:
    def __init__(self, result: dict[str, float]):
        self.result = result
        self.structures: list[Structure] = []

    async def score(self, structure: Structure) -> dict[str, float]:
        self.structures.append(structure)
        return self.result


def _structure(a: float = 5.0) -> Structure:
    return Structure(Lattice.cubic(a), ["Si"], [[0, 0, 0]])


@pytest.mark.asyncio
async def test_band_gap_uses_relaxed_structure_and_records_result():
    proposed = _structure(5.0)
    relaxed = _structure(5.1)
    evaluator = _Evaluator({"band_gap_ev": 1.23})
    tool = make_band_gap_tool(evaluator=evaluator, budget=1)
    state: dict[str, Any] = {
        "candidates": {
            "c0": {
                "valid": True,
                "structure": proposed,
                "relaxed_structure": relaxed,
            }
        }
    }

    result = await tool("c0", state=state)

    assert result == {
        "candidate_id": "c0",
        "band_gap_ev": 1.23,
        "structure": "relaxed",
        "calls_remaining": 0,
    }
    assert evaluator.structures == [relaxed]
    assert state["properties"]["c0"]["band_gap_ev"] == 1.23
    assert "error" in await tool("c0", state=state)


@pytest.mark.asyncio
async def test_bulk_modulus_failure_does_not_consume_budget():
    class _Failing:
        async def score(self, structure: Structure) -> dict[str, float]:
            raise RuntimeError("bad cell")

    tool = make_bulk_modulus_tool(evaluator=_Failing(), budget=1)
    state: dict[str, Any] = {
        "candidates": {"c0": {"valid": True, "structure": _structure()}}
    }

    result = await tool("c0", state=state)

    assert result["error"] == "bulk_modulus prediction failed: bad cell"
    assert result["calls_remaining"] == 1
    assert state.get("bulk_modulus_used", 0) == 0


@pytest.mark.asyncio
async def test_property_tool_rejects_unknown_candidate():
    tool = make_band_gap_tool(evaluator=_Evaluator({"band_gap_ev": 1.0}))
    result = await tool("missing", state={})
    assert result["error"] == "unknown candidate_id 'missing'"
