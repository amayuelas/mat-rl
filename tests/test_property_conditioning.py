"""Property-conditioned prompts (band-gap targets) — data, gate, and reward.

PLaID++-style conditioning mapped onto this repo: the condition is a sentence
in the prompt, the target is the source row's own MP PBE gap (so a real
structure achieving it exists), and the grader is the same served band-gap
head the multi-turn agent can query via predict_band_gap.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.data.targets import (
    DEFAULT_BAND_GAP_TOL_EV,
    bulk_modulus_tolerance_gpa,
    load_bulk_targets,
    make_row,
)
from matrl.metrics.sun import constraint_satisfied
from matrl.rubrics.properties import (
    band_gap_target_reward,
    bulk_modulus_target_reward,
)


def _na_cl() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


# ---------------------------------------------------------------------------
# Dataset rows
# ---------------------------------------------------------------------------


def test_band_gap_row_prompt_and_info():
    row = make_row(_na_cl(), mode="band_gap", split_source="mp20_test", band_gap=5.0)

    assert row is not None
    prompt = row["prompt"][0]["content"]
    assert "band gap near 5.00 eV" in prompt
    assert "+/-0.20 eV" in prompt
    info = json.loads(row["info"])
    assert info["target_type"] == "band_gap"
    assert info["target_band_gap"] == 5.0
    assert info["band_gap_tolerance"] == DEFAULT_BAND_GAP_TOL_EV
    # Composition must be FREE: no constraint keys, only provenance.
    assert "formula" not in info and "elements" not in info
    assert info["source_formula"] == "NaCl"
    # The source structure is the reference answer, like formula mode.
    assert row["answer"]


def test_band_gap_row_requires_a_target():
    assert make_row(_na_cl(), mode="band_gap", split_source="s", band_gap=None) is None


def test_band_gap_rows_pass_the_composition_constraint_gate():
    """constraint_satisfied must return None (nothing to satisfy), so the
    stability reward's constraint factor stays 1.0 on property rows."""
    row = make_row(_na_cl(), mode="band_gap", split_source="s", band_gap=1.0)
    info = json.loads(row["info"])

    assert constraint_satisfied(_na_cl(), info) is None


def test_bulk_modulus_row_prompt_info_and_relative_tolerance():
    row = make_row(
        _na_cl(), mode="bulk_modulus", split_source="mp20_test",
        bulk_modulus=250.0, bulk_modulus_scale="equflashv2",
    )

    assert row is not None
    prompt = row["prompt"][0]["content"]
    assert "bulk modulus near 250 GPa" in prompt
    assert "+/-25 GPa" in prompt  # 10% relative window
    info = json.loads(row["info"])
    assert info["target_type"] == "bulk_modulus"
    assert info["target_bulk_modulus_gpa"] == 250.0
    assert info["bulk_modulus_tolerance_gpa"] == 25.0
    assert info["k_scale"] == "equflashv2"
    assert "formula" not in info and "elements" not in info
    # A soft target keeps the 5 GPa floor instead of a 2 GPa window.
    assert bulk_modulus_tolerance_gpa(20.0) == 5.0
    # Composition is free -> the constraint gate has nothing to check.
    assert constraint_satisfied(_na_cl(), info) is None


def test_bulk_modulus_row_requires_a_target():
    assert (
        make_row(_na_cl(), mode="bulk_modulus", split_source="s", bulk_modulus=None)
        is None
    )


def test_load_bulk_targets_reads_the_enrichment_table(tmp_path):
    import pandas as pd

    table = tmp_path / "mp20_test_bulk.parquet"
    pd.DataFrame(
        [{"material_id": "mp-1", "formula": "NaCl",
          "bulk_modulus_gpa": 26.4, "mlip": "equflashv2"}]
    ).to_parquet(table, index=False)

    targets = load_bulk_targets("test", table)

    assert targets == {"mp-1": (26.4, "equflashv2")}
    with pytest.raises(FileNotFoundError, match="enrich_bulk_modulus_targets"):
        load_bulk_targets("test", tmp_path / "missing.parquet")


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


class _Gap:
    def __init__(self, value: float):
        self.value = value
        self.calls = 0

    async def score(self, structure: Any) -> dict[str, float]:
        self.calls += 1
        return {"band_gap_ev": self.value}


def _state(target: float = 2.0, tol: float = 0.2, **over: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "valid": True,
        "structure": _na_cl(),
        "chgnet": {"e_above_hull": 0.05},
        "info": {
            "target_type": "band_gap",
            "target_band_gap": target,
            "band_gap_tolerance": tol,
        },
    }
    state.update(over)
    return state


@pytest.mark.asyncio
async def test_hit_inside_tolerance_pays_full():
    state = _state(target=2.0)
    r = await band_gap_target_reward(state, band_gap_evaluator=_Gap(2.15))
    assert r == 1.0
    assert state["band_gap_hit"] is True
    assert state["band_gap_pred"] == 2.15


@pytest.mark.asyncio
async def test_shoulder_decays_linearly_to_zero_at_3x_tol():
    # err = 2*tol -> halfway down the shoulder; err >= 3*tol -> 0.
    r_mid = await band_gap_target_reward(
        _state(target=2.0), band_gap_evaluator=_Gap(2.4)
    )
    r_far = await band_gap_target_reward(
        _state(target=2.0), band_gap_evaluator=_Gap(3.0)
    )
    assert r_mid == pytest.approx(0.5)
    assert r_far == 0.0


@pytest.mark.asyncio
async def test_inert_on_non_property_rows_without_model_call():
    gap = _Gap(2.0)
    state = _state(info={"target_type": "element_set", "elements": ["Na", "Cl"]})
    assert await band_gap_target_reward(state, band_gap_evaluator=gap) == 0.0
    assert gap.calls == 0


@pytest.mark.asyncio
async def test_gated_on_validity_and_finite_stability():
    gap = _Gap(2.0)
    assert await band_gap_target_reward(
        _state(valid=False), band_gap_evaluator=gap
    ) == 0.0
    assert await band_gap_target_reward(
        _state(chgnet={"e_above_hull": float("nan")}), band_gap_evaluator=gap
    ) == 0.0
    assert gap.calls == 0


@pytest.mark.asyncio
async def test_no_evaluator_and_evaluator_failure_return_zero_not_crash():
    assert await band_gap_target_reward(_state()) == 0.0

    class _Boom:
        async def score(self, structure: Any) -> dict[str, float]:
            raise RuntimeError("server down")

    assert await band_gap_target_reward(_state(), band_gap_evaluator=_Boom()) == 0.0


@pytest.mark.asyncio
async def test_info_accepted_as_json_string():
    state = _state()
    state["info"] = json.dumps(state["info"])
    r = await band_gap_target_reward(state, band_gap_evaluator=_Gap(2.0))
    assert r == 1.0


class _Elastic:
    def __init__(self, value: float, mlip: str = "equflashv2"):
        self.value = value
        self.mlip = mlip
        self.calls = 0

    async def score(self, structure: Any) -> dict[str, Any]:
        self.calls += 1
        return {"bulk_modulus_gpa": self.value, "mlip": self.mlip}


def _bulk_state(target: float = 100.0, k_scale: str = "equflashv2") -> dict[str, Any]:
    return {
        "valid": True,
        "structure": _na_cl(),
        "chgnet": {"e_above_hull": 0.05},
        "info": {
            "target_type": "bulk_modulus",
            "target_bulk_modulus_gpa": target,
            "bulk_modulus_tolerance_gpa": 10.0,
            "k_scale": k_scale,
        },
    }


@pytest.mark.asyncio
async def test_bulk_target_hit_shoulder_and_miss():
    # tol=10: inside -> 1.0; err=2*tol -> 0.5; err>=3*tol -> 0.
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(108.0)
    ) == 1.0
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(120.0)
    ) == pytest.approx(0.5)
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(200.0)
    ) == 0.0


@pytest.mark.asyncio
async def test_bulk_target_inert_and_gated_like_band_gap():
    elastic = _Elastic(100.0)
    band_gap_row = _state()  # target_type == "band_gap"
    assert await bulk_modulus_target_reward(
        band_gap_row, bulk_modulus_evaluator=elastic
    ) == 0.0
    invalid = _bulk_state()
    invalid["valid"] = False
    assert await bulk_modulus_target_reward(
        invalid, bulk_modulus_evaluator=elastic
    ) == 0.0
    assert elastic.calls == 0
    # No evaluator / evaluator failure -> 0, never a crash.
    assert await bulk_modulus_target_reward(_bulk_state()) == 0.0


@pytest.mark.asyncio
async def test_bulk_target_scale_mismatch_warns_but_still_scores(caplog):
    """Targets enriched by one engine, graded by another: warn, don't zero."""
    import logging

    import matrl.rubrics.properties as props

    props._warned_bulk_scale_mismatch = False
    with caplog.at_level(logging.WARNING, logger="matrl.rubrics.properties"):
        r = await bulk_modulus_target_reward(
            _bulk_state(k_scale="chgnet"),
            bulk_modulus_evaluator=_Elastic(100.0, mlip="equflashv2"),
        )
    assert r == 1.0
    assert any("different potentials" in m for m in caplog.messages)


# ---------------------------------------------------------------------------
# Builder wiring
# ---------------------------------------------------------------------------


def test_builder_registers_reward_only_when_weighted():
    import verifiers as vf

    from matrl.rubrics.builder import build_phase1_rubric

    parser = vf.XMLParser(["reasoning", "structure"], answer_field="structure")

    def _names(rubric: Any) -> list[str]:
        return rubric._get_reward_func_names()

    off = build_phase1_rubric(
        chgnet=object(), mace=None, ref_db=object(), parser=parser
    )
    assert "band_gap_target_reward" not in _names(off)

    on = build_phase1_rubric(
        chgnet=object(),
        mace=None,
        ref_db=object(),
        parser=parser,
        weight_overrides={"band_gap_target": 1.0},
        band_gap_evaluator=_Gap(1.0),  # pre-wired: no remote client built
    )
    assert "band_gap_target_reward" in _names(on)

    bulk_on = build_phase1_rubric(
        chgnet=object(),
        mace=None,
        ref_db=object(),
        parser=parser,
        weight_overrides={"bulk_modulus_target": 1.0},
        bulk_modulus_evaluator=_Elastic(100.0),
    )
    assert "bulk_modulus_target_reward" in _names(bulk_on)
    assert "bulk_modulus_target_reward" not in _names(off)
