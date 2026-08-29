"""Property-conditioned prompts (PLaID++ tasks) — data, gate, and reward.

PLaID++ (arXiv 2509.07150) conditions on classes, not values: a band-gap BIN
and a bulk-modulus THRESHOLD. These prompts say the same, the grader is the
same served head / elastic fit the multi-turn agent can query in-episode, and
the conditions are drawn from a fixed ladder rather than from the source row.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pymatgen.core import Lattice, Structure

from matrl.data.targets import (
    BAND_GAP_BINS,
    BULK_MODULUS_THRESHOLD_SCALE,
    BULK_MODULUS_THRESHOLDS_GPA,
    band_gap_bin,
    load_bulk_targets,
    make_row,
    sample_band_gap_bin,
    sample_bulk_modulus_threshold,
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
    row = make_row(
        _na_cl(), mode="band_gap", split_source="mp20_test", band_gap_bin_name="wide"
    )

    assert row is not None
    prompt = row["prompt"][0]["content"]
    assert "wide electronic band gap of at least 3.0 eV" in prompt
    info = json.loads(row["info"])
    assert info["target_type"] == "band_gap"
    assert info["band_gap_bin"] == "wide"
    assert info["target_band_gap_min"] == 3.0
    assert info["target_band_gap_max"] is None  # unbounded above
    # Composition must be FREE: no constraint keys, only provenance.
    assert "formula" not in info and "elements" not in info
    assert info["source_formula"] == "NaCl"
    # The source structure is the reference answer, like formula mode.
    assert row["answer"]


def test_bounded_bin_carries_both_edges():
    row = make_row(
        _na_cl(), mode="band_gap", split_source="s", band_gap_bin_name="moderate"
    )
    info = json.loads(row["info"])

    assert (info["target_band_gap_min"], info["target_band_gap_max"]) == (1.0, 3.0)
    assert "between 1.0 and 3.0 eV" in row["prompt"][0]["content"]


def test_low_bin_excludes_metals():
    """The cheap bin must still ask for a real gap.

    A bin containing 0.0 would be satisfied by almost anything a
    stability-trained policy emits, so every rollout in a GRPO group would
    score 1.0 and the advantage would be identically zero.
    """
    assert band_gap_bin("low")[0] > 0.0


def test_band_gap_row_requires_a_bin():
    assert (
        make_row(_na_cl(), mode="band_gap", split_source="s", band_gap_bin_name=None)
        is None
    )
    with pytest.raises(ValueError, match="unknown band-gap bin"):
        band_gap_bin("enormous")


def test_band_gap_rows_pass_the_composition_constraint_gate():
    """constraint_satisfied must return None (nothing to satisfy), so the
    stability reward's constraint factor stays 1.0 on property rows."""
    row = make_row(
        _na_cl(), mode="band_gap", split_source="s", band_gap_bin_name="moderate"
    )
    info = json.loads(row["info"])

    assert constraint_satisfied(_na_cl(), info) is None


def test_bulk_modulus_row_prompt_and_info():
    row = make_row(
        _na_cl(), mode="bulk_modulus", split_source="mp20_test",
        bulk_modulus_min_gpa=300.0,
    )

    assert row is not None
    assert "bulk modulus of at least 300 GPa" in row["prompt"][0]["content"]
    info = json.loads(row["info"])
    assert info["target_type"] == "bulk_modulus"
    assert info["target_bulk_modulus_min_gpa"] == 300.0
    # The backend the ladder was calibrated on travels with the row: the same
    # threshold on a different potential is a different bar.
    assert info["k_scale"] == BULK_MODULUS_THRESHOLD_SCALE
    assert "formula" not in info and "elements" not in info
    assert constraint_satisfied(_na_cl(), info) is None


def test_bulk_modulus_row_requires_a_threshold():
    assert (
        make_row(
            _na_cl(), mode="bulk_modulus", split_source="s",
            bulk_modulus_min_gpa=None,
        )
        is None
    )


def test_training_thresholds_stop_below_the_plaid_eval_bar():
    """325 GPa is reported, not trained on: ~0.8% of MP-20 clears it, so a
    group of 8 rollouts would contain no hit and no advantage."""
    assert max(BULK_MODULUS_THRESHOLDS_GPA) < 325.0


def test_conditions_are_sampled_from_the_ladder():
    import random

    rng = random.Random(0)
    bins = {sample_band_gap_bin(rng) for _ in range(200)}
    thresholds = {sample_bulk_modulus_threshold(rng) for _ in range(200)}

    assert bins == set(BAND_GAP_BINS)
    assert thresholds == set(BULK_MODULUS_THRESHOLDS_GPA)


def test_load_bulk_targets_reads_the_enrichment_table(tmp_path):
    """No longer a prompt dependency — it is the base-rate pool now."""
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


def test_cache_key_separates_the_bin_task_from_the_windowed_one():
    """The fracs are unchanged between r6 and r7, so only the template version
    keeps a windowed-task cache from being served to a bin-task run."""
    from matrl.data.targets import _mp20_cache_path

    path = _mp20_cache_path("ds", "train", 0, 0.2, band_gap_frac=0.1)

    assert "__tv3" in path.name


def test_cache_key_separates_pinned_conditions():
    from matrl.data.targets import _mp20_cache_path

    sampled = _mp20_cache_path("ds", "test", 0, 0.0, bulk_modulus_frac=1.0)
    pinned = _mp20_cache_path(
        "ds", "test", 0, 0.0, bulk_modulus_frac=1.0,
        bulk_modulus_threshold_gpa=325.0,
    )

    assert sampled.name != pinned.name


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


def _state(bin_name: str = "moderate", **over: Any) -> dict[str, Any]:
    lo, hi, _ = band_gap_bin(bin_name)
    state: dict[str, Any] = {
        "valid": True,
        "structure": _na_cl(),
        "chgnet": {"e_above_hull": 0.05},
        "info": {
            "target_type": "band_gap",
            "band_gap_bin": bin_name,
            "target_band_gap_min": lo,
            "target_band_gap_max": hi,
        },
    }
    state.update(over)
    return state


@pytest.mark.asyncio
async def test_in_bin_pays_full():
    state = _state("moderate")
    r = await band_gap_target_reward(state, band_gap_evaluator=_Gap(2.15))
    assert r == 1.0
    assert state["band_gap_bin_hit"] is True
    assert state["band_gap_pred"] == 2.15
    assert state["band_gap_bin_dist_ev"] == 0.0


@pytest.mark.asyncio
async def test_unbounded_bin_has_no_upper_edge():
    """"at least 3 eV" must not penalize an 8 eV insulator."""
    r = await band_gap_target_reward(_state("wide"), band_gap_evaluator=_Gap(8.0))
    assert r == 1.0


@pytest.mark.asyncio
async def test_outside_the_bin_decays_over_one_shoulder():
    # 0.5 eV below the moderate bin's lower edge -> half a shoulder down.
    near = await band_gap_target_reward(_state(), band_gap_evaluator=_Gap(0.5))
    far = await band_gap_target_reward(_state(), band_gap_evaluator=_Gap(5.0))

    assert near == pytest.approx(0.5)
    assert far == 0.0


@pytest.mark.asyncio
async def test_bin_edges_are_hits():
    for gap in (1.0, 3.0):
        assert await band_gap_target_reward(
            _state(), band_gap_evaluator=_Gap(gap)
        ) == 1.0


@pytest.mark.asyncio
async def test_novel_hit_is_logged_separately():
    """Under a class task, copying a known material can score a hit, so the
    reportable number is hit AND novel."""
    novel = _state(novelty={"max_sim": 0.1})
    copied = _state(novelty={"max_sim": 0.99})

    await band_gap_target_reward(novel, band_gap_evaluator=_Gap(2.0))
    await band_gap_target_reward(copied, band_gap_evaluator=_Gap(2.0))

    assert novel["band_gap_bin_hit_novel"] is True
    assert copied["band_gap_bin_hit"] is True
    assert copied["band_gap_bin_hit_novel"] is False
    # Novelty not scored at all -> None, never a silent False.
    unscored = _state()
    await band_gap_target_reward(unscored, band_gap_evaluator=_Gap(2.0))
    assert unscored["band_gap_bin_hit_novel"] is None


@pytest.mark.asyncio
async def test_inert_on_non_property_rows_without_model_call():
    gap = _Gap(2.0)
    state = _state(info={"target_type": "element_set", "elements": ["Na", "Cl"]})
    assert await band_gap_target_reward(state, band_gap_evaluator=gap) == 0.0
    assert gap.calls == 0


@pytest.mark.asyncio
async def test_windowed_row_is_refused_loudly_not_scored(caplog):
    """A pre-switch cached row carries the same target_type; it must not be
    graded against bin keys it does not have."""
    import logging

    import matrl.rubrics.properties as props

    props._warned_legacy_band_gap_row = False
    gap = _Gap(2.0)
    legacy = _state(
        info={
            "target_type": "band_gap",
            "target_band_gap": 2.0,
            "band_gap_tolerance": 0.2,
        }
    )
    with caplog.at_level(logging.WARNING, logger="matrl.rubrics.properties"):
        assert await band_gap_target_reward(legacy, band_gap_evaluator=gap) == 0.0

    assert gap.calls == 0
    assert any("MATRL_REBUILD_CACHE" in m for m in caplog.messages)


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
    def __init__(
        self, value: float, mlip: str = "equflashv2", off_equilibrium: bool = False
    ):
        self.value = value
        self.mlip = mlip
        self.off_equilibrium = off_equilibrium
        self.calls = 0

    async def score(self, structure: Any) -> dict[str, Any]:
        self.calls += 1
        return {
            "bulk_modulus_gpa": self.value,
            "mlip": self.mlip,
            "off_equilibrium": self.off_equilibrium,
            "energy_drop_ev_per_atom": 0.05 if self.off_equilibrium else 0.0,
        }


def _bulk_state(
    threshold: float = 200.0, k_scale: str = BULK_MODULUS_THRESHOLD_SCALE, **over: Any
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "valid": True,
        "structure": _na_cl(),
        "chgnet": {"e_above_hull": 0.05},
        "info": {
            "target_type": "bulk_modulus",
            "target_bulk_modulus_min_gpa": threshold,
            "k_scale": k_scale,
        },
    }
    state.update(over)
    return state


@pytest.mark.asyncio
async def test_threshold_pays_full_at_or_above_and_curves_below():
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(260.0)
    ) == 1.0
    # Exactly at the bar is a hit.
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(200.0)
    ) == 1.0
    # Below it, a normalized exponential preserves the gradient GRPO needs
    # while strongly preferring candidates genuinely close to the bar.
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(50.0)
    ) == pytest.approx(0.1653, abs=1e-4)
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(150.0)
    ) == pytest.approx(0.6501, abs=1e-4)
    assert await bulk_modulus_target_reward(
        _bulk_state(), bulk_modulus_evaluator=_Elastic(-10.0)
    ) == 0.0


@pytest.mark.asyncio
async def test_off_equilibrium_fit_earns_nothing():
    """A one-sided reward pays for an inflated modulus; an elastic fit taken
    off a minimum is exactly how one gets inflated."""
    state = _bulk_state()
    r = await bulk_modulus_target_reward(
        state, bulk_modulus_evaluator=_Elastic(900.0, off_equilibrium=True)
    )

    assert r == 0.0
    assert state["bulk_modulus_threshold_hit"] is False
    assert state["bulk_modulus_off_equilibrium"] is True
    # The number is still logged: the failure should be diagnosable.
    assert state["bulk_modulus_pred_gpa"] == 900.0


@pytest.mark.asyncio
async def test_bulk_novel_hit_is_logged_separately():
    copied = _bulk_state(novelty={"max_sim": 0.99})
    await bulk_modulus_target_reward(copied, bulk_modulus_evaluator=_Elastic(400.0))

    assert copied["bulk_modulus_threshold_hit"] is True
    assert copied["bulk_modulus_threshold_hit_novel"] is False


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
async def test_bulk_scale_mismatch_warns_but_still_scores(caplog):
    """Thresholds calibrated on one engine, graded by another: warn, don't
    zero — the bar moves by ~1.5x between potentials."""
    import logging

    import matrl.rubrics.properties as props

    props._warned_bulk_scale_mismatch = False
    with caplog.at_level(logging.WARNING, logger="matrl.rubrics.properties"):
        r = await bulk_modulus_target_reward(
            _bulk_state(k_scale="chgnet"),
            bulk_modulus_evaluator=_Elastic(300.0, mlip="equflashv2"),
        )
    assert r == 1.0
    assert any("different potentials" in m for m in caplog.messages)


# ---------------------------------------------------------------------------
# Equilibrium check
# ---------------------------------------------------------------------------


def test_equilibrium_check_flags_a_cell_that_strain_lowers():
    from matrl.evaluators.elastic import MLIPBulkModulusEvaluator as E

    # 2 atoms; a strained copy 0.1 eV below the unstrained cell.
    assert E._equilibrium_check(-10.0, [-9.9, -10.1], 2)["off_equilibrium"] is True
    # At a minimum every strain costs energy.
    assert E._equilibrium_check(-10.0, [-9.9, -9.8], 2)["off_equilibrium"] is False
    # Numerical noise is not a failure.
    assert E._equilibrium_check(-10.0, [-10.0000001], 2)["off_equilibrium"] is False
    # Unknown rather than False when the reference energy is missing.
    assert E._equilibrium_check(None, [-9.9], 2)["off_equilibrium"] is None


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
