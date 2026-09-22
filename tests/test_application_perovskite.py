"""Lead-free perovskite application track: builder, constraint, metrics.

No network, no matgl: references are injected and band gaps are faked. The
surrogate itself is exercised by scripts/pb_free_perovskite_eval.py at run
time (its worker runs in the isolated band-gap venv).
"""

from __future__ import annotations

import json

import pytest
from pymatgen.core import Lattice, Structure

from matrl.data.applications import (
    DEFAULT_TOLERANCE_EV,
    build_pb_free_perovskite_eval_set,
    load_reference_table,
)
from matrl.metrics.application import (
    band_gap_hit,
    compute_application_metrics,
    is_abx3,
    is_pb_free,
)
from matrl.metrics.sun import constraint_satisfied
from matrl.rubrics.multiturn import submission_reward
from matrl.tools.submit import make_submit_tool

_REFS = [
    {"formula": "CsPbI3", "band_gap": 1.50, "spacegroup_number": 221},
    {"formula": "CsPbBr3", "band_gap": 2.16, "spacegroup_number": 221},
]


def _perovskite(a_site: str = "Cs", b_site: str = "Sn", x_site: str = "I"):
    """Cubic ABX3 aristotype (Pm-3m)."""
    return Structure.from_spacegroup(
        221, Lattice.cubic(6.2), [a_site, b_site, x_site],
        [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0.5, 0]],
    )


def _na_cl():
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


# --- dataset builder ---------------------------------------------------------


def test_builder_expands_refs_and_encodes_constraint():
    ds = build_pb_free_perovskite_eval_set(n_per_reference=3, references=_REFS)
    assert len(ds) == 6
    row = ds[0]
    info = json.loads(row["info"])
    assert info["target_type"] == "pb_free_perovskite"
    assert info["forbidden_elements"] == ["Pb"]
    assert info["band_gap_tolerance"] == DEFAULT_TOLERANCE_EV
    assert info["target_band_gap"] in (1.50, 2.16)
    prompt = row["prompt"][0]["content"]
    assert "NO lead" in prompt
    assert f'{info["target_band_gap"]:.2f} eV' in prompt
    assert info["reference_formula"] in prompt


def test_missing_reference_table_raises_with_instructions(tmp_path, monkeypatch):
    monkeypatch.setenv("MATRL_CACHE_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="--build-refs"):
        load_reference_table()


# --- constraint (also gates the training reward via _constraint_factor) -----


def test_constraint_pb_free_branch():
    info = {"target_type": "pb_free_perovskite", "forbidden_elements": ["Pb"]}
    ok = constraint_satisfied(_perovskite("Cs", "Sn", "I"), info)
    assert ok == {"satisfied": True, "exact": True}
    bad = constraint_satisfied(_perovskite("Cs", "Pb", "I"), info)
    assert bad == {"satisfied": False, "exact": False}
    # Default forbidden set is Pb even if the info key is missing.
    bad2 = constraint_satisfied(
        _perovskite("Cs", "Pb", "Br"), {"target_type": "pb_free_perovskite"}
    )
    assert bad2["satisfied"] is False
    assert constraint_satisfied(None, info) is None


# --- structure predicates ----------------------------------------------------


def test_is_pb_free_and_abx3():
    assert is_pb_free(_perovskite("Cs", "Sn", "I"))
    assert not is_pb_free(_perovskite("Cs", "Pb", "I"))
    assert not is_pb_free(None)
    assert is_abx3(_perovskite())
    assert not is_abx3(_na_cl())          # binary
    assert not is_abx3(None)


def test_band_gap_hit_tolerance():
    assert band_gap_hit(1.55, target=1.50, tolerance=0.2)
    assert band_gap_hit(1.30, target=1.50, tolerance=0.2)   # boundary inclusive
    assert not band_gap_hit(1.75, target=1.50, tolerance=0.2)
    assert not band_gap_hit(None, target=1.50, tolerance=0.2)
    assert not band_gap_hit(float("nan"), target=1.50, tolerance=0.2)


# --- opt-in application submit guard ----------------------------------------


def _submit_state(structure, *, target_type="pb_free_perovskite"):
    return {
        "info": {"target_type": target_type, "forbidden_elements": ["Pb"]},
        "candidates": {"c0": {"valid": True, "structure": structure}},
        "evaluations": {},
        "properties": {},
    }


@pytest.mark.asyncio
async def test_application_submit_guard_is_opt_in():
    state = _submit_state(_perovskite("Cs", "Pb", "I"))
    out = await make_submit_tool()("c0", state=state)
    assert out["submitted"] is True


@pytest.mark.asyncio
async def test_application_submit_guard_does_not_affect_other_tasks():
    state = _submit_state(_na_cl(), target_type="formula")
    out = await make_submit_tool(strict_application_submit=True)("c0", state=state)
    assert out["submitted"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("structure", "reason"),
    [
        (_perovskite("Cs", "Pb", "I"), "forbidden element"),
        (_na_cl(), "not ternary ABX3"),
    ],
)
async def test_application_submit_guard_rejects_composition(structure, reason):
    state = _submit_state(structure)
    out = await make_submit_tool(strict_application_submit=True)("c0", state=state)
    assert out["submitted"] is False
    assert reason in out["reason"]
    assert state.get("submission") is None


@pytest.mark.asyncio
async def test_application_submit_guard_requires_completed_checks():
    submit = make_submit_tool(strict_application_submit=True)
    state = _submit_state(_perovskite())

    out = await submit("c0", state=state)
    assert out["submitted"] is False
    assert "evaluate_structure" in out["reason"]

    state["evaluations"]["c0"] = {"e_above_hull": 0.03}
    out = await submit("c0", state=state)
    assert out["submitted"] is False
    assert "predict_band_gap" in out["reason"]

    # Match the real MatterSim evaluator/tool schema.
    state["properties"]["c0"] = {"band_gap_ev": 1.42}
    out = await submit("c0", state=state)
    assert out["submitted"] is True
    assert state["submission"] == "c0"


def _trailing_submit(candidate_id):
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "submit",
                        "arguments": json.dumps({"candidate_id": candidate_id}),
                    }
                }
            ],
        }
    ]


@pytest.mark.asyncio
async def test_strict_application_trailing_submit_uses_same_guard():
    state = _submit_state(_perovskite())
    state["strict_application_submit"] = True
    state["best_evaluated"] = None
    state["submission"] = None
    state["submission_structure"] = None

    reward = await submission_reward(
        state, completion=_trailing_submit("c0")
    )
    assert reward == -0.5
    assert state.get("submission") is None
    assert "evaluate_structure" in state["trailing_submit_rejection_reason"]

    state["evaluations"]["c0"] = {"e_above_hull": 0.03}
    state["properties"]["c0"] = {"band_gap_ev": 1.42}
    reward = await submission_reward(
        state, completion=_trailing_submit("c0")
    )
    assert reward == 1.0
    assert state["submission"] == "c0"
    assert state["trailing_submit"] is True


# --- aggregation -------------------------------------------------------------


def test_compute_application_metrics_success_chain():
    info = {
        "target_type": "pb_free_perovskite",
        "forbidden_elements": ["Pb"],
        "target_band_gap": 1.50,
        "band_gap_tolerance": 0.2,
        "reference_formula": "CsPbI3",
    }
    structures = [
        _perovskite("Cs", "Sn", "I"),   # pb-free, abx3, gap hit -> full success
        _perovskite("Cs", "Pb", "I"),   # Pb: hard-constraint fail, gap irrelevant
        _perovskite("Cs", "Sn", "Br"),  # pb-free, abx3, gap miss
        _na_cl(),                        # pb-free, not abx3, gap hit -> gap_hit only
        None,                            # not reconstructed
    ]
    gaps = [1.45, 1.50, 2.60, 1.60, None]
    m = compute_application_metrics(structures, [info] * 5, gaps).as_dict()
    assert m["n"] == 5
    assert m["reconstructed"] == 4
    assert m["pb_free"] == 3
    assert m["abx3"] == 3
    assert m["gap_scored"] == 4
    # Pb-containing hit does NOT count; NaCl hit counts as gap_hit only.
    assert m["gap_hit"] == 2
    assert m["full_success"] == 1
    assert m["full_success_rate"] == pytest.approx(0.2)
    per = m["per_reference"]["CsPbI3"]
    assert per["n"] == 5 and per["full_success"] == 1
    # |ΔEg| over scored rows: 0.05, 0.0, 1.1, 0.1 -> median of sorted [0,.05,.1,1.1]
    assert m["abs_gap_err_median"] == pytest.approx(0.1)


def test_metrics_tolerate_empty_run():
    m = compute_application_metrics([], [], []).as_dict()
    assert m["n"] == 0 and m["full_success_rate"] is None
