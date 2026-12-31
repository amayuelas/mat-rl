"""Lead-free perovskite application track: builder, constraint, metrics.

No network, no MatterSim: references are injected and band gaps are faked.
Scoring is exercised on synthetic transcripts shaped like vf-eval output.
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
    is_abx3,
    is_pb_free,
    replay_rollout,
    summarize,
)
from matrl.metrics.sun import constraint_satisfied
from matrl.rubrics.multiturn import submission_reward
from matrl.tools.evaluate import make_evaluate_tool
from matrl.tools.submit import make_submit_tool
from matrl.wyckoff.serialize import structure_to_wyckoff_text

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


@pytest.mark.asyncio
async def test_application_submit_guard_requires_gap_on_relaxed_cell():
    submit = make_submit_tool(strict_application_submit=True)
    state = _submit_state(_perovskite())
    state["evaluations"]["c0"] = {"e_above_hull": 0.03, "relaxed": True}
    state["properties"]["c0"] = {"band_gap_ev": 1.42, "band_gap_structure": "proposed"}
    out = await submit("c0", state=state)
    assert out["submitted"] is False
    assert "before relaxation" in out["reason"]

    state["properties"]["c0"]["band_gap_structure"] = "relaxed"
    out = await submit("c0", state=state)
    assert out["submitted"] is True


class _Chg:
    async def score(self, structure):
        return {"formation_energy": -1.0, "e_above_hull": 0.02, "valid": True}


class _BrokenRef:
    async def max_similarity(self, structure):
        raise RuntimeError("reference db down")


@pytest.mark.asyncio
async def test_failed_similarity_is_unknown_not_novel(monkeypatch):
    monkeypatch.setenv("MATRL_EVALUATE_RELAX", "0")
    evaluate = make_evaluate_tool(chgnet=_Chg(), ref_db=_BrokenRef(), budget=2)
    state = _submit_state(_perovskite())
    out = await evaluate("c0", state=state)
    assert out["max_similarity_to_known"] is None
    assert "reference db down" in out["similarity_error"]
    assert state["evaluations"]["c0"]["max_similarity_to_known"] is None


# --- transcript scoring -------------------------------------------------------

_INFO = {
    "target_type": "pb_free_perovskite",
    "forbidden_elements": ["Pb"],
    "target_band_gap": 1.50,
    "band_gap_tolerance": 0.2,
    "reference_formula": "CsPbI3",
}


class _Transcript:
    """Builds a vf-eval-shaped completion: assistant tool calls (saved as a
    string of JSON strings, like results.jsonl) and repr'd tool results."""

    def __init__(self):
        self.msgs: list[dict] = []
        self._n = 0

    def call(self, name, args, result=None):
        self._n += 1
        cid = f"call-{self._n}"
        tc = json.dumps({"id": cid, "name": name, "arguments": json.dumps(args)})
        self.msgs.append(
            {"role": "assistant", "content": "", "tool_calls": repr([tc])}
        )
        if result is not None:
            self.msgs.append(
                {"role": "tool", "tool_call_id": cid, "content": repr(result)}
            )
        return self

    def propose(self, cid, structure):
        return self.call(
            "propose_structure",
            {"wyckoff_text": structure_to_wyckoff_text(structure)},
            {"candidate_id": cid, "valid": True, "reason": None},
        )

    def evaluate(self, cid, e_hull=0.02, sim=0.5, **extra):
        return self.call(
            "evaluate_structure", {"candidate_id": cid},
            {"candidate_id": cid, "e_above_hull": e_hull, "relaxed": True,
             "max_similarity_to_known": sim, **extra},
        )

    def gap(self, cid, gap, structure="relaxed"):
        return self.call(
            "predict_band_gap", {"candidate_id": cid},
            {"candidate_id": cid, "band_gap_ev": gap, "structure": structure},
        )

    def submit(self, cid, accepted=True, reason=None):
        return self.call(
            "submit", {"candidate_id": cid},
            {"submitted": accepted, "candidate_id": cid, "reason": reason},
        )


def test_replay_full_success():
    t = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "I"))
         .evaluate("c0").gap("c0", 1.45).submit("c0"))
    row = replay_rollout(t.msgs, _INFO)
    assert row["accepted"] and row["accepted_via"] == "tool"
    assert row["formula"] == "CsSnI3"
    assert row["abs_gap_error"] == pytest.approx(0.05)
    assert row["full_success"] is True


@pytest.mark.parametrize(
    ("kwargs", "failed"),
    [
        ({"e_hull": 0.1}, "stable"),          # threshold is strict
        ({"sim": 0.9}, "novel"),              # threshold is strict
        ({"sim": None, "similarity_error": "down"}, "novel"),
    ],
)
def test_replay_thresholds(kwargs, failed):
    t = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "I"))
         .evaluate("c0", **kwargs).gap("c0", 1.45).submit("c0"))
    row = replay_rollout(t.msgs, _INFO)
    assert row["accepted"] and row[failed] is False and row["full_success"] is False


def test_replay_substitution_discards_old_measurements():
    # Measure CsSnI3, substitute Sn -> Ge, then a trailing submit: the old
    # measurements belong to another material, so the guard must refuse it.
    t = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "I"))
         .evaluate("c0").gap("c0", 1.45))
    t.call("substitute_element",
           {"candidate_id": "c0", "site_index": 1, "new_element": "Ge"},
           {"candidate_id": "c0", "valid": True, "reason": None,
            "site_index": 1, "new_element": "Ge"})
    t.call("submit", {"candidate_id": "c0"})  # final message, never executed
    row = replay_rollout(t.msgs, _INFO)
    assert row["accepted"] is False
    assert any("evaluate_structure" in r for r in row["submit_rejections"])


def test_replay_trailing_submit_with_evidence_is_accepted():
    t = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "I"))
         .evaluate("c0").gap("c0", 1.45))
    t.call("submit", {"candidate_id": "c0"})
    row = replay_rollout(t.msgs, _INFO)
    assert row["accepted_via"] == "trailing" and row["full_success"] is True


def test_replay_never_backfills_without_submission():
    t = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "I"))
         .evaluate("c0").gap("c0", 1.45)
         .submit("c0", accepted=False, reason="nope"))
    t.msgs.append({"role": "assistant", "content": "done"})
    row = replay_rollout(t.msgs, _INFO)
    assert row["accepted"] is False and row["full_success"] is False
    assert row["submit_rejections"] == ["nope"]


def test_summarize_rates_over_all_rollouts():
    ok = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "I"))
          .evaluate("c0").gap("c0", 1.45).submit("c0"))
    miss = (_Transcript().propose("c0", _perovskite("Cs", "Sn", "Br"))
            .evaluate("c0").gap("c0", 2.0).submit("c0"))
    none = _Transcript().propose("c0", _perovskite("Cs", "Pb", "I"))
    none.call("evaluate_structure", {"candidate_id": "c0"},
              {"error": "stability scoring failed", "evaluations_remaining": 5})
    rows = [replay_rollout(t.msgs, _INFO) for t in (ok, miss, none)]
    m = summarize(rows, [True, True, False])
    assert m["rollouts"] == 3 and m["completed"] == 2 and m["accepted"] == 2
    assert m["gap_hit_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["full_success"] == 1
    assert m["median_abs_gap_error"] == pytest.approx(0.275)  # median(0.05, 0.5)
    assert m["proposal_pb_free_rate"] == pytest.approx(2 / 3, abs=1e-4)
    assert m["tool_errors"] == {"evaluate_structure": 1}
    assert m["per_reference"]["CsPbI3"]["rollouts"] == 3


def test_summarize_empty_run():
    m = summarize([], [])
    assert m["rollouts"] == 0 and m["full_success_rate"] is None
