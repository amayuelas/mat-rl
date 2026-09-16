"""Task 1 (multi-turn stability env) smoke + unit tests.

Covers spec §12.1–§12.5 and §12.7 acceptance criteria. §12.6 (`prime eval run`
against a real model) and §12.8 (full group-uniqueness pipeline) are
manual / post-merge.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from datasets import Dataset
from pymatgen.core import Lattice, Structure

from matrl.rubrics.multiturn import efficiency_reward, submission_reward
from matrl.tools.check_novelty import make_check_novelty_tool
from matrl.tools.evaluate import make_evaluate_tool
from matrl.tools.propose import make_propose_tool
from matrl.tools.submit import make_submit_tool
from matrl.wyckoff.serialize import structure_to_wyckoff_text


def _na_cl() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0, 0]]
    )


def _k_br() -> Structure:
    return Structure.from_spacegroup(
        225, Lattice.cubic(6.6), ["K", "Br"], [[0, 0, 0], [0.5, 0, 0]]
    )


class _DummyChg:
    """Duck-types the evaluator interface (score + relax_score, like CHGNet
    wrapper / RemoteMLIP). ``calls`` counts either path so budget tests hold
    regardless of which one the evaluate tool takes; relax returns a slightly
    lower e_hull so tests can tell the paths apart."""

    RELAX_IMPROVEMENT = 0.01

    def __init__(self, e_above_hull: float = 0.02, formation_energy: float = -1.0):
        self._e_hull = e_above_hull
        self._e_form = formation_energy
        self.calls = 0
        self.relax_calls = 0

    async def score(self, structure: Any) -> dict[str, Any]:
        self.calls += 1
        return {
            "formation_energy": self._e_form,
            "e_above_hull": self._e_hull,
            "valid": True,
        }

    async def relax_score(
        self, structure: Any, steps: int = 500, fmax: float = 0.02
    ) -> dict[str, Any]:
        self.calls += 1
        self.relax_calls += 1
        self.last_relax_steps = steps
        self.last_relax_fmax = fmax
        return {
            "formation_energy": self._e_form,
            "e_above_hull": self._e_hull - self.RELAX_IMPROVEMENT,
            "valid": True,
            "relaxed_structure": structure,
        }


class _DummyMace:
    async def score(self, structure: Any) -> dict[str, Any]:
        return {"formation_energy": -1.0}


class _DummyRef:
    async def max_similarity(self, structure: Any) -> tuple[float, str | None]:
        return 0.0, None

    async def lookup(self, query: str) -> list[dict[str, Any]]:
        return []


# ---------------------------------------------------------------------------
# Env smoke: load_environment builds, registers 4 tools, hides `state`.
# ---------------------------------------------------------------------------


def test_load_environment_smoke(monkeypatch):
    import matrl.envs.stability_multi_turn as t1

    monkeypatch.setenv("MP_API_KEY", "test-key")
    monkeypatch.delenv("MATRL_WBM_PARQUET", raising=False)

    def _tiny(**kwargs):
        return Dataset.from_list(
            [
                {
                    "prompt": [{"role": "user", "content": "test prompt"}],
                    "answer": "",
                    "info": "{}",
                }
            ]
        )

    monkeypatch.setattr(t1, "build_mp20_dataset", _tiny)
    monkeypatch.setattr(t1, "build_wbm_test_set", _tiny)
    monkeypatch.setattr(t1, "build_reward_engine", lambda: _DummyChg())
    monkeypatch.setattr(t1, "build_mace", lambda: _DummyMace())
    monkeypatch.setattr(t1, "build_ref_db", lambda: _DummyRef())

    env = t1.load_environment(
        max_train_rows=5,
        max_eval_rows=3,
        max_turns=4,
        max_evaluations=2,
    )
    assert env is not None
    tool_names = {t.__name__ for t in env.tools}
    assert tool_names == {
        "retrieve_materials",
        "propose_structure",
        "substitute_element",
        "check_novelty",
        "evaluate_structure",
        "submit",
    }
    # `state` must be stripped from every tool's LLM-facing schema.
    for tool_def in env.tool_defs:
        params = tool_def.parameters
        props = params.get("properties", {}) if isinstance(params, dict) else {}
        assert "state" not in props, f"{tool_def.name} leaks `state` to LLM schema"
        required = params.get("required", []) if isinstance(params, dict) else []
        assert "state" not in required, f"{tool_def.name} requires `state` from LLM"
    # Termination predicate is wired up.
    assert any(
        getattr(c, "__name__", "") == "submission_made"
        for c in env._stop_conditions
    )


def test_remote_honest_environment_does_not_build_mace(monkeypatch):
    import matrl.envs.stability_multi_turn as t1

    monkeypatch.setenv("MP_API_KEY", "test-key")
    monkeypatch.delenv("MATRL_WBM_PARQUET", raising=False)
    tiny = Dataset.from_list(
        [
            {
                "prompt": [{"role": "user", "content": "test"}],
                "answer": "",
                "info": "{}",
            }
        ]
    )
    remote = _DummyChg()
    monkeypatch.setattr(t1, "RemoteMLIPEvaluator", _DummyChg)
    monkeypatch.setattr(t1, "build_reward_engine", lambda: remote)
    monkeypatch.setattr(
        t1,
        "build_mace",
        lambda: (_ for _ in ()).throw(AssertionError("MACE must stay disabled")),
    )
    monkeypatch.setattr(t1, "build_ref_db", lambda: _DummyRef())
    monkeypatch.setattr(t1, "build_mp20_dataset", lambda **kwargs: tiny)
    monkeypatch.setattr(t1, "build_wbm_test_set", lambda **kwargs: tiny)

    env = t1.load_environment(
        honest_stability=True,
        max_train_rows=1,
        max_eval_rows=1,
    )

    assert env is not None


# ---------------------------------------------------------------------------
# Tool-level: invalid candidate cannot be evaluated and does not burn budget.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_propose_invalid_then_evaluate_blocks():
    propose = make_propose_tool()
    chg = _DummyChg()
    evaluate = make_evaluate_tool(chgnet=chg, ref_db=_DummyRef(), budget=2)
    state: dict[str, Any] = {
        "candidates": {},
        "evaluations": {},
        "evaluations_used": 0,
        "evaluation_budget": 2,
        "best_evaluated": None,
    }

    r = await propose("not a valid wyckoff text", state=state)
    assert r["valid"] is False
    assert r["reason"] is not None
    cid = r["candidate_id"]

    ev = await evaluate(cid, state=state)
    assert "error" in ev
    assert state["evaluations_used"] == 0
    assert chg.calls == 0


@pytest.mark.asyncio
async def test_evaluate_rejects_overlapping_atoms_before_mlip():
    chg = _DummyChg()
    evaluate = make_evaluate_tool(chgnet=chg, ref_db=_DummyRef(), budget=2)
    overlapping = Structure(
        Lattice.cubic(5.0),
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.01, 0.0, 0.0]],
    )
    state: dict[str, Any] = {
        "candidates": {
            "c0": {
                "structure": overlapping,
                "valid": True,
                "reason": None,
            }
        },
        "evaluations": {},
        "evaluations_used": 0,
        "evaluation_budget": 2,
        "best_evaluated": None,
    }

    out = await evaluate("c0", state=state)

    assert "atoms_overlap" in out["error"]
    assert out["evaluations_remaining"] == 2
    assert state["evaluations_used"] == 0
    assert state["candidates"]["c0"]["valid"] is False
    assert state["candidates"]["c0"]["reason"] == "atoms_overlap"
    assert chg.calls == 0


# ---------------------------------------------------------------------------
# Budget enforcement (spec §12.2): third evaluate call returns budget-exhausted
# and `evaluations_used` stays at 2 (no off-by-one).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_budget_enforced():
    propose = make_propose_tool()
    chg = _DummyChg(e_above_hull=0.03)
    evaluate = make_evaluate_tool(chgnet=chg, ref_db=_DummyRef(), budget=2)
    state: dict[str, Any] = {
        "candidates": {},
        "evaluations": {},
        "evaluations_used": 0,
        "evaluation_budget": 2,
        "best_evaluated": None,
    }
    wyckoff = structure_to_wyckoff_text(_na_cl())

    cids = []
    for _ in range(3):
        r = await propose(wyckoff, state=state)
        assert r["valid"] is True
        cids.append(r["candidate_id"])

    r1 = await evaluate(cids[0], state=state)
    r2 = await evaluate(cids[1], state=state)
    r3 = await evaluate(cids[2], state=state)

    assert "error" not in r1 and "error" not in r2
    assert "error" in r3 and "budget exhausted" in r3["error"]
    assert state["evaluations_used"] == 2
    assert r3["evaluations_remaining"] == 0
    assert chg.calls == 2  # 3rd call must not hit CHGNet


# ---------------------------------------------------------------------------
# Invalid-submit guard (spec §12.5): submit on invalid candidate fails
# without setting submission state.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_invalid_candidate_blocked():
    propose = make_propose_tool()
    submit = make_submit_tool()
    state: dict[str, Any] = {"candidates": {}}

    r = await propose("garbage", state=state)
    cid = r["candidate_id"]
    out = await submit(cid, state=state)
    assert out["submitted"] is False
    assert state.get("submission") is None
    assert state.get("submission_structure") is None


# ---------------------------------------------------------------------------
# Submit happy path: sets submission and submission_structure.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submit_valid_candidate():
    propose = make_propose_tool()
    submit = make_submit_tool()
    state: dict[str, Any] = {"candidates": {}}
    wyckoff = structure_to_wyckoff_text(_na_cl())

    r = await propose(wyckoff, state=state)
    assert r["valid"] is True
    cid = r["candidate_id"]
    out = await submit(cid, state=state)
    assert out["submitted"] is True
    assert state["submission"] == cid
    assert state["submission_structure"] is not None


# ---------------------------------------------------------------------------
# submission_reward branches (spec §7.1).
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_submission_reward_explicit_submit_carries_chgnet():
    struct = _na_cl()
    chg_result = {"formation_energy": -1.0, "e_above_hull": 0.01, "valid": True}
    state: dict[str, Any] = {
        "submission": "c0",
        "submission_structure": struct,
        "evaluations": {"c0": chg_result},
        "candidates": {"c0": {"structure": struct, "valid": True, "reason": None}},
    }
    r = await submission_reward(state)
    assert r == 1.0
    assert state["structure"] is struct
    assert state["valid"] is True
    assert state["chgnet"] == chg_result


@pytest.mark.asyncio
async def test_submission_reward_fallback_to_best_evaluated():
    a = _na_cl()
    b = _k_br()
    eval_a = {"formation_energy": -0.5, "e_above_hull": 0.20, "valid": True}
    eval_b = {"formation_energy": -1.0, "e_above_hull": 0.05, "valid": True}
    state: dict[str, Any] = {
        "submission": None,
        "submission_structure": None,
        "best_evaluated": "c1",
        "evaluations": {"c0": eval_a, "c1": eval_b},
        "candidates": {
            "c0": {"structure": a, "valid": True, "reason": None},
            "c1": {"structure": b, "valid": True, "reason": None},
        },
    }
    r = await submission_reward(state)
    assert r == 0.0
    assert state["structure"] is b  # lower e_above_hull was promoted
    assert state["chgnet"] == eval_b


@pytest.mark.asyncio
async def test_submission_reward_no_output():
    state: dict[str, Any] = {}
    r = await submission_reward(state)
    assert r == -0.5
    assert "structure" not in state


# ---------------------------------------------------------------------------
# efficiency_reward gates: no reward without submission OR for unviable
# submissions; otherwise scales with unused budget.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_efficiency_reward_gates_on_stability():
    base = {
        "submission": "c0",
        "evaluation_budget": 4,
        "evaluations_used": 1,
    }
    # Unviable (>0.1): no bonus.
    s1 = {**base, "chgnet": {"e_above_hull": 0.5}}
    assert await efficiency_reward(s1) == 0.0

    # Viable: (4-1)/4 = 0.75.
    s2 = {**base, "chgnet": {"e_above_hull": 0.02}}
    assert await efficiency_reward(s2) == pytest.approx(0.75)

    # No submission: no bonus even if viable.
    s3 = {**base, "submission": None, "chgnet": {"e_above_hull": 0.02}}
    assert await efficiency_reward(s3) == 0.0

    # NaN e_above_hull is treated as unviable.
    s4 = {**base, "chgnet": {"e_above_hull": float("nan")}}
    assert await efficiency_reward(s4) == 0.0


# ---------------------------------------------------------------------------
# check_novelty: cheap screen, no budget consumption, flags known matches.
# ---------------------------------------------------------------------------


class _RefKnown:
    """Ref DB that matches everything to a known MP entry."""

    async def max_similarity(self, structure: Any) -> tuple[float, str | None]:
        return 0.9, "mp-22862"


@pytest.mark.asyncio
async def test_check_novelty_does_not_burn_budget():
    propose = make_propose_tool()
    check = make_check_novelty_tool(ref_db=_RefKnown())
    state: dict[str, Any] = {
        "candidates": {},
        "evaluations": {},
        "evaluations_used": 0,
        "evaluation_budget": 2,
        "best_evaluated": None,
    }
    r = await propose(structure_to_wyckoff_text(_na_cl()), state=state)
    out = await check(r["candidate_id"], state=state)
    assert out["max_similarity_to_known"] == 0.9
    assert out["nearest_known"] == "mp-22862"
    assert out["novel"] is False
    assert state["evaluations_used"] == 0


@pytest.mark.asyncio
async def test_check_novelty_novel_and_error_paths():
    propose = make_propose_tool()
    check = make_check_novelty_tool(ref_db=_DummyRef())  # sim 0.0 -> novel
    state: dict[str, Any] = {"candidates": {}}

    out = await check("c999", state=state)
    assert "error" in out  # unknown candidate

    bad = await propose("garbage", state=state)
    out = await check(bad["candidate_id"], state=state)
    assert "error" in out  # invalid candidate

    good = await propose(structure_to_wyckoff_text(_na_cl()), state=state)
    out = await check(good["candidate_id"], state=state)
    assert out["novel"] is True
    assert out["max_similarity_to_known"] == 0.0


# ---------------------------------------------------------------------------
# evaluate_structure tracks best-so-far across multiple calls.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluate_tracks_best_so_far():
    propose = make_propose_tool()
    # Two CHGNet "models" with different e_above_hull so we can tell which won.
    class _Seq:
        def __init__(self):
            self._i = 0
            self._vals = [0.10, 0.02]  # 2nd evaluation is better

        async def score(self, structure):
            v = self._vals[self._i]
            self._i += 1
            return {"formation_energy": -1.0, "e_above_hull": v, "valid": True}

    evaluate = make_evaluate_tool(chgnet=_Seq(), ref_db=_DummyRef(), budget=3)
    state: dict[str, Any] = {
        "candidates": {},
        "evaluations": {},
        "evaluations_used": 0,
        "evaluation_budget": 3,
        "best_evaluated": None,
    }
    wyckoff = structure_to_wyckoff_text(_na_cl())
    a = await propose(wyckoff, state=state)
    b = await propose(wyckoff, state=state)
    await evaluate(a["candidate_id"], state=state)
    assert state["best_evaluated"] == a["candidate_id"]
    await evaluate(b["candidate_id"], state=state)
    assert state["best_evaluated"] == b["candidate_id"]


# ---------------------------------------------------------------------------
# Round-3 agent improvements: relax-in-evaluate, budget/weights, trailing submit.
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_evaluate_uses_reward_aligned_relax():
    """The tool must score with the same relax as the reward (RELAX_STEPS)."""
    from matrl.rubrics.stability import RELAX_FMAX, RELAX_STEPS

    propose = make_propose_tool()
    chg = _DummyChg(e_above_hull=0.05)
    evaluate = make_evaluate_tool(chgnet=chg, ref_db=_DummyRef(), budget=2)
    state: dict[str, Any] = {
        "candidates": {}, "evaluations": {}, "evaluations_used": 0,
        "evaluation_budget": 2, "best_evaluated": None,
    }
    r = await propose(structure_to_wyckoff_text(_na_cl()), state=state)
    ev = await evaluate(r["candidate_id"], state=state)

    assert chg.relax_calls == 1
    assert chg.last_relax_steps == RELAX_STEPS
    assert chg.last_relax_fmax == RELAX_FMAX
    assert ev["relaxed"] is True
    # Relaxed number, not the single-point one.
    assert ev["e_above_hull"] == pytest.approx(0.05 - _DummyChg.RELAX_IMPROVEMENT)
    record = state["evaluations"][r["candidate_id"]]
    assert record["relaxed"] is True and record["relax_steps"] == RELAX_STEPS
    assert record["relax_fmax"] == RELAX_FMAX
    # No structure object leaks into the propagated record.
    assert "relaxed_structure" not in record


@pytest.mark.asyncio
async def test_evaluate_relax_kill_switch(monkeypatch):
    monkeypatch.setenv("MATRL_EVALUATE_RELAX", "0")
    propose = make_propose_tool()
    chg = _DummyChg(e_above_hull=0.05)
    evaluate = make_evaluate_tool(chgnet=chg, ref_db=_DummyRef(), budget=2)
    state: dict[str, Any] = {
        "candidates": {}, "evaluations": {}, "evaluations_used": 0,
        "evaluation_budget": 2, "best_evaluated": None,
    }
    r = await propose(structure_to_wyckoff_text(_na_cl()), state=state)
    ev = await evaluate(r["candidate_id"], state=state)
    assert chg.relax_calls == 0 and chg.calls == 1
    assert ev["relaxed"] is False
    assert ev["e_above_hull"] == pytest.approx(0.05)  # single-point value


def test_round3_defaults():
    """Pins round-3 capacity and the relaxation protocol actually in use.

    Upstream pins the reward at the full PLaID protocol (500 / 0.02). This fork
    runs 20 / 0.1 — the protocol every row in results/RESULTS.md was produced
    under — because relax is served one structure at a time and an ST RL step is
    64x8 = 512 rollouts, which makes the deep protocol reward-gated for weeks.
    See matrl.rubrics.stability.RELAX_STEPS for the full reasoning, and
    scripts/sun_from_eval.py for the matching judge cap of 200.

    Override with MATRL_RELAX_STEPS / MATRL_RELAX_FMAX; this test pins the
    default so the protocol cannot drift silently between runs, which is the
    failure it exists to prevent.
    """
    from matrl.envs.stability_multi_turn import DEFAULT_MAX_EVALUATIONS
    from matrl.rubrics.builder import PHASE1_WEIGHTS
    from matrl.rubrics.stability import RELAX_FMAX, RELAX_STEPS

    assert DEFAULT_MAX_EVALUATIONS == 8
    assert RELAX_STEPS == 20
    assert RELAX_FMAX == pytest.approx(0.1)
    assert PHASE1_WEIGHTS["efficiency"] == 0.0


def _submit_completion_dicts(cid: str) -> list[dict]:
    """Saved-JSONL shape: dict messages, OpenAI-style nested function."""
    return [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "submitting",
         "tool_calls": [{"function": {
             "name": "submit",
             "arguments": f'{{"candidate_id": "{cid}"}}'}}]},
    ]


@pytest.mark.asyncio
async def test_trailing_submit_registers_full_credit():
    """A submit emitted on the final (never-executed) turn earns 1.0."""
    s = _na_cl()
    state: dict[str, Any] = {
        "candidates": {"c0": {"valid": True, "structure": s}},
        "evaluations": {"c0": {"formation_energy": -1.0, "e_above_hull": 0.02,
                               "valid": True}},
        "submission": None, "submission_structure": None,
        "best_evaluated": "c0",
    }
    r = await submission_reward(state, completion=_submit_completion_dicts("c0"))
    assert r == 1.0
    assert state["submission"] == "c0"
    assert state["trailing_submit"] is True
    assert state["structure"] is s
    # Cached evaluation propagates exactly like an executed submit.
    assert state["chgnet"]["e_above_hull"] == pytest.approx(0.02)


@pytest.mark.asyncio
async def test_trailing_submit_attr_style_messages():
    """Live rubric messages are pydantic-style objects, not dicts."""
    from types import SimpleNamespace

    s = _k_br()
    state: dict[str, Any] = {
        "candidates": {"c1": {"valid": True, "structure": s}},
        "evaluations": {}, "submission": None, "submission_structure": None,
        "best_evaluated": None,
    }
    completion = [
        SimpleNamespace(role="assistant", content="", tool_calls=[
            SimpleNamespace(name="submit",
                            arguments='{"candidate_id": "c1"}'),
        ]),
    ]
    r = await submission_reward(state, completion=completion)
    assert r == 1.0 and state["submission"] == "c1"


@pytest.mark.asyncio
async def test_trailing_submit_invalid_candidate_falls_back():
    """Unknown/invalid trailing submits keep the old fallback semantics."""
    s = _na_cl()
    state: dict[str, Any] = {
        "candidates": {"c0": {"valid": True, "structure": s}},
        "evaluations": {"c0": {"e_above_hull": 0.02, "valid": True}},
        "submission": None, "submission_structure": None,
        "best_evaluated": "c0",
    }
    # Unknown id -> no registration; best-evaluated fallback pays 0.0.
    r = await submission_reward(state, completion=_submit_completion_dicts("c9"))
    assert r == 0.0
    assert state.get("submission") is None
    assert state.get("trailing_submit") is None

    # Invalid candidate -> same.
    state2: dict[str, Any] = {
        "candidates": {"c0": {"valid": False, "structure": None,
                              "reason": "charge imbalance"}},
        "evaluations": {}, "submission": None, "submission_structure": None,
        "best_evaluated": None,
    }
    r2 = await submission_reward(state2, completion=_submit_completion_dicts("c0"))
    assert r2 == -0.5


@pytest.mark.asyncio
async def test_trailing_propose_paired_with_submit_is_honored():
    """propose_structure + submit in the FINAL message (the only possible
    episode under a 1-turn budget, and a legal final turn under any budget):
    the proposal is materialized exactly as the tool would have registered
    it — next id in order — and the submit earns full credit."""
    s = _na_cl()
    wyckoff = structure_to_wyckoff_text(s)
    state: dict[str, Any] = {
        "candidates": {}, "evaluations": {}, "submission": None,
        "submission_structure": None, "best_evaluated": None,
    }
    completion = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "one shot", "tool_calls": [
            {"function": {"name": "propose_structure",
                          "arguments": json.dumps({"wyckoff_text": wyckoff})}},
            {"function": {"name": "submit", "arguments": '{"candidate_id": "c0"}'}},
        ]},
    ]
    r = await submission_reward(state, completion=completion)
    assert r == 1.0
    assert state["submission"] == "c0" and state["trailing_submit"] is True
    assert state["trailing_proposals"] == 1
    assert state["candidates"]["c0"]["trailing"] is True
    assert state["structure"].composition.reduced_formula == "NaCl"
    assert "chgnet" not in state   # never evaluated in-episode: the rubric relaxes it


@pytest.mark.asyncio
async def test_trailing_propose_ids_continue_the_executed_sequence():
    """With c0 already registered by an executed turn, a final-message
    proposal becomes c1 (emission order), matching evals/reconstruct.py."""
    s, s2 = _na_cl(), _k_br()
    state: dict[str, Any] = {
        "candidates": {"c0": {"valid": True, "structure": s}},
        "evaluations": {}, "submission": None, "submission_structure": None,
        "best_evaluated": None,
    }
    completion = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "propose_structure",
                          "arguments": json.dumps({"wyckoff_text": structure_to_wyckoff_text(s2)})}},
            {"function": {"name": "submit", "arguments": '{"candidate_id": "c1"}'}},
        ]},
    ]
    r = await submission_reward(state, completion=completion)
    assert r == 1.0 and state["submission"] == "c1"
    assert state["structure"].composition.reduced_formula == "KBr"
    assert state["candidates"]["c0"]["structure"] is s   # untouched


@pytest.mark.asyncio
async def test_trailing_propose_unparseable_is_invalid_not_credited():
    """Garbage Wyckoff text registers as an invalid candidate (like the tool)
    and the paired submit falls through to the no-output penalty."""
    state: dict[str, Any] = {
        "candidates": {}, "evaluations": {}, "submission": None,
        "submission_structure": None, "best_evaluated": None,
    }
    completion = [
        {"role": "assistant", "content": "", "tool_calls": [
            {"function": {"name": "propose_structure", "arguments": '{"wyckoff_text": "not a structure"}'}},
            {"function": {"name": "submit", "arguments": '{"candidate_id": "c0"}'}},
        ]},
    ]
    r = await submission_reward(state, completion=completion)
    assert r == -0.5
    assert state["candidates"]["c0"]["valid"] is False
    assert state.get("submission") is None


@pytest.mark.asyncio
async def test_executed_submit_still_wins_over_trailing():
    """An already-registered submission short-circuits before trailing logic."""
    s, s2 = _na_cl(), _k_br()
    state: dict[str, Any] = {
        "candidates": {"c0": {"valid": True, "structure": s},
                       "c1": {"valid": True, "structure": s2}},
        "evaluations": {}, "submission": "c0", "submission_structure": s,
        "best_evaluated": None,
    }
    r = await submission_reward(state, completion=_submit_completion_dicts("c1"))
    assert r == 1.0
    assert state["submission"] == "c0"          # executed submit untouched
    assert state.get("trailing_submit") is None


@pytest.mark.asyncio
async def test_evaluate_does_not_report_a_bulk_modulus_it_never_computed():
    """The old `bulk_modulus_gpa` key was always None.

    Its only non-MP source was `MACEEvaluator.score`, which returns energies and
    never a modulus, so the tool advertised a readout the agent could not get —
    under the same name `calculate_bulk_modulus` now returns a real MLIP fit
    under. `hhi`, which IS computed here, stays.
    """
    evaluate = make_evaluate_tool(chgnet=_DummyChg(), ref_db=_DummyRef(), budget=2)
    state: dict[str, Any] = {
        "candidates": {"c0": {"valid": True, "structure": _na_cl()}},
        "evaluations": {},
        "evaluations_used": 0,
        "evaluation_budget": 2,
        "best_evaluated": None,
    }

    out = await evaluate("c0", state=state)

    assert "bulk_modulus_gpa" not in out
    assert "bulk_modulus_gpa" not in state["evaluations"]["c0"]
    assert isinstance(out["hhi"], float)
