"""Task 1 (multi-turn stability env) smoke + unit tests.

Covers spec §12.1–§12.5 and §12.7 acceptance criteria. §12.6 (`prime eval run`
against a real model) and §12.8 (full group-uniqueness pipeline) are
manual / post-merge.
"""

from __future__ import annotations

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
    def __init__(self, e_above_hull: float = 0.02, formation_energy: float = -1.0):
        self._e_hull = e_above_hull
        self._e_form = formation_energy
        self.calls = 0

    async def score(self, structure: Any) -> dict[str, Any]:
        self.calls += 1
        return {
            "formation_energy": self._e_form,
            "e_above_hull": self._e_hull,
            "valid": True,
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
    monkeypatch.setattr(t1, "build_chgnet", lambda: _DummyChg())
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
