"""Per-tool wall-clock timing (matrl/tools/timing.py).

The load-bearing property is that instrumentation is invisible to the agent:
the tool definition the model sees must be byte-identical to the uninstrumented
one, or timing would silently change behaviour it is supposed to only observe.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from matrl.tools import make_propose_tool
from matrl.tools.timing import (
    STATE_KEY,
    add_tool_timing_metrics,
    timed_tool,
    tool_seconds,
    total_tool_seconds,
)


def _tool_def(fn):
    """The tool definition verifiers generates for the agent."""
    from verifiers.envs.stateful_tool_env import filter_signature
    from verifiers.utils.tool_utils import convert_func_to_tool_def

    return convert_func_to_tool_def(filter_signature(fn, ["state"]))


def test_wrapping_does_not_change_the_agent_visible_schema():
    raw = make_propose_tool()
    wrapped = timed_tool(raw)
    d_raw, d_wrapped = _tool_def(raw), _tool_def(wrapped)
    assert d_wrapped.name == d_raw.name == "propose_structure"
    assert d_wrapped.description == d_raw.description
    assert json.dumps(d_wrapped.parameters, sort_keys=True) == json.dumps(
        d_raw.parameters, sort_keys=True
    )
    # `state` stays hidden from the agent after wrapping.
    assert "state" not in d_wrapped.parameters.get("properties", {})


@pytest.mark.asyncio
async def test_timing_accumulates_across_calls():
    async def slow_tool(x: int, state: dict) -> dict:
        """Doc."""
        await asyncio.sleep(0.01)
        return {"x": x}

    tool = timed_tool(slow_tool)
    state: dict = {}
    for i in range(3):
        await tool(x=i, state=state)

    entry = state[STATE_KEY]["slow_tool"]
    assert entry["calls"] == 3
    assert entry["seconds"] >= 0.03
    assert len(entry["per_call_s"]) == 3
    assert tool_seconds(state, "slow_tool") == pytest.approx(entry["seconds"])
    assert total_tool_seconds(state) == pytest.approx(entry["seconds"])


@pytest.mark.asyncio
async def test_failing_tool_is_still_timed():
    """A tool that takes 30s to time out is exactly what must stay visible."""

    async def broken(state: dict) -> dict:
        """Doc."""
        await asyncio.sleep(0.01)
        raise RuntimeError("upstream down")

    tool = timed_tool(broken)
    state: dict = {}
    with pytest.raises(RuntimeError, match="upstream down"):
        await tool(state=state)
    assert state[STATE_KEY]["broken"]["calls"] == 1
    assert state[STATE_KEY]["broken"]["seconds"] >= 0.01


@pytest.mark.asyncio
async def test_missing_state_does_not_break_the_tool():
    async def fine(state=None) -> dict:
        """Doc."""
        return {"ok": True}

    tool = timed_tool(fine)
    assert (await tool())["ok"] is True          # no state kwarg at all
    assert (await tool(state=None))["ok"] is True  # state present but unusable


def test_helpers_tolerate_absent_timings():
    assert tool_seconds({}, "nope") == 0.0
    assert tool_seconds(None, "nope") == 0.0
    assert total_tool_seconds({}) == 0.0
    assert total_tool_seconds("not a dict") == 0.0


@pytest.mark.asyncio
async def test_metrics_registered_with_zero_weight():
    """Timing must be reported, never rewarded."""

    class _FakeRubric:
        def __init__(self):
            self.funcs, self.weights = [], []

        def add_metric(self, func, weight=0.0):
            self.funcs.append(func)
            self.weights.append(weight)

    rubric = _FakeRubric()
    add_tool_timing_metrics(rubric, ["evaluate_structure", "retrieve_materials"])
    names = [f.__name__ for f in rubric.funcs]
    assert names == [
        "evaluate_structure_s", "retrieve_materials_s", "tools_total_s",
    ]
    assert set(rubric.weights) == {0.0}

    state = {STATE_KEY: {
        "evaluate_structure": {"calls": 2, "seconds": 12.5, "per_call_s": [6.0, 6.5]},
        "retrieve_materials": {"calls": 1, "seconds": 0.5, "per_call_s": [0.5]},
    }}
    by_name = dict(zip(names, rubric.funcs))
    assert await by_name["evaluate_structure_s"](state) == pytest.approx(12.5)
    assert await by_name["retrieve_materials_s"](state) == pytest.approx(0.5)
    assert await by_name["tools_total_s"](state) == pytest.approx(13.0)
    # A rollout that never called a tool reports 0.0, not an error.
    assert await by_name["evaluate_structure_s"]({}) == 0.0


@pytest.mark.asyncio
async def test_metrics_coexist_with_verifiers_tool_call_metrics():
    """Pins the integration against the real verifiers rubric.

    `<tool>_s` is registered on the same ToolMonitorRubric that holds
    `<tool>_calls`, so a signature change in verifiers' add_metric surfaces
    here rather than mid-run.
    """
    from verifiers.envs.tool_env import ToolMonitorRubric

    rubric = ToolMonitorRubric(tool_names=["evaluate_structure"])
    before = {f.__name__ for f in rubric.funcs}
    assert "evaluate_structure_calls" in before

    add_tool_timing_metrics(rubric, ["evaluate_structure"])
    names = [f.__name__ for f in rubric.funcs]
    assert "evaluate_structure_s" in names
    assert "tools_total_s" in names
    # No metric name collisions, and timing never carries reward weight.
    assert len(names) == len(set(names))
    added = [
        w for f, w in zip(rubric.funcs, rubric.weights)
        if f.__name__ not in before
    ]
    assert set(added) == {0.0}
