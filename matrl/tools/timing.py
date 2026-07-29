"""Per-tool wall-clock timing for the multi-turn agent.

``verifiers`` already records rollout-level timing into every ``results.jsonl``
(``timing.setup/generation/scoring``, one ``model`` span per LLM call, one
``env`` span per turn). What it cannot tell you is *which tool* consumed a
turn: an env span of 20 s might be ``evaluate_structure`` (the MLIP call),
``retrieve_materials`` (the MP API) or ``check_novelty``.

That attribution is exactly what matters when swapping the reward engine —
otherwise "the MLIP got faster" is indistinguishable from "the MP API was slow
that day". ``timed_tool`` wraps each tool to accumulate its own wall time into
the rollout state, and ``add_tool_timing_metrics`` surfaces the totals as
zero-weight rubric metrics, so they land as ``<tool>_s`` columns next to the
existing ``<tool>_calls`` columns.

Cost is one ``perf_counter`` pair per tool call — nothing measurable against
tool bodies that do HTTP and GPU work.
"""

from __future__ import annotations

import functools
import time
from typing import Any, Callable

# State key holding {tool_name: {"calls": int, "seconds": float,
#                                "per_call_s": [float, ...]}}
STATE_KEY = "tool_timings"


def record_tool_time(state: Any, name: str, seconds: float) -> None:
    """Accumulate one tool call's wall time into the rollout state.

    Defensive by design: timing must never be the reason a rollout fails, so a
    missing or non-dict state is silently ignored.
    """
    if not isinstance(state, dict):
        return
    try:
        timings: dict[str, Any] = state.setdefault(STATE_KEY, {})
        entry = timings.setdefault(
            name, {"calls": 0, "seconds": 0.0, "per_call_s": []}
        )
        entry["calls"] += 1
        entry["seconds"] += seconds
        entry["per_call_s"].append(round(seconds, 4))
    except Exception:  # noqa: BLE001 - never break a rollout over telemetry
        pass


def timed_tool(fn: Callable) -> Callable:
    """Wrap an async tool so its wall time lands in ``state[STATE_KEY]``.

    ``functools.wraps`` keeps ``__name__``/``__doc__``/``__annotations__`` and
    makes ``inspect.signature`` follow ``__wrapped__``, so verifiers' schema
    generation (``filter_signature`` -> ``convert_func_to_tool_def``) sees the
    original signature and the agent-visible tool definition is unchanged.

    Time is recorded in a ``finally``, so a tool that raises or returns an
    error dict still gets counted — a failing tool that takes 30 s to time out
    is precisely the thing you want visible.
    """
    name = getattr(fn, "__name__", "tool")

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        try:
            return await fn(*args, **kwargs)
        finally:
            record_tool_time(
                kwargs.get("state"), name, time.perf_counter() - t0
            )

    return wrapper


def tool_seconds(state: Any, name: str) -> float:
    """Seconds spent in ``name`` during this rollout (0.0 if never called)."""
    if not isinstance(state, dict):
        return 0.0
    entry = (state.get(STATE_KEY) or {}).get(name) or {}
    try:
        return float(entry.get("seconds", 0.0))
    except (TypeError, ValueError):
        return 0.0


def total_tool_seconds(state: Any) -> float:
    if not isinstance(state, dict):
        return 0.0
    timings = state.get(STATE_KEY) or {}
    return float(sum(float(e.get("seconds", 0.0)) for e in timings.values()))


def add_tool_timing_metrics(rubric: Any, tool_names: list[str]) -> None:
    """Register ``<tool>_s`` + ``tools_total_s`` as zero-weight metrics.

    Zero weight = reported per rollout in results.jsonl, never part of the
    reward. Mirrors how verifiers registers ``<tool>_calls``.
    """
    for name in tool_names:
        rubric.add_metric(_make_tool_seconds_metric(name), weight=0.0)
    rubric.add_metric(_tools_total_seconds_metric(), weight=0.0)


def _make_tool_seconds_metric(name: str) -> Callable:
    async def metric(state) -> float:  # noqa: ANN001 - verifiers injects by name
        return tool_seconds(state, name)

    metric.__name__ = f"{name}_s"
    metric.__doc__ = f"Wall seconds spent in the {name} tool this rollout."
    return metric


def _tools_total_seconds_metric() -> Callable:
    async def metric(state) -> float:  # noqa: ANN001
        return total_tool_seconds(state)

    metric.__name__ = "tools_total_s"
    metric.__doc__ = "Wall seconds spent in all tools this rollout."
    return metric
