"""Submission bridge + efficiency bonus (shared by single- and multi-turn).

Spec §7.1. ``submission_reward`` MUST be registered first in the rubric — it
populates ``state["structure"]`` / ``state["valid"]`` / ``state["chgnet"]``
that the inherited Task 0 rewards (`validity_reward`, `stability_reward`,
etc.) consume.

Both rewards are env-agnostic so the single- and multi-turn rubrics stay on
one scale:

- Multi-turn (``state`` has ``candidates`` from ``setup_state``): submission
  means an explicit ``submit`` tool call; efficiency scales with unused
  ``evaluate_structure`` budget.
- Single-turn: submission means emitting a parseable structure (the act of
  answering *is* the submit); efficiency pays the full bonus — a viable
  one-shot answer used zero evaluations, which is maximal efficiency by
  definition. The multi-turn agent must earn back the cost of its CHGNet
  calls with better stability.
"""

from __future__ import annotations

from typing import Any

from matrl.tools.submit import submission_rejection_reason
from matrl.wyckoff.parse import wyckoff_to_structure

# Submitted e_above_hull (eV/atom) at or below which the efficiency bonus
# can fire — prevents rewarding "fast failure".
EFFICIENCY_E_HULL_GATE = 0.1


def _last_assistant_tool_calls(completion: Any) -> list:
    """Tool calls of the final assistant message ([] if none).

    Handles both live rubric messages (verifiers pydantic objects with
    ``.role`` / ``.tool_calls``) and replayed JSONL dicts.
    """
    if not isinstance(completion, list):
        return []
    for msg in reversed(completion):
        role = getattr(msg, "role", None)
        if role is None and isinstance(msg, dict):
            role = msg.get("role")
        if role != "assistant":
            continue
        tcs = getattr(msg, "tool_calls", None)
        if tcs is None and isinstance(msg, dict):
            tcs = msg.get("tool_calls")
        return list(tcs or [])
    return []


def _last_assistant_calls(completion: Any) -> list[tuple[str, dict]]:
    """``(name, parsed_args)`` for every tool call of the final assistant
    message, in the order they were emitted (unparseable arguments are
    dropped)."""
    import json as _json

    out: list[tuple[str, dict]] = []
    for tc in _last_assistant_tool_calls(completion):
        name = getattr(tc, "name", None)
        args = getattr(tc, "arguments", None)
        if name is None and isinstance(tc, dict):
            fn = tc.get("function") or tc
            name = fn.get("name")
            args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = _json.loads(args)
            except _json.JSONDecodeError:
                continue
        if name and isinstance(args, dict):
            out.append((str(name), args))
    return out


def _trailing_submit_id(completion: Any) -> str | None:
    """candidate_id of a ``submit`` call in the final assistant message."""
    for name, args in _last_assistant_calls(completion):
        if name == "submit" and args.get("candidate_id") is not None:
            return str(args["candidate_id"])
    return None


def _materialize_trailing_proposals(state: dict[str, Any], completion: Any) -> int:
    """Register ``propose_structure`` / ``substitute_element`` calls from the
    final assistant message as if their tools had run.

    The env stops at ``max_turns`` BEFORE executing the last turn's tools, so a
    candidate proposed in the final message never existed as far as the tools
    are concerned — and a ``submit`` paired with it in that same message could
    not be honored. The offline metric (``evals/reconstruct.py``) replays every
    assistant tool call, including the final turn's, so it already counts such
    a pair as a submission. This mirrors ``propose_structure``'s registration
    (same ``c<n>`` ids in emission order, same parse + charge-balance rules) so
    the reward and the metric agree, and so a 1-turn budget — where NO tool
    ever executes — is scorable at all. Returns the number of candidates added.
    """
    from matrl.wyckoff.parse import is_charge_balanced

    candidates: dict[str, Any] = state.setdefault("candidates", {})
    added = 0
    for name, args in _last_assistant_calls(completion):
        if name == "propose_structure":
            cid = f"c{len(candidates)}"
            wyckoff = str(args.get("wyckoff_text") or "").strip()
            try:
                struct = wyckoff_to_structure(wyckoff)
            except Exception as e:  # noqa: BLE001 — mirror the tool: register as invalid
                candidates[cid] = {
                    "wyckoff": wyckoff, "structure": None, "valid": False,
                    "reason": f"parse error: {e}", "trailing": True,
                }
                added += 1
                continue
            try:
                balanced = bool(is_charge_balanced(struct))
                reason = None if balanced else "not charge balanced"
            except Exception as e:  # noqa: BLE001
                balanced, reason = False, f"charge balance failed: {e}"
            candidates[cid] = {
                "wyckoff": wyckoff, "structure": struct, "valid": balanced,
                "reason": reason, "trailing": True,
            }
            added += 1
        elif name == "substitute_element":
            cand = candidates.get(str(args.get("candidate_id")))
            if not cand or cand.get("structure") is None:
                continue
            try:
                s2 = cand["structure"].copy()
                s2.replace(int(args["site_index"]), str(args["new_element"]))
                balanced = bool(is_charge_balanced(s2))
            except Exception:  # noqa: BLE001
                continue
            cand.update({
                "structure": s2, "valid": balanced,
                "reason": None if balanced else "not charge balanced",
            })
    if added:
        state["trailing_proposals"] = added
    return added


async def submission_reward(
    state: dict[str, Any], parser: Any = None, completion: Any = None, **kwargs
) -> float:
    """Bridge the rollout's final candidate into the shape Task 0 rewards expect.

    Multi-turn returns:
        +1.0 if a valid candidate was explicitly submitted.
         0.0 if no submit but a best-evaluated fallback exists (the candidate
              is promoted into ``state["structure"]`` so the rest of the
              rubric can score it).
        -0.5 if no valid candidate exists at all (rollout produced no usable
              output).

    Single-turn returns +1.0 if the completion contains a parseable structure
    (charge balance / space group are judged by ``validity_reward``, mirroring
    the multi-turn split where ``submit`` guards parseability but validity is
    scored separately), else -0.5. ``state["structure"]`` is left for
    ``validity_reward`` to populate after its full checks.
    """
    if state.get("candidates") is not None:
        sub_id = state.get("submission")
        sub_struct = state.get("submission_structure")
        evaluations: dict[str, Any] = state.get("evaluations") or {}

        if sub_struct is not None:
            state["structure"] = sub_struct
            state["valid"] = True
            state["submitted"] = True
            # Propagate the in-rollout CHGNet result when present, so the
            # rubric's `stability_reward` doesn't double-score the same
            # structure.
            if sub_id is not None and sub_id in evaluations:
                state["chgnet"] = evaluations[sub_id]
            return 1.0

        candidates: dict[str, Any] = state.get("candidates") or {}

        # Final-turn ("trailing") submit: the env stops at max_turns before
        # executing the last turn's tools, so a submit emitted there never
        # registered (7/800 rollouts on eval-rlmt-800) and policies learned to
        # submit a turn early. Honor it here by mirroring the submit tool's
        # registration rules (known + valid candidate). The offline S.U.N.
        # replay (sun_from_eval.reconstruct_mt) already counted these as
        # submissions, so this aligns the reward with the metric.
        trailing_id = _trailing_submit_id(completion)
        if trailing_id is not None:
            # A propose_structure in that same final message never executed
            # either; register it so "propose + submit in one message" (the
            # only possible episode under a 1-turn budget) is scorable.
            _materialize_trailing_proposals(state, completion)
            candidates = state.get("candidates") or {}   # re-read: `or {}` above may have detached an empty dict
            cand = candidates.get(trailing_id)
            rejection = submission_rejection_reason(
                trailing_id,
                state,
                strict_application_submit=bool(
                    state.get("strict_application_submit", False)
                ),
            )
            if rejection is None:
                state["submission"] = trailing_id
                state["submission_structure"] = cand["structure"]
                state["trailing_submit"] = True
                state["structure"] = cand["structure"]
                state["valid"] = True
                state["submitted"] = True
                if trailing_id in evaluations:
                    state["chgnet"] = evaluations[trailing_id]
                return 1.0
            state["trailing_submit_rejection_reason"] = rejection

        # No explicit submit: fall back to the best-so-far evaluated candidate.
        best_id = state.get("best_evaluated")
        if best_id is not None and best_id in candidates:
            cand = candidates[best_id]
            struct = cand.get("structure")
            if struct is not None:
                state["structure"] = struct
                state["valid"] = True
                if best_id in evaluations:
                    state["chgnet"] = evaluations[best_id]
                return 0.0  # neutral: no submission bonus, but still scored

        return -0.5  # no usable output

    # Single-turn: submitting == emitting a parseable structure block.
    if parser is None or completion is None:
        return -0.5
    wyckoff = parser.parse_answer(completion)
    if not wyckoff:
        return -0.5
    try:
        wyckoff_to_structure(str(wyckoff).strip())
    except Exception:
        return -0.5
    state["submitted"] = True
    return 1.0


async def efficiency_reward(state: dict[str, Any], **kwargs) -> float:
    """Bonus for using fewer evaluations — only when submission also scored well.

    Gating prevents rewarding "fast failure": only fires when a submission
    exists AND its CHGNet result is in the viable band
    (``e_above_hull <= 0.1``).

    Returns ``(budget - used) / budget`` in [0, 1], or 0.0 if gated out.
    Single-turn rollouts have no evaluation budget; a viable submission there
    used zero evaluations and gets the full bonus.
    """
    if state.get("submission") is None and not state.get("submitted"):
        return 0.0
    chgnet = state.get("chgnet")
    if not chgnet:
        return 0.0
    e_hull = chgnet.get("e_above_hull")
    try:
        e_hull_f = float(e_hull)
    except (TypeError, ValueError):
        return 0.0
    if e_hull_f != e_hull_f or e_hull_f > EFFICIENCY_E_HULL_GATE:  # NaN or unviable
        return 0.0

    used = int(state.get("evaluations_used", 0))
    budget = int(state.get("evaluation_budget", 0))
    if budget <= 0:
        return 1.0 if used == 0 else 0.0
    return max(0.0, (budget - used) / budget)
