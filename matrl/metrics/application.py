"""Metrics for application eval tracks (lead-free perovskite discovery).

Scoring follows docs/PB_FREE_PEROVSKITE_PROTOCOL.md and reads only what the
agent measured inside the rollout: the ``evaluate_structure`` and
``predict_band_gap`` results recorded in its transcript. Those are the
MatterSim-scale gaps the reference targets are on, so nothing is re-predicted
here and no model or network is needed — which keeps the scoring unit-testable.
"""

from __future__ import annotations

import ast
import json
import math
import statistics
from typing import Any

# Full-success thresholds (docs/PB_FREE_PEROVSKITE_PROTOCOL.md).
E_HULL_MAX = 0.1  # eV/atom, strict
SIMILARITY_MAX = 0.9  # max_similarity_to_known, strict
DEFAULT_GAP_TOLERANCE = 0.2  # eV, inclusive


def is_pb_free(structure: Any, forbidden: set[str] | None = None) -> bool:
    """True when the structure avoids every forbidden element (default: Pb)."""
    if structure is None:
        return False
    bad = forbidden or {"Pb"}
    try:
        got = {str(el) for el in structure.composition.elements}
    except Exception:  # noqa: BLE001 - malformed structure counts as failure
        return False
    return not (bad & got)


def is_abx3(structure: Any) -> bool:
    """True for ternary 1:1:3 stoichiometry (perovskite-type composition).

    Deliberately composition-level: prototype matching (is the *arrangement*
    perovskite?) is expensive and was flaky at scale (fit_anonymous timeouts,
    see report rlmt_800); ABX3 + stability + the prompt is the v1 contract.
    """
    if structure is None:
        return False
    try:
        amts = sorted(
            structure.composition.reduced_composition.get_el_amt_dict().values()
        )
    except Exception:  # noqa: BLE001
        return False
    return len(amts) == 3 and amts == [1.0, 1.0, 3.0]


def band_gap_hit(
    gap: float | None, target: float, tolerance: float
) -> bool:
    """Success = predicted gap within ±tolerance of the target (same scale!)."""
    if gap is None or gap != gap:
        return False
    return abs(float(gap) - float(target)) <= float(tolerance)


def _finite(value: Any) -> float | None:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _load(value: Any) -> Any:
    """Parse a saved message field: vf-eval writes JSON or a Python repr."""
    if not isinstance(value, str):
        return value
    # The env appends turn notes ("\n\n[3 of 10 turns left] ...") to the last
    # tool message of a turn; the payload is the part before them.
    for text in dict.fromkeys((value, value.split("\n\n", 1)[0])):
        for loader in (json.loads, ast.literal_eval):
            try:
                return loader(text)
            except (ValueError, SyntaxError, TypeError):
                continue
    return None


def _tool_calls(msg: dict) -> list[tuple[str | None, str | None, dict]]:
    """``(call_id, name, args)`` for each tool call of an assistant message."""
    raw = _load(msg.get("tool_calls")) or []
    out = []
    for tc in raw if isinstance(raw, list) else []:
        tc = _load(tc)
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or tc
        args = _load(fn.get("arguments") or tc.get("arguments") or "{}")
        out.append((
            tc.get("id"),
            fn.get("name") or tc.get("name"),
            args if isinstance(args, dict) else {},
        ))
    return out


def replay_rollout(completion: list[dict], info: dict[str, Any]) -> dict[str, Any]:
    """Score one rollout from its transcript.

    Replays the candidate lifecycle the env tools implement: ``c<n>`` ids
    from ``propose_structure`` results, ``substitute_element`` edits that
    discard the candidate's earlier measurements, and the latest successful
    ``evaluate_structure`` / ``predict_band_gap`` result per candidate. The
    submission is the one the ``submit`` tool accepted or, when the episode
    ran out of turns first, a final-message ``submit`` that passes the same
    guard the rubric applies (``submission_rejection_reason``). A rollout
    without an accepted submission is scored as a failure, never backfilled
    from the best-evaluated candidate.
    """
    from matrl.tools.submit import submission_rejection_reason
    from matrl.wyckoff.parse import wyckoff_to_structure

    calls: dict[str, tuple[str | None, dict]] = {}
    cands: dict[str, dict[str, Any]] = {}
    tool_errors: dict[str, int] = {}
    rejections: list[str] = []
    proposals = proposals_pb_free = 0
    accepted_id = accepted_via = None
    snapshot: dict[str, Any] | None = None
    forbidden = set(info.get("forbidden_elements") or ["Pb"])

    def guard_state() -> dict[str, Any]:
        return {
            "info": info,
            "candidates": {
                c: {"valid": v["valid"], "structure": v["structure"]}
                for c, v in cands.items()
            },
            "evaluations": {c: v["eval"] for c, v in cands.items() if v["eval"]},
            "properties": {c: v["gap"] for c, v in cands.items() if v["gap"]},
        }

    def take(cid: str, via: str) -> None:
        nonlocal accepted_id, accepted_via, snapshot
        accepted_id, accepted_via = cid, via
        c = cands[cid]
        snapshot = {"structure": c["structure"], "eval": c["eval"], "gap": c["gap"]}

    last = len(completion) - 1
    for i, msg in enumerate(completion):
        role = msg.get("role")
        if role == "assistant":
            parsed = _tool_calls(msg)
            for call_id, name, args in parsed:
                if call_id:
                    calls[call_id] = (name, args)
            # Tools of the final message never ran (the env stops at
            # max_turns first); the rubric honours a submit there.
            if i == last and accepted_id is None:
                for _, name, args in parsed:
                    cid = str(args.get("candidate_id"))
                    if name != "submit" or cid not in cands:
                        continue
                    reason = submission_rejection_reason(
                        cid, guard_state(), strict_application_submit=True
                    )
                    if reason is None:
                        take(cid, "trailing")
                        break
                    rejections.append(reason)
            continue
        if role != "tool":
            continue
        payload = _load(msg.get("content"))
        if not isinstance(payload, dict):
            continue
        name, args = calls.get(msg.get("tool_call_id") or "", (None, {}))
        if "error" in payload:
            key = name or "unknown"
            tool_errors[key] = tool_errors.get(key, 0) + 1
            continue
        cid = payload.get("candidate_id")
        cid = None if cid is None else str(cid)
        if name == "propose_structure" and cid is not None:
            try:
                struct = wyckoff_to_structure(str(args.get("wyckoff_text", "")).strip())
            except Exception:  # noqa: BLE001 - the tool registered it as invalid too
                struct = None
            cands[cid] = {
                "structure": struct,
                "valid": bool(payload.get("valid")) and struct is not None,
                "eval": None,
                "gap": None,
            }
            if cands[cid]["valid"]:
                proposals += 1
                proposals_pb_free += is_pb_free(struct, forbidden)
        elif name == "substitute_element" and cid in cands and "site_index" in payload:
            c = cands[cid]
            if c["structure"] is not None:
                try:
                    s2 = c["structure"].copy()
                    s2.replace(int(payload["site_index"]), str(payload["new_element"]))
                    c["structure"] = s2
                except Exception:  # noqa: BLE001
                    c["structure"] = None
            c["valid"] = bool(payload.get("valid")) and c["structure"] is not None
            c["eval"] = c["gap"] = None  # measurements were of the old material
        elif name == "evaluate_structure" and cid in cands and "e_above_hull" in payload:
            cands[cid]["eval"] = payload
        elif name == "predict_band_gap" and cid in cands and "band_gap_ev" in payload:
            cands[cid]["gap"] = {
                "band_gap_ev": payload["band_gap_ev"],
                "band_gap_structure": payload.get("structure"),
            }
        elif name == "submit":
            if payload.get("submitted") and cid in cands and accepted_id is None:
                take(cid, "tool")
            elif not payload.get("submitted") and payload.get("reason"):
                rejections.append(str(payload["reason"]))

    target = _finite(info.get("target_band_gap"))
    tol = _finite(info.get("band_gap_tolerance")) or DEFAULT_GAP_TOLERANCE
    row: dict[str, Any] = {
        "reference": info.get("reference_formula"),
        "target_band_gap": target,
        "tolerance": tol,
        "accepted": accepted_id is not None,
        "accepted_via": accepted_via,
        "candidate_id": accepted_id,
        "formula": None,
        "pb_free": False,
        "abx3": False,
        "e_above_hull": None,
        "max_similarity_to_known": None,
        "similarity_error": None,
        "band_gap": None,
        "band_gap_structure": None,
        "abs_gap_error": None,
        "stable": False,
        "novel": False,
        "gap_hit": False,
        "full_success": False,
        "proposals": proposals,
        "proposals_pb_free": proposals_pb_free,
        "submit_rejections": rejections,
        "tool_errors": tool_errors,
    }
    if snapshot is None:
        return row
    struct, ev, gap = snapshot["structure"], snapshot["eval"] or {}, snapshot["gap"] or {}
    try:
        row["formula"] = struct.composition.reduced_formula
    except Exception:  # noqa: BLE001
        pass
    row["pb_free"] = is_pb_free(struct, forbidden)
    row["abx3"] = is_abx3(struct)
    e_hull = _finite(ev.get("e_above_hull"))
    sim = _finite(ev.get("max_similarity_to_known"))
    g = _finite(gap.get("band_gap_ev"))
    row.update({
        "e_above_hull": e_hull,
        "max_similarity_to_known": sim,
        "similarity_error": ev.get("similarity_error"),
        "band_gap": g,
        "band_gap_structure": gap.get("band_gap_structure"),
    })
    row["stable"] = e_hull is not None and e_hull < E_HULL_MAX
    # A failed similarity lookup is "unknown", which is not novel.
    row["novel"] = sim is not None and not ev.get("similarity_error") and sim < SIMILARITY_MAX
    if g is not None and target is not None:
        row["abs_gap_error"] = abs(g - target)
        row["gap_hit"] = band_gap_hit(g, target, tol)
    row["full_success"] = all(
        row[k] for k in ("pb_free", "abx3", "stable", "novel", "gap_hit")
    )
    return row


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def summarize(rows: list[dict[str, Any]], completed: list[bool]) -> dict[str, Any]:
    """The protocol's minimum report over ``replay_rollout`` rows.

    Every rate is over ALL rollouts, so a rollout that never had a
    submission accepted counts against each rate rather than leaving the
    denominator. ``completed`` flags rollouts that ended without an env error.
    """
    def block(rs: list[dict[str, Any]], done: list[bool]) -> dict[str, Any]:
        n = len(rs)
        count = lambda k: sum(bool(r[k]) for r in rs)  # noqa: E731
        errs = [r["abs_gap_error"] for r in rs if r["abs_gap_error"] is not None]
        tool_errors: dict[str, int] = {}
        for r in rs:
            for k, v in r["tool_errors"].items():
                tool_errors[k] = tool_errors.get(k, 0) + v
        proposals = sum(r["proposals"] for r in rs)
        return {
            "rollouts": n,
            "completed": sum(done),
            "accepted": count("accepted"),
            "accepted_trailing": sum(r["accepted_via"] == "trailing" for r in rs),
            "accepted_rate": _rate(count("accepted"), n),
            "pb_free_rate": _rate(count("pb_free"), n),
            "abx3_rate": _rate(count("abx3"), n),
            "stability_rate": _rate(count("stable"), n),
            "novelty_rate": _rate(count("novel"), n),
            "gap_hit_rate": _rate(count("gap_hit"), n),
            "full_success": count("full_success"),
            "full_success_rate": _rate(count("full_success"), n),
            "median_abs_gap_error": round(statistics.median(errs), 4) if errs else None,
            "proposal_pb_free_rate": _rate(
                sum(r["proposals_pb_free"] for r in rs), proposals
            ),
            "submit_rejections": sum(len(r["submit_rejections"]) for r in rs),
            "similarity_errors": sum(bool(r["similarity_error"]) for r in rs),
            "tool_errors": tool_errors,
        }

    out = block(rows, completed)
    per: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        per.setdefault(str(r["reference"]), []).append(i)
    out["per_reference"] = {
        ref: {
            "target_band_gap": rows[idx[0]]["target_band_gap"],
            **block([rows[i] for i in idx], [completed[i] for i in idx]),
        }
        for ref, idx in per.items()
    }
    return out
