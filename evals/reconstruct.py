"""Rebuild the structure a rollout produced, from its saved transcript.

vf-eval results carry no environment state, only messages, so the judged
structure has to be reconstructed:

- single-turn: parse the ``<structure>`` block of the final assistant message.
- multi-turn: replay ``propose_structure`` / ``substitute_element`` / ``submit``
  tool calls, mirroring the env tools' semantics.

Multi-turn is STRICT by default — the agent must have submitted. The
``submit_fallback`` diagnostic takes the LAST proposed candidate instead (never
the best-evaluated one: choosing on e_above_hull would select on the very
quantity the judge then reports).
"""

from __future__ import annotations

import ast
import json
import os
from typing import Any

from matrl.wyckoff.parse import wyckoff_to_structure


def _tool_calls(msg: dict):
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, str):
            tc = json.loads(tc)
        fn = tc.get("function") or tc
        name = fn.get("name") or tc.get("name")
        args = fn.get("arguments") or tc.get("arguments") or "{}"
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                continue
        yield name, args


def reconstruct_mt(completion: list[dict], submit_fallback: bool = False):
    """Replay the tool transcript to the submitted structure.

    Strict by default: returns the explicitly submitted candidate, or None if
    the agent never submitted a valid candidate — the headline metric, which
    holds the agent to actually committing within its turn budget.

    ``submit_fallback=True`` is a DIAGNOSTIC ONLY: when there is no explicit
    submit it returns the LAST successfully proposed candidate — where the
    agent ended up, not the best thing it built. It deliberately does NOT pick
    the best-evaluated candidate: selecting on the lowest e_above_hull
    optimises the reported SUN against the metric (measured on Qwen3.5-4B base
    mt_id: held-out consensus 15 with best-evaluated vs 6 single-turn, an
    advantage that came from best-of-N selection, not chemistry).
    ``MATRL_FALLBACK_BEST_EVALUATED=1`` restores that behaviour for diagnostics
    only; it must never be reported.

    Why a fallback exists at all: the base model submitted in 2 of 800 mt_id
    rollouts while proposing in 781, so the strict number measured submit-rate,
    not structure quality.
    """
    candidates: dict[str, Any] = {}
    order = 0
    evals: dict[str, float] = {}  # candidate_id -> e_above_hull (finite only)
    submitted = None
    for msg in completion:
        if msg.get("role") == "assistant":
            for name, args in _tool_calls(msg):
                if name == "propose_structure":
                    cid = f"c{order}"
                    order += 1
                    try:
                        candidates[cid] = wyckoff_to_structure(
                            str(args.get("wyckoff_text", "")).strip()
                        )
                    except Exception:
                        candidates[cid] = None
                elif name == "substitute_element":
                    cid = str(args.get("candidate_id"))
                    s = candidates.get(cid)
                    if s is not None:
                        try:
                            s2 = s.copy()
                            s2.replace(int(args["site_index"]), str(args["new_element"]))
                            candidates[cid] = s2
                        except Exception:
                            pass
                elif name == "submit":
                    sid = str(args.get("candidate_id"))
                    if candidates.get(sid) is not None:
                        submitted = candidates[sid]
        elif msg.get("role") == "tool":
            content = msg.get("content") or ""
            payload = None
            for loader in (ast.literal_eval, json.loads):
                try:
                    payload = loader(content)
                    break
                except (ValueError, SyntaxError, TypeError):
                    continue
            if not isinstance(payload, dict):
                continue
            cid = payload.get("candidate_id")
            eh = payload.get("e_above_hull")
            if cid is not None and isinstance(eh, (int, float)) and eh == eh:
                evals[str(cid)] = float(eh)
    if submitted is None and submit_fallback:
        if evals and os.environ.get("MATRL_FALLBACK_BEST_EVALUATED") == "1":
            best_id = min(evals, key=lambda k: evals[k])
            submitted = candidates.get(best_id)
        if submitted is None:
            for cid in reversed(list(candidates)):
                if candidates[cid] is not None:
                    submitted = candidates[cid]
                    break
    return submitted


def reconstruct_st(completion: list[dict]):
    text = completion[-1].get("content") or "" if completion else ""
    if "<structure>" not in text:
        return None
    block = text.split("<structure>", 1)[1].split("</structure>", 1)[0]
    try:
        return wyckoff_to_structure(block.strip())
    except Exception:
        return None


def reconstruct(kind: str, completion: list[dict], submit_fallback: bool = False):
    """kind = 'st' | 'mt'."""
    if kind == "st":
        return reconstruct_st(completion)
    if kind == "mt":
        return reconstruct_mt(completion, submit_fallback=submit_fallback)
    raise ValueError(f"kind must be 'st' or 'mt' (got {kind!r})")


def pathological(s) -> bool:
    """Cells that would blow up a neighbour graph; scored as non-discoveries.

    Untrained models emit Wyckoff text that parses into thousands of atoms or
    a few atoms in a huge lattice. Real MP-20 / discovery cells are <=~50
    atoms at ~10-40 A^3/atom.
    """
    if s is None:
        return False
    try:
        if len(s) > 100:
            return True
        if s.volume / len(s) > 300:
            return True
        if s.volume / len(s) < 3:
            return True
        if max(s.lattice.abc) > 50:
            return True
    except Exception:
        return True
    return False


def submit_rate(rows: list[dict]) -> float | None:
    """Fraction of multi-turn rollouts with at least one submit call."""
    tot = sub = 0
    for r in rows:
        tot += 1
        v = r.get("submit_calls")
        if v is None:
            v = (r.get("metrics") or {}).get("submit_calls")
        if isinstance(v, (int, float)) and v > 0:
            sub += 1
    return (sub / tot) if tot else None
