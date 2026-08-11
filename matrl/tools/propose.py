"""`propose_structure` tool: cheap parse + charge-balance validity check.

Spec §6.1. Invalid candidates are still registered so the agent can reference
them by id in subsequent reasoning, but they cannot be evaluated or submitted.
"""

from __future__ import annotations

from typing import Any, Callable


def make_propose_tool() -> Callable:
    async def propose_structure(wyckoff_text: str, state: dict[str, Any]) -> dict:
        """Register a candidate inorganic crystal structure.

        Cheap: parses the Wyckoff text and runs a heuristic charge-balance
        check. Does NOT score stability — call ``evaluate_structure`` for that.

        Args:
            wyckoff_text: Wyckoff-format structure (one line per unique site).

        Returns:
            ``{"candidate_id", "valid", "reason", "composition", "n_atoms"}``.
            ``valid=False`` rows include a ``reason`` string and can be
            re-proposed; invalid candidates cannot be evaluated or submitted.
        """
        from matrl.wyckoff.parse import is_charge_balanced, wyckoff_to_structure

        candidates: dict[str, Any] = state.setdefault("candidates", {})
        cid = f"c{len(candidates)}"

        try:
            struct = wyckoff_to_structure(str(wyckoff_text or "").strip())
        except Exception as e:
            reason = f"parse error: {e}"
            candidates[cid] = {
                "wyckoff": wyckoff_text,
                "structure": None,
                "valid": False,
                "reason": reason,
            }
            return {
                "candidate_id": cid,
                "valid": False,
                "reason": reason,
                "composition": None,
                "n_atoms": None,
            }

        try:
            balanced = is_charge_balanced(struct)
        except Exception as e:  # defensive: BV guess can throw on odd inputs
            balanced = False
            reason: str | None = f"charge balance failed: {e}"
        else:
            reason = None if balanced else "not charge balanced"

        candidates[cid] = {
            "wyckoff": wyckoff_text,
            "structure": struct,
            "valid": bool(balanced),
            "reason": reason,
        }
        try:
            composition = struct.composition.reduced_formula
        except Exception:
            composition = None

        # Round-4 diversity feedback. Duplication — not stability — is where
        # discoveries die (r4b: ~430/786 stable, ~89 unique), and every dedup
        # mechanism was reward-side, invisible to the policy. Tell the agent
        # AT PROPOSAL TIME when it is repeating itself, so avoiding duplicates
        # is something it can do, not just something it is penalized for.
        # Advisory only: never blocks, never spends budget, never mutates the
        # repetition memory. MATRL_DUP_FEEDBACK=0 disables (ablation knob).
        duplicate_of = None
        repeats_recent = False
        import os as _os

        if balanced and _os.environ.get("MATRL_DUP_FEEDBACK", "1") != "0":
            # (a) within this episode, vs the agent's own prior candidates —
            # StructureMatcher, same matcher the metric uses; n is small.
            try:
                from matrl.rubrics.diversity import _PLAID_MATCHER

                for prev_id, prev in candidates.items():
                    if prev_id == cid or prev.get("structure") is None:
                        continue
                    if _PLAID_MATCHER.fit(struct, prev["structure"]):
                        duplicate_of = prev_id
                        break
            except Exception:  # noqa: BLE001 — feedback must never break propose
                pass
            # (b) across recent episodes — read-only peek at the reward's
            # repetition memory (same process as the rubric; coarse
            # (formula, spacegroup) key, matching what the reward penalizes).
            try:
                from matrl.rubrics.stability import _repetition_memory

                mem = _repetition_memory()
                if mem is not None:
                    spg = int(struct.get_space_group_info()[1])
                    repeats_recent = mem.peek(
                        (struct.composition.reduced_formula, spg)
                    )
            except Exception:  # noqa: BLE001
                pass

        out = {
            "candidate_id": cid,
            "valid": bool(balanced),
            "reason": reason,
            "composition": composition,
            "n_atoms": int(struct.num_sites),
        }
        if duplicate_of is not None:
            out["diversity_warning"] = (
                f"near-duplicate of your candidate {duplicate_of!r} — a "
                "duplicate earns a fraction of a distinct structure's reward"
            )
        elif repeats_recent:
            out["diversity_warning"] = (
                "this composition+symmetry repeats a recently proposed "
                "structure — repeated discoveries earn no S.U.N. bonus"
            )
        return out

    return propose_structure
