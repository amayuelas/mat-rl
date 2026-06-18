#!/usr/bin/env python
"""Compute PLaID-aligned S.U.N. metrics from saved eval runs.

vf-eval results don't carry env state, so final structures are reconstructed:
- single-turn: parse the <structure> block from the completion.
- multi-turn: replay propose_structure / substitute_element / submit tool
  calls from the message log (mirroring the env tools' semantics).

e_above_hull is recomputed with CHGNet + the MP hull (results only store the
gated stability *reward*, which is not invertible). Novelty reference set =
MP entries for each batch's chemical systems via ReferenceDB.

Usage:
  python scripts/sun_from_eval.py st:runs/eval-X/st_id mt:runs/eval-Y/mt_id ...
"""

from __future__ import annotations

import ast
import asyncio
import glob
import json
import sys

import matrl  # noqa: F401  (.env autoload)
from matrl.evaluators.chgnet_wrapper import build_chgnet
from matrl.evaluators.reference_db import build_ref_db
from matrl.metrics.sun import (
    STABLE_THRESHOLD_METASTABLE,
    StructureRecord,
    compute_sun_metrics,
)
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


def reconstruct_mt(completion: list[dict]):
    """Replay the tool transcript to the submitted structure (None if no submit)."""
    candidates: dict[str, object] = {}
    order = 0
    pending: list[str] = []  # candidate ids awaiting tool-result confirmation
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
            # keep candidate numbering honest if env rejected a propose
            try:
                payload = ast.literal_eval(msg.get("content") or "")
                if isinstance(payload, dict) and "candidate_id" in payload and "valid" in payload:
                    pending.append(payload["candidate_id"])
            except (ValueError, SyntaxError):
                pass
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


async def score_all(structs, chgnet):
    out = []
    for s in structs:
        if s is None:
            out.append(None)
            continue
        try:
            r = await chgnet.score(s)
            out.append(r.get("e_above_hull"))
        except Exception:
            out.append(None)
    return out


def relax_and_score_all(structs, hull, relaxer):
    """PLaID++-style protocol: MLIP-relax each structure, score the relaxed
    geometry/energy against the hull. Returns (relaxed_structs, e_hulls)."""
    relaxed, e_hulls = [], []
    for s in structs:
        if s is None:
            relaxed.append(None)
            e_hulls.append(None)
            continue
        try:
            res = relaxer.relax(s, fmax=0.1, steps=200, verbose=False)
            s1 = res["final_structure"]
            e_tot = float(res["trajectory"].energies[-1])
            relaxed.append(s1)
            e_hulls.append(float(hull.e_above_hull(s1, e_tot)))
        except Exception:
            relaxed.append(s)
            e_hulls.append(None)
    return relaxed, e_hulls


async def main():
    relax = "--relax" in sys.argv
    specs = [a for a in sys.argv[1:] if not a.startswith("--")]
    chgnet = build_chgnet()
    ref_db = build_ref_db()
    relaxer = None
    if relax:
        from chgnet.model import StructOptimizer
        from matrl.evaluators.mp_convex_hull import global_hull_cache
        relaxer = StructOptimizer()
        hull = global_hull_cache()
    summary = {}
    for spec in specs:
        kind, run_dir = spec.split(":", 1)
        path = sorted(glob.glob(f"{run_dir}/evals/*/*/results.jsonl"))[-1]
        rows = [json.loads(l) for l in open(path)]
        recon = reconstruct_st if kind == "st" else reconstruct_mt
        structs = [recon(r.get("completion") or []) for r in rows]
        # Guard: untrained models emit Wyckoff text that parses into pathological
        # cells (thousands of atoms, OR few atoms in a huge lattice with
        # "isolated atoms" at the graph cutoff). CHGNet's neighbor-graph on these
        # allocates enormous memory and triggers the system OOM-killer, which can
        # take down *any* concurrent job. Real MP-20 / discovery cells are
        # <=~50 atoms at ~10-40 A^3/atom; null out anything implausible so it
        # scores as a non-discovery instead of crashing the process.
        def _pathological(s):
            if s is None:
                return False
            try:
                if len(s) > 200:
                    return True
                if s.volume / len(s) > 300:      # huge-volume / isolated atoms
                    return True
                if max(s.lattice.abc) > 50:      # absurd lattice parameter
                    return True
            except Exception:
                return True
            return False
        structs = [None if _pathological(s) else s for s in structs]
        if relax:
            structs, e_hulls = relax_and_score_all(structs, hull, relaxer)
        else:
            e_hulls = await score_all(structs, chgnet)

        # Novelty reference: MP entries for every chemsys in the batch.
        train = []
        seen = set()
        for s in structs:
            if s is None:
                continue
            key = tuple(sorted({str(el) for el in s.composition.elements}))
            if key in seen:
                continue
            seen.add(key)
            train.extend(r[1] for r in ref_db._fetch_chemsys(key))

        records = [
            StructureRecord(structure=s, e_above_hull=e)
            for s, e in zip(structs, e_hulls)
        ]
        m = compute_sun_metrics(
            records, train_structures=train,
            e_above_hull_threshold=STABLE_THRESHOLD_METASTABLE,
        )
        name = run_dir.rstrip("/").split("runs/")[-1]
        summary[name] = {
            "n": m.n_total,
            "reconstructed": sum(1 for s in structs if s is not None),
            "stable@0.1": m.n_stable,
            "unique": m.n_unique,
            "novel": m.n_novel,
            "SUN": m.n_sun,
            "sun_rate": round(m.n_sun / m.n_total, 4),
        }
        print(name, "->", summary[name], flush=True)
    print("\n=== FINAL ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
