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
    constraint_satisfied,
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


def reconstruct_mt(completion: list[dict], submit_fallback: bool = False):
    """Replay the tool transcript to the submitted structure.

    Strict by default: returns the explicitly submitted candidate, or None if
    the agent never submitted a valid candidate — the headline metric, which
    holds the agent to actually committing within its turn budget.

    ``submit_fallback=True`` is a DIAGNOSTIC ONLY (opt-in via --submit-fallback):
    it falls back to the best evaluated candidate (lowest finite e_above_hull)
    when there is no explicit submit. Useful to quantify how much score the
    no-submit episodes are leaving on the table, but it is not how we score the
    agent — we want genuine in-budget submission, not an auto-promoted fallback.
    """
    candidates: dict[str, object] = {}
    order = 0
    pending: list[str] = []  # candidate ids awaiting tool-result confirmation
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
            # keep candidate numbering honest if env rejected a propose
            if "candidate_id" in payload and "valid" in payload:
                pending.append(payload["candidate_id"])
            # record evaluate_structure (and submit) readouts for the fallback
            cid = payload.get("candidate_id")
            eh = payload.get("e_above_hull")
            if cid is not None and isinstance(eh, (int, float)) and eh == eh:
                evals[str(cid)] = float(eh)
    if submitted is None and submit_fallback and evals:
        best_id = min(evals, key=lambda k: evals[k])
        submitted = candidates.get(best_id)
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


async def score_all(structs, chgnet, per_struct_timeout=120):
    """Raw CHGNet scoring with a per-structure wall-clock timeout.

    The size guard in main() catches most pathological cells, but CHGNet's
    line-graph construction can still blow up on dense in-range cells (observed:
    90+ min on one base-model junk structure). CHGNet runs in an executor
    thread, so SIGALRM (the MACE judge's approach) would escape the event loop
    instead of the one call — asyncio.wait_for is the async-safe equivalent.
    A timed-out call leaks its worker thread (can't be cancelled), which is an
    accepted cost; the timed-out structure scores as a non-discovery."""
    import asyncio as _asyncio

    out = []
    n_timeout = 0
    for s in structs:
        if s is None:
            out.append(None)
            continue
        try:
            r = await _asyncio.wait_for(chgnet.score(s), timeout=per_struct_timeout)
            out.append(r.get("e_above_hull"))
        except _asyncio.TimeoutError:
            n_timeout += 1
            out.append(None)
        except Exception:
            out.append(None)
    if n_timeout:
        print(f"[chgnet raw] {n_timeout}/{len(structs)} structures timed out "
              f"(>{per_struct_timeout}s) -> scored as non-discovery", file=sys.stderr)
    return out


def relax_and_score_all(structs, hull, relaxer, per_struct_timeout=90):
    """PLaID++-style protocol: MLIP-relax each structure, score the relaxed
    geometry/energy against the hull. Returns (relaxed_structs, e_hulls).

    Guards (added 2026-07-17 after MT extracts ran past a 2.5h cap): skip
    pathological cells before relaxing, and wall-clock-cap each 200-step
    relax so a few spinning cells can't hold the whole batch hostage. Same
    pattern as the raw CHGNet scorer and the RL reward path."""
    import signal

    def _alarm(signum, frame):
        raise _Timeout()

    signal.signal(signal.SIGALRM, _alarm)
    relaxed, e_hulls = [], []
    n_timeout = n_path = 0
    for s in structs:
        if s is None:
            relaxed.append(None)
            e_hulls.append(None)
            continue
        from matrl.evaluators.guards import pathological_cell

        if pathological_cell(s):
            n_path += 1
            relaxed.append(None)
            e_hulls.append(None)
            continue
        signal.alarm(per_struct_timeout)
        try:
            res = relaxer.relax(s, fmax=0.1, steps=200, verbose=False)
            s1 = res["final_structure"]
            e_tot = float(res["trajectory"].energies[-1])
            relaxed.append(s1)
            e_hulls.append(float(hull.e_above_hull(s1, e_tot)))
        except _Timeout:
            n_timeout += 1
            relaxed.append(None)
            e_hulls.append(None)
        except Exception:
            relaxed.append(s)
            e_hulls.append(None)
        finally:
            signal.alarm(0)
    if n_timeout or n_path:
        print(f"[relax] {n_path} pathological, {n_timeout} timed out "
              f"(>{per_struct_timeout}s) -> scored as non-discovery", file=sys.stderr)
    return relaxed, e_hulls


class _Timeout(Exception):
    pass


def mace_relax_and_score_all(structs, hull, calc, per_struct_timeout=60):
    """Held-out MACE judge: ASE-relax each structure with the MACE calculator
    (cell+positions) and score the relaxed e_above_hull. Same protocol as
    relax_and_score_all but a *different* MLIP, so a CHGNet-reward run can be
    judged on a model it never optimized against (anti-reward-hacking).

    A per-structure SIGALRM wall-clock timeout guards against pathological cells
    that make ASE FIRE + FrechetCellFilter spin without hitting the step cap
    (those score as None = non-discovery, like the CHGNet pathological guard)."""
    import signal
    from ase.optimize import FIRE
    from ase.filters import FrechetCellFilter
    from pymatgen.io.ase import AseAtomsAdaptor

    def _alarm(signum, frame):
        raise _Timeout()

    signal.signal(signal.SIGALRM, _alarm)
    ad = AseAtomsAdaptor()
    relaxed, e_hulls = [], []
    n_timeout = 0
    for s in structs:
        if s is None:
            relaxed.append(None)
            e_hulls.append(None)
            continue
        signal.alarm(per_struct_timeout)
        try:
            at = ad.get_atoms(s)
            at.calc = calc
            FIRE(FrechetCellFilter(at), logfile=None).run(fmax=0.1, steps=200)
            s1 = ad.get_structure(at)
            e_tot = float(at.get_potential_energy())
            relaxed.append(s1)
            e_hulls.append(float(hull.e_above_hull(s1, e_tot)))
        except _Timeout:
            n_timeout += 1
            relaxed.append(None)
            e_hulls.append(None)
        except Exception:
            relaxed.append(s)
            e_hulls.append(None)
        finally:
            signal.alarm(0)
    if n_timeout:
        print(f"[mace judge] {n_timeout}/{len(structs)} structures timed out "
              f"(>{per_struct_timeout}s) -> scored as non-discovery", file=sys.stderr)
    return relaxed, e_hulls


async def remote_relax_and_score_all(structs, evaluator, steps=200):
    """Held-out judge via a remote MLIP service (orb-mpa / eqv3 / esen). Relaxes
    + scores each structure through RemoteMLIPEvaluator (which micro-batches and
    does hull math against the same MPConvexHullCache). Concurrent via gather so
    the server batches the requests. A model the reward never saw -> valid
    anti-hacking judge, same role as the MACE relax judge."""
    import asyncio as _asyncio

    async def _one(s):
        if s is None:
            return None, None
        r = await evaluator.relax_score(s, steps=steps, fmax=0.02)
        rs = r.get("relaxed_structure", s)
        eh = r.get("e_above_hull")
        if eh is None or eh != eh:  # NaN / invalid -> non-discovery
            return (rs if rs is not None else s), None
        return rs, float(eh)

    results = await _asyncio.gather(*(_one(s) for s in structs))
    relaxed = [r[0] for r in results]
    e_hulls = [r[1] for r in results]
    n_fail = sum(1 for e in e_hulls if e is None) - sum(1 for s in structs if s is None)
    if n_fail > 0:
        print(f"[remote judge] {n_fail} structures scored invalid/failed "
              f"-> non-discovery", file=sys.stderr)
    return relaxed, e_hulls


async def main():
    relax = "--relax" in sys.argv
    mace_judge = "--mace" in sys.argv  # held-out MACE relax judge (with --relax)
    remote_judge = "--remote" in sys.argv  # held-out remote-MLIP relax judge
    submit_fallback = "--submit-fallback" in sys.argv  # opt-in diagnostic only
    specs = [a for a in sys.argv[1:] if not a.startswith("--")]
    chgnet = build_chgnet()
    ref_db = build_ref_db()
    relaxer = None
    mace_calc = None
    remote_eval = None
    if relax:
        from matrl.evaluators.mp_convex_hull import global_hull_cache
        hull = global_hull_cache()
        if remote_judge:
            # URLs from MATRL_MLIP_SCORE_URL / MATRL_MLIP_RELAX_URL — point at
            # whichever judge backend's server is up (orb-mpa / eqv3 / esen).
            from matrl.evaluators.remote_mlip import build_remote_mlip
            remote_eval = build_remote_mlip()
        elif mace_judge:
            from matrl.evaluators.mace_wrapper import build_mace
            mace_calc = build_mace()._calc
        else:
            from chgnet.model import StructOptimizer
            relaxer = StructOptimizer()
    summary = {}
    for spec in specs:
        kind, run_dir = spec.split(":", 1)
        path = sorted(glob.glob(f"{run_dir}/evals/*/*/results.jsonl"))[-1]
        rows = [json.loads(l) for l in open(path)]
        if kind == "st":
            structs = [reconstruct_st(r.get("completion") or []) for r in rows]
        else:
            structs = [
                reconstruct_mt(r.get("completion") or [], submit_fallback=submit_fallback)
                for r in rows
            ]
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
                if len(s) > 100:                 # MP-20/discovery cells are <=~50
                    return True
                if s.volume / len(s) > 300:      # huge-volume / isolated atoms
                    return True
                if s.volume / len(s) < 3:        # super-dense: neighbor graph blowup
                    return True
                if max(s.lattice.abc) > 50:      # absurd lattice parameter
                    return True
            except Exception:
                return True
            return False
        structs = [None if _pathological(s) else s for s in structs]
        if relax and remote_judge:
            structs, e_hulls = await remote_relax_and_score_all(structs, remote_eval)
        elif relax and mace_judge:
            structs, e_hulls = mace_relax_and_score_all(structs, hull, mace_calc)
        elif relax:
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
            structural_novelty=True,
        )

        # Constraint satisfaction (conditional prompts only): did the model
        # honor its element set / formula? 'sat' = literal reading (prompted
        # elements ⊆ generated), 'exact' = no extra elements smuggled in.
        n_cond = n_sat = n_exact = 0
        for row, s in zip(rows, structs):
            info = row.get("info")
            if isinstance(info, str):
                try:
                    info = json.loads(info)
                except json.JSONDecodeError:
                    info = None
            if not isinstance(info, dict) or s is None:
                continue
            cs = constraint_satisfied(s, info)
            if cs is None:
                continue
            n_cond += 1
            n_sat += bool(cs["satisfied"])
            n_exact += bool(cs["exact"])

        name = run_dir.rstrip("/").split("runs/")[-1]
        summary[name] = {
            "n": m.n_total,
            "reconstructed": sum(1 for s in structs if s is not None),
            "stable@0.1": m.n_stable,
            "unique": m.n_unique,
            "novel": m.n_novel,
            "novel_prototype": m.n_novel_prototype,
            "SUN": m.n_sun,
            "sun_rate": round(m.n_sun / m.n_total, 4),
            "constraint_n": n_cond,
            "constraint_sat": round(n_sat / n_cond, 4) if n_cond else None,
            "constraint_exact": round(n_exact / n_cond, 4) if n_cond else None,
        }
        print(name, "->", summary[name], flush=True)
    print("\n=== FINAL ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
